"""Frame-major next-token LM shared by the two frozen codecs."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

CODEBOOK_SIZE = 1024
IGNORE_TARGET = -100


@dataclass(frozen=True)
class ModelConfig:
    codebooks: int
    max_tokens: int
    width: int
    heads: int
    layers: int
    factorized_embedding: bool = False


def flatten_frames(codes):
    """Convert [codebook, frame] to frame 0 codebooks, then frame 1, etc."""
    return codes.transpose(0, 1).reshape(-1)


def pack_tokens(tokens, codebooks, start=0):
    """Give inputs from different codebooks disjoint embedding IDs."""
    positions = torch.arange(start, start + tokens.shape[-1], device=tokens.device)
    return tokens + positions.remainder(codebooks) * CODEBOOK_SIZE


class DecoderBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_output = nn.Linear(width, width)
        self.feedforward = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                         nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, hidden, cache=None):
        batch, steps, width = hidden.shape
        qkv = self.qkv(self.attention_norm(hidden))
        q, k, v = qkv.reshape(batch, steps, 3, self.heads, width // self.heads).unbind(dim=2)
        q, k, v = (part.transpose(1, 2) for part in (q, k, v))
        if cache is not None:
            if steps != 1:
                raise ValueError("cached decoding accepts one token at a time")
            k = torch.cat((cache[0], k), dim=-2)
            v = torch.cat((cache[1], v), dim=-2)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        hidden = hidden + self.attention_output(attended.transpose(1, 2).reshape(batch, steps, width))
        return hidden + self.feedforward(hidden), (k, v)


class SpeechLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.width % config.heads:
            raise ValueError("model width must be divisible by attention heads")
        self.config = config
        self.bos_id = config.codebooks * CODEBOOK_SIZE
        self.pad_id = self.bos_id + 1
        embedding_count = CODEBOOK_SIZE + 2 if config.factorized_embedding else self.pad_id + 1
        self.embedding = nn.Embedding(embedding_count, config.width, padding_idx=embedding_count - 1)
        if config.factorized_embedding:
            self.books = nn.Embedding(config.codebooks + 1, config.width, padding_idx=config.codebooks)
        self.position = nn.Embedding(config.max_tokens, config.width)
        self.blocks = nn.ModuleList(DecoderBlock(config.width, config.heads)
                                    for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.width)
        self.output = nn.Linear(config.width, CODEBOOK_SIZE)

    def forward(self, inputs, cache=None, last_only=False, return_cache=False):
        offset = 0 if cache is None else cache[0][0].shape[-2]
        positions = torch.arange(offset, offset + inputs.shape[-1], device=inputs.device)
        if offset + inputs.shape[-1] > self.config.max_tokens:
            raise ValueError("sequence exceeds the configured positional embedding length")
        if self.config.factorized_embedding:
            special = inputs >= self.bos_id
            values = torch.where(special, CODEBOOK_SIZE + inputs - self.bos_id,
                                 inputs.remainder(CODEBOOK_SIZE))
            books = (inputs // CODEBOOK_SIZE).clamp(max=self.config.codebooks)
            embeddings = self.embedding(values) + self.books(books)
        else:
            embeddings = self.embedding(inputs)
        hidden = embeddings + self.position(positions)
        new_cache = []
        for index, block in enumerate(self.blocks):
            hidden, state = block(hidden, None if cache is None else cache[index])
            if return_cache:
                new_cache.append(state)
        if last_only:
            hidden = hidden[:, -1:]
        logits = self.output(self.norm(hidden))
        return (logits, new_cache) if return_cache else logits


def teacher_forcing_batch(sequences, model):
    """Right-pad input and ignore corresponding prediction targets."""
    batch_size = len(sequences)
    length = max(sequence.numel() for sequence in sequences)
    inputs = sequences[0].new_full((batch_size, length), model.pad_id)
    targets = sequences[0].new_full((batch_size, length), IGNORE_TARGET)
    for row, sequence in enumerate(sequences):
        count = sequence.numel()
        inputs[row, 0] = model.bos_id
        inputs[row, 1:count] = pack_tokens(sequence[:-1], model.config.codebooks)
        targets[row, :count] = sequence
    return inputs, targets


def masked_loss(logits, targets):
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE_TARGET)


@torch.inference_mode()
def generate_frames(model, prefix_codes, frames):
    """Generate complete codec frames from prefix token IDs with greedy decoding."""
    if prefix_codes.ndim != 2:
        raise ValueError("expected one [codebook, frame] prefix")
    return generate_batch(model, prefix_codes[None], frames)[0]


@torch.inference_mode()
def generate_batch(model, prefix_codes, frames, *, top_k=1, temperature=1.0, generator=None):
    """Generate from equal-length, already encoded prefixes."""
    codebooks = model.config.codebooks
    if prefix_codes.ndim != 3 or prefix_codes.shape[1] != codebooks or frames < 1:
        raise ValueError("invalid prefix codebook layout or frame count")
    if not 1 <= top_k <= CODEBOOK_SIZE or temperature <= 0:
        raise ValueError("invalid sampling settings")
    device = model.embedding.weight.device
    prefix = prefix_codes.transpose(1, 2).flatten(1).to(device)
    bos = prefix.new_full((prefix.shape[0], 1), model.bos_id)
    inputs = torch.cat((bos, pack_tokens(prefix, codebooks)), dim=1)
    count = frames * codebooks
    if inputs.shape[-1] + count - 1 > model.config.max_tokens:
        raise ValueError("prefix and generated frames exceed model context capacity")
    logits, cache = model(inputs, last_only=True, return_cache=True)
    generated = []
    for index in range(count):
        scores = logits[:, -1]
        if top_k == 1:
            token = scores.argmax(dim=-1, keepdim=True)
        else:
            values, choices = scores.topk(top_k, dim=-1)
            index_in_top = torch.multinomial((values / temperature).softmax(dim=-1), 1,
                                             generator=generator)
            token = choices.gather(1, index_in_top)
        generated.append(token)
        if index + 1 < count:
            packed = pack_tokens(token, codebooks, start=prefix.shape[-1] + index)
            logits, cache = model(packed, cache=cache, last_only=True, return_cache=True)
    return torch.cat(generated, dim=1).reshape(prefix.shape[0], frames, codebooks).transpose(1, 2)
