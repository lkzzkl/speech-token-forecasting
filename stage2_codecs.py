"""Frozen waveform/token adapters with a common [codebook, frame] layout."""

from dataclasses import dataclass
from pathlib import Path
import sys

import torch
from torch.nn.functional import pad
from torchaudio.functional import resample


@dataclass
class EncodedAudio:
    codec: str
    tokens: torch.Tensor
    sample_rate: int
    hop_samples: int
    sample_count: int
    condition: torch.Tensor = None


class Codec:
    @torch.no_grad()
    def encode(self, observed, sample_rate):
        """Accept a mono waveform containing only the observed samples."""
        if observed.ndim != 1 or not observed.numel():
            raise ValueError("expected a nonempty mono waveform")
        return self.encode_batch(observed[None], sample_rate)[0]

    @torch.no_grad()
    def encode_batch(self, observed, sample_rate):
        """Encode separate, equally long mono inputs as a batch."""
        if observed.ndim != 2 or not observed.numel():
            raise ValueError("expected a nonempty [batch, samples] tensor")
        waveform = resample(observed.to(self.device, torch.float32),
                            sample_rate, self.sample_rate)
        count = waveform.shape[-1]
        waveform = pad(waveform, (0, (-count) % self.hop_samples))
        tokens, condition = self._encode(waveform[:, None])
        self._validate(tokens, waveform.shape[-1])
        return [EncodedAudio(self.name, codes, self.sample_rate, self.hop_samples, count,
                             None if condition is None else condition[index:index + 1])
                for index, codes in enumerate(tokens)]

    def _validate(self, tokens, samples):
        expected = (self.codebooks, (samples + self.hop_samples - 1) // self.hop_samples)
        if tokens.dtype != torch.long or tuple(tokens.shape[-2:]) != expected:
            raise ValueError(f"expected int64 tokens {expected}, got {tokens.dtype} {tokens.shape}")
        if not (0 <= tokens.min().item() and tokens.max().item() < 1024):
            raise ValueError("token outside its 1024-entry codebook")

    @torch.no_grad()
    def decode(self, packet):
        return self.decode_batch([packet])[0]

    @torch.no_grad()
    def decode_batch(self, packets):
        count = packets[0].sample_count
        for packet in packets:
            if (packet.codec, packet.sample_rate, packet.hop_samples, packet.sample_count) != (
                self.name, self.sample_rate, self.hop_samples, count
            ) or count <= 0:
                raise ValueError("incompatible codec metadata")
            self._validate(packet.tokens, count)
        tokens = torch.stack([packet.tokens for packet in packets]).to(self.device)
        conditions = [packet.condition for packet in packets]
        if any(value is None for value in conditions) and not all(value is None for value in conditions):
            raise ValueError("inconsistent codec conditioning")
        condition = None if conditions[0] is None else torch.cat(conditions).to(self.device)
        waveform = self._decode(tokens, condition)
        if waveform.shape != (len(packets), 1, tokens.shape[-1] * self.hop_samples):
            raise ValueError(f"unexpected raw decoder length: {waveform.shape}")
        waveform = waveform[:, 0, :count]
        if not torch.isfinite(waveform).all():
            raise ValueError("non-finite decoder output")
        return waveform


class EnCodec(Codec):
    name, sample_rate, hop_samples, codebooks = "encodec", 24000, 320, 8

    def __init__(self, weights, device="cpu"):
        checkpoint = weights / "encodec_24khz-d7cc33bc.th"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        sys.path.insert(0, str(Path(__file__).parent / "encodec-main" / "encodec-main"))
        from encodec import EncodecModel

        self.device = device
        self.model = EncodecModel.encodec_model_24khz(repository=weights).to(device)
        self.model.set_target_bandwidth(6.0)

    def _encode(self, waveform):
        ((tokens, scale),) = self.model.encode(waveform)
        if scale is not None:
            raise ValueError("unexpected scale for non-normalizing 24 kHz model")
        return tokens, None

    def _decode(self, tokens, condition):
        return self.model.decode([(tokens, condition)])


class FACodec(Codec):
    name, sample_rate, hop_samples, codebooks = "facodec", 16000, 200, 6

    def __init__(self, weights, device="cpu", source=None):
        checkpoints = [weights / f"ns3_facodec_{kind}.bin" for kind in ("encoder", "decoder")]
        for path in checkpoints:
            if not path.is_file():
                raise FileNotFoundError(path)
        if source is not None:
            sys.path.insert(0, str(source))
        from models.codec.ns3_codec import FACodecDecoder, FACodecEncoder

        self.device = device
        self.encoder = FACodecEncoder(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
        self.decoder = FACodecDecoder(
            in_channels=256, upsample_initial_channel=1024, ngf=32,
            up_ratios=[5, 5, 4, 2], vq_num_q_c=2, vq_num_q_p=1, vq_num_q_r=3,
            vq_dim=256, codebook_dim=8, codebook_size_prosody=10,
            codebook_size_content=10, codebook_size_residual=10, use_gr_x_timbre=True,
            use_gr_residual_f0=True, use_gr_residual_phone=True,
        )
        for model, checkpoint in zip((self.encoder, self.decoder), checkpoints):
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            model.eval().to(device)

    def _encode(self, waveform):
        _, tokens, _, _, speaker = self.decoder(self.encoder(waveform), eval_vq=False, vq=True)
        return tokens.transpose(0, 1), speaker

    def _decode(self, tokens, condition):
        if condition is None:
            raise ValueError("FACodec requires the observed speaker condition")
        embeddings = self.decoder.vq2emb(tokens.transpose(0, 1))
        return self.decoder.inference(embeddings, condition.to(self.device))


def encode_prefix(codec, waveform, sample_rate, observed_samples):
    """Slice before any resampling, codec call, or speaker-feature calculation."""
    if not 0 < observed_samples <= waveform.shape[-1]:
        raise ValueError("invalid observed prefix length")
    return codec.encode(waveform[:observed_samples], sample_rate)
