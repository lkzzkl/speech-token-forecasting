"""Train the small overfit model, then render rolling validation predictions."""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import time
import wave

import torch
from torchaudio.functional import resample

from stage2_codecs import EnCodec, FACodec
from stage2_smoke import load_audio
from stage3_lm import (
    IGNORE_TARGET, ModelConfig, SpeechLM, flatten_frames, generate_frames,
    masked_loss, teacher_forcing_batch,
)

METHODS = ("transformer", "repeat_last", "oracle")


def to_frames(samples, sample_rate, codec):
    return math.ceil(samples * codec.sample_rate / (sample_rate * codec.hop_samples))


def observed_packet(codec, waveform, sample_rate):
    """Encode just the caller-supplied prefix, on an exact codec-frame boundary."""
    native = waveform.numel() * codec.sample_rate
    if native % (sample_rate * codec.hop_samples):
        raise ValueError("observed prefix must end on a native codec-frame boundary")
    return codec.encode(waveform, sample_rate)


def render_suffix(codec, prefix, generated, prefix_samples, target_samples, rate):
    combined = torch.cat((prefix.tokens, generated.to(prefix.tokens.device)), dim=1)
    packet = replace(prefix, tokens=combined, sample_count=combined.shape[-1] * prefix.hop_samples)
    decoded = resample(codec.decode(packet), prefix.sample_rate, rate)
    stop = prefix_samples + target_samples
    if decoded.numel() < stop:
        raise ValueError("decoded sequence is shorter than the requested scoring interval")
    return decoded[prefix_samples:stop].cpu(), decoded.numel()


@torch.inference_mode()
def predict(model, codec, waveform_prefix, sample_rate, prediction_samples):
    """Audio-only inference entry point. The caller supplies an already-cut prefix."""
    if prediction_samples < 1:
        raise ValueError("prediction duration must be positive")
    prefix = observed_packet(codec, waveform_prefix, sample_rate)
    frames = to_frames(prediction_samples, sample_rate, codec)
    tokens = generate_frames(model, prefix.tokens, frames)
    audio, decoded_samples = render_suffix(
        codec, prefix, tokens, waveform_prefix.numel(), prediction_samples, sample_rate
    )
    return audio, tokens, prefix, decoded_samples


@torch.no_grad()
def check_model(model, inputs, targets):
    logits = model(inputs)
    split = inputs.shape[-1] // 2
    changed = inputs.clone()
    changed[:, split:] = (changed[:, split:] + 1) % model.bos_id
    torch.testing.assert_close(logits[:, :split], model(changed)[:, :split])

    count = int((targets[-1] != IGNORE_TARGET).sum())
    torch.testing.assert_close(logits[-1:, :count], model(inputs[-1:, :count]))
    altered_padding = logits.clone()
    altered_padding[targets == IGNORE_TARGET] = 100
    torch.testing.assert_close(masked_loss(logits, targets), masked_loss(altered_padding, targets))

    _, cache = model(inputs[:1, :split], last_only=True, return_cache=True)
    cached = model(inputs[:1, split:split + 1], cache=cache)
    torch.testing.assert_close(cached[:, 0], logits[:1, split], rtol=1e-4, atol=1e-5)
    return {"causal_suffix_perturbation": True, "padding_invariance": True,
            "cached_logits_match": True, "ignored_targets": int((targets == IGNORE_TARGET).sum())}


def train(codec, rows, config, data, output, context_samples, target_samples):
    sequences = []
    examples = []
    rate = config["sample_rate"]
    for row, crop_ms in zip(rows, config["training_crop_ms"]):
        waveform, source_rate = load_audio(data, row)
        if source_rate != rate:
            raise ValueError("unexpected source rate")
        packet = codec.encode(torch.from_numpy(waveform[:rate * crop_ms // 1000]), rate)
        flattened = flatten_frames(packet.tokens)
        sequences.append(flattened)
        examples.append({"id": row["utterance_id"], "path": row["path"], "crop_ms": crop_ms,
                         "frames": packet.tokens.shape[-1], "tokens": flattened.numel()})
    max_frames = max(
        to_frames(context_samples, rate, codec) + to_frames(target_samples, rate, codec),
        *(example["frames"] for example in examples),
    )
    architecture = ModelConfig(codec.codebooks, max_frames * codec.codebooks,
                               config["width"], config["heads"], config["layers"])
    model = SpeechLM(architecture)
    inputs, targets = teacher_forcing_batch(sequences, model)
    checks = check_model(model, inputs, targets)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    valid = targets != IGNORE_TARGET
    start = time.perf_counter()
    with (output / "loss.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for step in range(config["max_steps"] + 1):
            logits = model(inputs)
            loss = masked_loss(logits, targets)
            accuracy = (logits.detach().argmax(dim=-1)[valid] == targets[valid]).float().mean().item()
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise RuntimeError("training produced non-finite loss")
            record = {"step": step, "loss": loss_value, "token_accuracy": accuracy,
                      "elapsed_seconds": time.perf_counter() - start}
            log.write(json.dumps(record) + "\n")
            if step == 0:
                initial = record
            passed = loss_value <= config["target_loss"] and accuracy >= config["target_accuracy"]
            if passed or step == config["max_steps"]:
                break
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    if not passed:
        raise RuntimeError(f"{codec.name} did not reach the overfit criteria: {record}")
    model.eval()
    torch.save({"state_dict": model.state_dict(), "model": asdict(architecture),
                "codec": codec.name}, output / "model.pt")
    settings = asdict(architecture)
    settings["parameters"] = sum(parameter.numel() for parameter in model.parameters())
    return model, {"initial": initial, "final": record, "checks": checks,
                   "examples": examples, "architecture": settings}


def write_wav(path, audio, rate):
    pcm = (audio * 32768).round().clamp(-32768, 32767).short().numpy().astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(pcm.tobytes())


@torch.inference_mode()
def validate(model, codec, rows, config, data, output, context_samples, target_samples):
    rate = config["sample_rate"]
    observations = []
    for row in rows:
        audio, source_rate = load_audio(data, row)
        if source_rate != rate:
            raise ValueError("unexpected validation sample rate")
        speech = torch.from_numpy(audio)
        paths = {method: [] for method in METHODS}
        checks = []
        stop = context_samples + config["score_blocks"] * target_samples
        reference = speech[context_samples:stop]
        if stop > speech.numel():
            raise ValueError("validation sample is too short for the score window")
        for start in range(context_samples, stop, target_samples):
            left = start - context_samples
            prefix = speech[left:start]
            predicted, tokens, packet, decoded = predict(model, codec, prefix, rate, target_samples)
            frames = tokens.shape[-1]
            repeated = packet.tokens[:, -1:].expand(-1, frames)

            # The oracle reads the target only after the two prediction token sequences exist.
            oracle_codes = codec.encode(speech[left:start + target_samples], rate).tokens
            oracle = oracle_codes[:, packet.tokens.shape[-1]:]
            if oracle.shape != tokens.shape:
                raise ValueError("oracle frame grid differs from prediction grid")
            baseline, repeated_decoded = render_suffix(
                codec, packet, repeated, context_samples, target_samples, rate
            )
            ground_truth, oracle_decoded = render_suffix(
                codec, packet, oracle, context_samples, target_samples, rate
            )
            paths["transformer"].append(predicted)
            paths["repeat_last"].append(baseline)
            paths["oracle"].append(ground_truth)
            checks.append({"prefix_start_sample": left, "target_start_sample": start,
                           "target_stop_sample": start + target_samples,
                           "prefix_frames": packet.tokens.shape[-1], "generated_frames": frames,
                           "generated_tokens": tokens.numel(), "token_min": tokens.min().item(),
                           "token_max": tokens.max().item(),
                           "decoded_samples_at_scoring_rate": [decoded, repeated_decoded, oracle_decoded],
                           "decoded_method_order": METHODS, "crop_start_in_decode": context_samples,
                           "scoring_samples": target_samples})

        clip = output / row["utterance_id"]
        clip.mkdir(exist_ok=True)
        write_wav(clip / "reference.wav", reference, rate)
        for method, chunks in paths.items():
            waveform = torch.cat(chunks)
            if waveform.shape != reference.shape or not torch.isfinite(waveform).all():
                raise ValueError("prediction does not match the reference scoring window")
            write_wav(clip / f"{method}.wav", waveform, rate)
        observations.append({"id": row["utterance_id"], "path": row["path"],
                             "waveform_samples": reference.numel(), "rate": rate, "windows": checks})
    return observations


def read_manifest(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run(args):
    config = json.loads(args.config.read_text(encoding="utf-8"))
    rate = config["sample_rate"]
    context_samples = rate * config["context_ms"] // 1000
    target_samples = rate * config["prediction_ms"] // 1000
    torch.set_num_threads(config["torch_threads"])
    torch.manual_seed(config["seed"])
    train_rows = read_manifest(args.manifests / "train.jsonl")
    distinct = {}
    required_seconds = max(config["training_crop_ms"]) / 1000
    for row in train_rows:
        if row["seconds"] >= required_seconds:
            distinct.setdefault(row["speaker"], row)
    count = len(config["training_crop_ms"])
    training = list(distinct.values())[:count]
    if len(training) != count:
        raise ValueError("not enough distinct training speakers for the smoke test")
    validation_index = {row["utterance_id"]: row for row in
                        read_manifest(args.manifests / "validation.jsonl")}
    validation = [validation_index[name] for name in config["validation_ids"]]
    for field in ("utterance_id", "pcm_sha256", "speaker"):
        if {row[field] for row in training} & {row[field] for row in validation}:
            raise ValueError(f"overlap between trial training and validation: {field}")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    codec = (EnCodec(args.weights) if args.codec == "encodec" else
             FACodec(args.weights, source=args.amphion))
    order = config["codebook_order"][codec.name]
    if len(order) != codec.codebooks:
        raise ValueError("configured codebook order does not match codec")
    model, training_log = train(codec, training, config, args.data, args.output,
                                context_samples, target_samples)
    print(args.codec, "overfit passed:", training_log["final"], flush=True)
    validation_log = validate(model, codec, validation, config, args.data, args.output,
                              context_samples, target_samples)
    result = {"codec": codec.name, "native_rate": codec.sample_rate, "native_hop": codec.hop_samples,
              "codebook_order": order, "token_range": [0, 1023], "torch": torch.__version__,
              "device": "cpu", "training": training_log, "validation": validation_log}
    (args.output / "run.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.codec, "validation audio saved:", args.output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codec", choices=("encodec", "facodec"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("stage3_config.json"))
    parser.add_argument("--data", type=Path, default=Path("data/wsj0"))
    parser.add_argument("--manifests", type=Path, default=Path("manifests"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--amphion", type=Path, default=Path("Amphion"))
    run(parser.parse_args())
