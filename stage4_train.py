"""Build matched audio plans, benchmark locally, and train resumable codec LMs."""

import argparse
import ctypes
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import torch

from stage2_codecs import EnCodec, FACodec
from stage2_smoke import load_audio
from stage3_lm import IGNORE_TARGET, ModelConfig, SpeechLM, flatten_frames, teacher_forcing_batch
from stage3_run import read_manifest

RATE = 16000
WAVE_SAMPLES = 19200
CONTEXT_SAMPLES = 16000
MAX_TOKENS = 720
SEED = 5122


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def save_state(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def cpu_peak_mib():
    if sys.platform != "win32":
        import resource
        divisor = 1024 if sys.platform != "darwin" else 1024 ** 2
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor

    from ctypes import wintypes

    class MemoryCounters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "peak_working_set", "working_set", "quota_peak_paged", "quota_paged",
                "quota_peak_nonpaged", "quota_nonpaged", "pagefile", "peak_pagefile",
            )
        ]

    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    counters = MemoryCounters()
    counters.size = ctypes.sizeof(counters)
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
    if not get_memory(get_process(), ctypes.byref(counters), counters.size):
        raise ctypes.WinError()
    return counters.peak_working_set / 1024 ** 2


def device_memory(device):
    return {"cpu_peak_working_set_mib": cpu_peak_mib(),
            "cuda_peak_allocated_mib": (torch.cuda.max_memory_allocated(device) / 1024 ** 2
                                        if device.type == "cuda" else None)}


def ranked_manifest(manifests, split, minimum, seed):
    rows = [row for row in read_manifest(manifests / f"{split}.jsonl")
            if row["rate"] == RATE and row["frames"] >= minimum]
    return sorted(rows, key=lambda row: hashlib.sha256(
        f"{seed}:{split}:{row['utterance_id']}".encode()).digest())


def audio_plan(manifests, train_count, validation_count):
    rng = random.Random(SEED)
    result = {}
    for split, count in (("train", train_count), ("validation", validation_count)):
        rows = ranked_manifest(manifests, split, WAVE_SAMPLES, SEED)[:count]
        if len(rows) != count:
            raise ValueError(f"insufficient eligible {split} audio")
        result[split] = [dict(row, crop_start=rng.randrange(row["frames"] - WAVE_SAMPLES + 1),
                              crop_samples=WAVE_SAMPLES) for row in rows]
    return result


def load_codec(name, weights, amphion, device="cpu"):
    return (EnCodec(weights, device=device) if name == "encodec" else
            FACodec(weights, device=device, source=amphion))


def codec_metadata(codec):
    return {"codec": codec.name, "native_rate": codec.sample_rate, "hop": codec.hop_samples,
            "frames_per_second": codec.sample_rate / codec.hop_samples,
            "codebooks": codec.codebooks}


def encode_rows(codec, rows, data):
    waveforms = []
    for row in rows:
        pcm, rate = load_audio(data, row)
        start = row["crop_start"]
        audio = torch.from_numpy(pcm[start:start + row["crop_samples"]])
        if len(audio) != row["crop_samples"] or rate != RATE:
            raise ValueError(f"file no longer matches the audio plan: {row['path']}")
        waveforms.append(audio)
    sequences = [flatten_frames(packet.tokens).cpu() for packet in
                 codec.encode_batch(torch.stack(waveforms), RATE)]
    return torch.stack(sequences)


def architecture(codebooks, settings):
    return ModelConfig(codebooks, MAX_TOKENS, settings["width"], 4, settings["layers"],
                       factorized_embedding=True)


def batches(tokens, order, batch_size):
    for left in range(0, len(order), batch_size):
        yield tokens[order[left:left + batch_size]]


def forward_batch(model, sequences, device, *, suffix_only=False):
    inputs, targets = teacher_forcing_batch(list(sequences), model)
    inputs, targets = inputs.to(device), targets.to(device)
    if suffix_only:
        full_frames = targets.shape[-1] // model.config.codebooks
        context_frames = full_frames * CONTEXT_SAMPLES // WAVE_SAMPLES
        targets[:, :context_frames * model.config.codebooks] = IGNORE_TARGET
    logits = model(inputs)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten(),
                                             ignore_index=IGNORE_TARGET)
    return loss, int((targets != IGNORE_TARGET).sum().item())


def optimize(model, optimizer, sequences, device):
    optimizer.zero_grad(set_to_none=True)
    loss, tokens = forward_batch(model, sequences, device)
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.item(), tokens


def benchmark(args, device):
    codec = load_codec(args.codec, args.weights, args.amphion)
    plan = audio_plan(args.manifests, 12, 1)
    start = time.perf_counter()
    sequences = encode_rows(codec, plan["train"], args.data)
    seconds = time.perf_counter() - start
    metadata = codec_metadata(codec)
    del codec
    trials = []
    for width, batch_size in ((96, 2), (96, 4), (128, 4)):
        torch.manual_seed(SEED)
        model = SpeechLM(architecture(metadata["codebooks"], {"width": width, "layers": 2})).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        optimize(model, optimizer, sequences[:batch_size], device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for step in range(8):
            left = (step % (len(sequences) // batch_size)) * batch_size
            _, tokens = optimize(model, optimizer, sequences[left:left + batch_size], device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        trial = dict(width=width, layers=2, batch_size=batch_size, model_parameters=sum(
            p.numel() for p in model.parameters()), steps=8, seconds=elapsed,
            updates_per_sec=8 / elapsed, tokens_per_sec=8 * tokens / elapsed,
            audio_seconds_per_sec=8 * batch_size * (WAVE_SAMPLES / RATE) / elapsed,
            **device_memory(device))
        trials.append(trial)
        print(args.codec, trial, flush=True)
        del optimizer, model
    result = dict(device=str(device), torch=torch.__version__, threads=args.threads,
                  codec=metadata, codec_pilot_clips=len(sequences),
                  codec_seconds=seconds, codec_audio_seconds_per_sec=len(sequences) * 1.2 / seconds,
                  trials=trials)
    write_json(args.run / f"benchmark-{args.codec}.json", result)


def cache_tokens(args, plan, plan_hash, cache_device):
    directory = args.run / args.codec
    directory.mkdir(exist_ok=True)
    path = directory / "tokens.pt"
    if path.is_file():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["plan_hash"] != plan_hash or payload.get("codec_cache_device", "cpu") != cache_device:
            raise ValueError("cached codec tokens belong to another audio plan")
        return payload
    codec = load_codec(args.codec, args.weights, args.amphion, device=cache_device)
    if cache_device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    metadata = codec_metadata(codec)
    payload = {"plan_hash": plan_hash, "metadata": metadata, "codec_cache_device": cache_device}
    for split, rows in plan.items():
        chunks = []
        for left in range(0, len(rows), 8):
            chunks.append(encode_rows(codec, rows[left:left + 8], args.data))
            if (left + 8) % 64 == 0 or left + 8 >= len(rows):
                print(args.codec, "cached", split, min(left + 8, len(rows)), "/", len(rows), flush=True)
        payload[split] = torch.cat(chunks)
    payload["codec_cache_seconds"] = time.perf_counter() - start
    payload["codec_cache_peak_cuda_mib"] = device_memory(torch.device(cache_device))["cuda_peak_allocated_mib"]
    save_state(path, payload)
    return payload


@torch.no_grad()
def validation_loss(model, tokens, batch_size, device):
    model.eval()
    total, count = 0.0, 0
    for sequences in batches(tokens, torch.arange(len(tokens)), batch_size):
        loss, valid = forward_batch(model, sequences, device, suffix_only=True)
        total += loss.item() * valid
        count += valid
    model.train()
    return total / count


def train(args, device):
    directory = args.run / args.codec
    plan_file = args.run / "audio-plan.json"
    settings_file = args.run / "settings.json"
    plan_bytes = plan_file.read_bytes()
    settings_bytes = settings_file.read_bytes()
    plan_hash = hashlib.sha256(plan_bytes).hexdigest()
    run_hash = hashlib.sha256(plan_bytes + settings_bytes).hexdigest()
    plan, settings = json.loads(plan_bytes), json.loads(settings_bytes)
    if settings["device"] != str(device):
        raise ValueError("training device differs from the budgeted configuration")
    cache = cache_tokens(args, plan, plan_hash, settings.get("codec_cache_device", "cpu"))
    train_tokens, val_tokens = cache["train"], cache["validation"]
    batch_size = settings["batch_size"]
    if len(train_tokens) % batch_size:
        raise ValueError("training count must be divisible by batch size")
    steps_per_epoch = len(train_tokens) // batch_size
    total_steps = steps_per_epoch * settings["epochs"]
    config = architecture(cache["metadata"]["codebooks"], settings)
    torch.manual_seed(SEED)
    model = SpeechLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    latest = directory / "latest.pt"
    log_path = directory / "train.jsonl"
    steps_done, elapsed_saved, checkpoints = 0, 0.0, []
    if latest.is_file():
        # AdamW keeps non-capturable step counters on the CPU; the optimizer moves moment tensors.
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["run_hash"] != run_hash or state["codec"] != args.codec:
            raise ValueError("checkpoint is incompatible with the current codec or run configuration")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        steps_done = state["step"]
        elapsed_saved = state["elapsed_training_seconds"]
        checkpoints = state["checkpoints"]
        if steps_done > total_steps:
            raise ValueError("checkpoint step exceeds configured budget")
        if log_path.exists():
            lines = log_path.read_text(encoding="utf-8").splitlines()
            if len(lines) < steps_done:
                raise ValueError("training log ends before the checkpoint step")
            log_path.write_text("".join(line + "\n" for line in lines[:steps_done]), encoding="utf-8")
        print(args.codec, "resumed from step", steps_done, flush=True)
    elif log_path.exists():
        # A run that stopped before its first committed checkpoint restarts at step one.
        log_path.write_text("", encoding="utf-8")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    stop_after = args.stop_after or total_steps
    if not 1 <= stop_after <= total_steps:
        raise ValueError("invalid step limit")
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        for epoch in range(steps_done // steps_per_epoch, settings["epochs"]):
            shuffle = torch.Generator().manual_seed(SEED + epoch)
            order = torch.randperm(len(train_tokens), generator=shuffle)
            for offset, sequences in enumerate(batches(train_tokens, order, batch_size)):
                step = epoch * steps_per_epoch + offset + 1
                if step <= steps_done:
                    continue
                loss, tokens = optimize(model, optimizer, sequences, device)
                elapsed = elapsed_saved + time.perf_counter() - started
                record = dict(step=step, epoch=epoch + 1, loss=loss, tokens=tokens,
                              elapsed_training_seconds=elapsed, **device_memory(device))
                if step % settings["checkpoint_interval"] == 0 or step in (stop_after, total_steps):
                    selection_loss = validation_loss(model, val_tokens, batch_size, device)
                    name = f"step-{step:04d}.pt"
                    checkpoints.append({"step": step, "path": name, "validation_suffix_ce": selection_loss})
                    payload = dict(model=asdict(config), codec=args.codec, state_dict=model.state_dict(),
                                   step=step, run_hash=run_hash)
                    save_state(directory / name, payload)
                    record["validation_suffix_ce"] = selection_loss
                    elapsed = elapsed_saved + time.perf_counter() - started
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    save_state(latest, dict(**payload, optimizer=optimizer.state_dict(),
                                            checkpoints=checkpoints, elapsed_training_seconds=elapsed))
                    print(args.codec, record, flush=True)
                else:
                    log.write(json.dumps(record) + "\n")
                if step >= stop_after:
                    break
            if epoch * steps_per_epoch + offset + 1 >= stop_after:
                break
    selected = min(checkpoints, key=lambda item: (item["validation_suffix_ce"], item["step"]))
    report = dict(codec=cache["metadata"], model=asdict(config),
                  parameters=sum(p.numel() for p in model.parameters()),
                  plan_hash=plan_hash, run_hash=run_hash, torch=torch.__version__,
                  device=str(device), training_clips=len(train_tokens), validation_clips=len(val_tokens),
                  source_audio_seconds=len(train_tokens) * WAVE_SAMPLES / RATE,
                  steps=checkpoints[-1]["step"], budgeted_steps=total_steps, batch_size=batch_size,
                  effective_train_audio_seconds=checkpoints[-1]["step"] * batch_size * WAVE_SAMPLES / RATE,
                  tokens_per_step=train_tokens.shape[-1] * batch_size,
                  seen_train_tokens=checkpoints[-1]["step"] * train_tokens.shape[-1] * batch_size,
                  elapsed_training_seconds=elapsed_saved + time.perf_counter() - started,
                  codec_cache_seconds=cache["codec_cache_seconds"],
                  codec_cache_device=cache.get("codec_cache_device", "cpu"),
                  codec_cache_peak_cuda_mib=cache.get("codec_cache_peak_cuda_mib"),
                  checkpoints=checkpoints, selected=selected, **device_memory(device))
    write_json(directory / "training.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("benchmark", "train"))
    parser.add_argument("--codec", choices=("encodec", "facodec"), required=True)
    parser.add_argument("--run", type=Path, default=Path("stage4-run"))
    parser.add_argument("--data", type=Path, default=Path("data/wsj0"))
    parser.add_argument("--manifests", type=Path, default=Path("manifests"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--amphion", type=Path, default=Path("Amphion"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    (benchmark if args.mode == "benchmark" else train)(args, device)
