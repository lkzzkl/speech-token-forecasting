"""Freeze evaluation cohorts and render rolling suffix predictions with local codecs."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import torch
from torchaudio.functional import resample

from stage2_smoke import load_audio
from stage3_lm import ModelConfig, SpeechLM, generate_batch
from stage3_run import to_frames, write_wav
from stage4_train import CONTEXT_SAMPLES, RATE, SEED, device_memory, load_codec, ranked_manifest, write_json

TARGET = 3200
VALIDATION_BLOCKS = 10
STRATEGIES = {"greedy": {"top_k": 1, "temperature": 1.0},
              "top8": {"top_k": 8, "temperature": 0.85}}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case(row, blocks):
    # A deterministic offset on the common 200 ms grid, independent of model output.
    seed = int.from_bytes(hashlib.sha256(f"{SEED}:cut:{row['utterance_id']}".encode()).digest()[:8],
                          "big")
    final_left = row["frames"] - CONTEXT_SAMPLES - blocks * TARGET
    if final_left < 0:
        raise ValueError("utterance too short for the evaluation plan")
    left = (seed % (final_left // TARGET + 1)) * TARGET
    starts = [left + CONTEXT_SAMPLES + index * TARGET for index in range(blocks)]
    return {"utterance_id": row["utterance_id"], "path": row["path"], "pcm_sha256": row["pcm_sha256"],
            "rate": RATE, "context_samples": CONTEXT_SAMPLES, "target_samples": TARGET,
            "target_starts": starts, "score_start": starts[0], "score_stop": starts[-1] + TARGET,
            "sampling_seed": seed % (2 ** 63)}


def validation_plan(args):
    candidates = ranked_manifest(args.manifests, "validation", CONTEXT_SAMPLES + 10 * TARGET, SEED + 1)
    audio_plan = json.loads((args.run / "audio-plan.json").read_text(encoding="utf-8"))
    excluded = {row["utterance_id"] for row in audio_plan["validation"]}
    excluded.update(("050a0501", "050a0502"))
    cohort = [row for row in candidates if row["utterance_id"] not in excluded][:8]
    write_json(args.run / "validation-plan.json", {
        "candidate_score_blocks": [5, 10], "strategies": STRATEGIES,
        "rows": [case(row, VALIDATION_BLOCKS) for row in cohort]})


def lock_test(args):
    path = args.run / "test-protocol.json"
    if path.exists():
        raise FileExistsError(f"test protocol already locked: {path}")
    selection_path = args.run / "validation-selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    validation_path = args.run / "validation-plan.json"
    if digest(validation_path) != selection["validation_plan_sha256"]:
        raise ValueError("validation plan changed after selecting the protocol")
    strategies = json.loads(validation_path.read_text(encoding="utf-8"))["strategies"]
    blocks = selection["score_blocks"]
    # Keep eligibility common to both candidate validation window lengths.
    minimum = CONTEXT_SAMPLES + VALIDATION_BLOCKS * TARGET
    eligible = ranked_manifest(args.manifests, "test", minimum, SEED + 2)
    with (args.manifests / "test.jsonl").open(encoding="utf-8") as source:
        source_count = sum(1 for _ in source)
    if not eligible:
        raise ValueError("no eligible test utterances")
    # The budget is for both renderers together; scoring runs separately.
    estimated_per_utterance = selection["conservative_render_seconds_per_paired_utterance"]
    settings = json.loads((args.run / "settings.json").read_text(encoding="utf-8"))
    budget = settings["planned_test_render_budget_seconds"]
    count = min(len(eligible), max(1, int(budget / estimated_per_utterance)))
    protocol = {"frozen_selection_sha256": digest(selection_path),
                "test_manifest_sha256": digest(args.manifests / "test.jsonl"),
                "all_manifest_utterances": source_count, "eligible_utterances": len(eligible),
                "too_short_utterances": source_count - len(eligible), "locked_count": count,
                "budget_omissions": len(eligible) - count, "render_budget_seconds": budget,
                "estimated_full_render_seconds": estimated_per_utterance * len(eligible),
                "rank_seed": SEED + 2, "score_blocks": blocks, "sample_rate": RATE,
                "metrics": selection["metric_settings"], "strategy": selection["strategy"],
                "strategy_parameters": strategies[selection["strategy"]],
                "checkpoints": selection["checkpoints"], "execution": selection["execution"],
                "methods": ["transformer", "repeat_last", "oracle"],
                "rows": [case(row, blocks) for row in eligible[:count]]}
    write_json(path, protocol)
    (args.run / "test-protocol.sha256").write_text(digest(path) + "\n", encoding="utf-8")
    print("locked", count, "/", len(eligible), "eligible utterances", flush=True)


def warm_model(args, mode, protocol):
    directory = args.run / args.codec
    training = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    selected = training["selected"]
    path = directory / selected["path"]
    if mode == "test":
        locked = protocol["checkpoints"][args.codec]
        if selected["step"] != locked["step"] or digest(path) != locked["sha256"]:
            raise ValueError("selected checkpoint no longer matches the locked test protocol")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["codec"] != args.codec or checkpoint["run_hash"] != training["run_hash"]:
        raise ValueError("checkpoint and training report disagree")
    model = SpeechLM(ModelConfig(**checkpoint["model"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(args.device).eval(), {"step": selected["step"], "sha256": digest(path),
                          "path": str(path.relative_to(args.run))}


def crop_decode(codec, packets, generated):
    packets = [replace(packet,
                       tokens=torch.cat((packet.tokens, suffix.to(packet.tokens.device)), dim=-1),
                       sample_count=(packet.tokens.shape[-1] + suffix.shape[-1]) * packet.hop_samples)
               for packet, suffix in zip(packets, generated)]
    waveform = resample(codec.decode_batch(packets), codec.sample_rate, RATE)
    if waveform.shape[-1] != CONTEXT_SAMPLES + TARGET:
        raise ValueError("native codec frame grid does not align with scoring interval")
    return waveform[:, CONTEXT_SAMPLES:].flatten().cpu()


@torch.inference_mode()
def render_case(args, mode, model, codec, row, directory, method_settings, plan_sha, checkpoint):
    meta_path = directory / "render.json"
    execution = {"model_device": args.device, "codec_device": args.codec_device,
                 "torch": torch.__version__}
    names = list(method_settings) if mode == "validation" else ["transformer", "repeat_last", "oracle"]
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        paths = [directory / f"{method}.wav" for method in [*names, "reference"]]
        if (meta["plan_sha256"] != plan_sha or meta["checkpoint"] != checkpoint
                or meta["execution"] != execution):
            raise ValueError(f"stale evaluation result: {meta_path}")
        if all(path.exists() for path in paths):
            return meta

    started = time.perf_counter()
    signal, rate = load_audio(args.data, row)
    if rate != RATE or row["score_stop"] > len(signal):
        raise ValueError("evaluation audio no longer matches the plan")
    pcm = (signal * 32768).astype("<i2").tobytes()
    if hashlib.sha256(b"16000:1:2:" + pcm).hexdigest() != row["pcm_sha256"]:
        raise ValueError("evaluation PCM hash differs from the frozen manifest")
    wave = torch.from_numpy(signal)
    starts = row["target_starts"]
    # Build the waveform prefix batch by slicing before any codec computation.
    prefixes = torch.stack([wave[start - CONTEXT_SAMPLES:start] for start in starts])
    packets = codec.encode_batch(prefixes, rate)
    tokens = torch.stack([packet.tokens for packet in packets])
    frames = to_frames(TARGET, rate, codec)
    prepared = time.perf_counter()
    generated = {}
    for method, strategy in method_settings.items():
        rng = torch.Generator(device=args.device).manual_seed(row["sampling_seed"])
        generated[method] = generate_batch(model, tokens, frames, generator=rng, **strategy)
    if mode == "test":
        generated["repeat_last"] = tokens[:, :, -1:].expand(-1, -1, frames)
        oracle_waves = torch.stack([wave[start - CONTEXT_SAMPLES:start + TARGET] for start in starts])
        oracle = codec.encode_batch(oracle_waves, rate)
        generated["oracle"] = torch.stack([packet.tokens[:, tokens.shape[-1]:] for packet in oracle])
    ready = time.perf_counter()
    directory.mkdir(parents=True, exist_ok=True)
    reference = wave[row["score_start"]:row["score_stop"]]
    write_wav(directory / "reference.wav", reference, rate)
    for method, suffix in generated.items():
        expected = (len(packets), codec.codebooks, frames)
        if suffix.shape != expected or suffix.min() < 0 or suffix.max() >= 1024:
            raise ValueError(f"invalid token output for {method}")
        result = crop_decode(codec, packets, suffix)
        if result.shape != reference.shape:
            raise ValueError(f"unaligned output for {method}")
        write_wav(directory / f"{method}.wav", result, rate)
    finished = time.perf_counter()
    meta = {"id": row["utterance_id"], "plan_sha256": plan_sha, "checkpoint": checkpoint,
            "rate": rate, "scoring_samples": reference.numel(), "generated_frames_per_block": frames,
            "prefix_frames": tokens.shape[-1], "prefix_encode_seconds": prepared - started,
            "token_generation_seconds": ready - prepared, "decode_and_write_seconds": finished - ready,
            "total_seconds": finished - started, "execution": execution,
            **device_memory(torch.device(args.device))}
    write_json(meta_path, meta)
    return meta


def render(args):
    is_test = args.mode == "test"
    path = args.run / ("test-protocol.json" if is_test else "validation-plan.json")
    plan_sha = digest(path)
    if is_test and (args.run / "test-protocol.sha256").read_text().strip() != plan_sha:
        raise ValueError("test protocol changed after locking")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if is_test and (digest(args.manifests / "test.jsonl") != protocol["test_manifest_sha256"]
                    or digest(args.run / "validation-selection.json") != protocol["frozen_selection_sha256"]):
        raise ValueError("the test manifest or validation selection changed after locking")
    execution = {"model_device": args.device, "codec_device": args.codec_device,
                 "torch": torch.__version__}
    if is_test and protocol["execution"] != execution:
        raise ValueError("test execution environment does not match locked validation selection")
    model, checkpoint = warm_model(args, args.mode, protocol)
    codec = load_codec(args.codec, args.weights, args.amphion, device=args.codec_device)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    settings = {"transformer": protocol["strategy_parameters"]} if is_test else protocol["strategies"]
    output = args.run / args.mode / args.codec
    rows = protocol["rows"]
    results = []
    for index, row in enumerate(rows, start=1):
        result = render_case(args, args.mode, model, codec, row, output / row["utterance_id"],
                             settings, plan_sha, checkpoint)
        results.append(result)
        if index % 5 == 0 or index == len(rows):
            print(args.mode, args.codec, index, "/", len(rows),
                  "last_seconds", round(result["total_seconds"], 2), flush=True)
    write_json(output / "renders.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan-validation", "validation", "lock-test", "test"))
    parser.add_argument("--codec", choices=("encodec", "facodec"))
    parser.add_argument("--run", type=Path, default=Path("stage4-run"))
    parser.add_argument("--data", type=Path, default=Path("data/wsj0"))
    parser.add_argument("--manifests", type=Path, default=Path("manifests"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--amphion", type=Path, default=Path("Amphion"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--codec-device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if "cuda" in (args.device, args.codec_device) and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.mode == "plan-validation":
        validation_plan(args)
    elif args.mode == "lock-test":
        lock_test(args)
    else:
        if args.codec is None:
            parser.error("--codec is required when rendering")
        render(args)
