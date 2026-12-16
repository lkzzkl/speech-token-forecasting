"""Select a validation protocol or score the already locked test cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from statistics import mean

from stage2_smoke import DNSMOS, attempt, metric
from stage3_score import CODECS, METRICS, scoring_audio

RATE = 16000
BLOCK_SAMPLES = 3200
WORKER_DNS = None


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cohort_summary(rows, methods):
    by_id = {}
    for row in rows:
        by_id.setdefault(row["id"], []).append(row)
    expected = {(codec, method) for codec in CODECS for method in methods}
    valid = sorted(name for name, group in by_id.items()
                   if {(r["codec"], r["method"]) for r in group} == expected
                   and all(r[key]["status"] == "passed" for r in group for key in METRICS))
    table = []
    for codec in CODECS:
        for method in methods:
            shared = [r for name in valid for r in by_id[name]
                      if r["codec"] == codec and r["method"] == method]
            entry = {"codec": codec, "method": method, "n": len(shared)}
            if shared:
                entry.update(stoi=mean(r["stoi"]["result"] for r in shared),
                             pesq=mean(r["pesq"]["result"] for r in shared),
                             dnsmos_ovrl=mean(r["dnsmos"]["result"]["OVRL"] for r in shared))
            table.append(entry)
    return valid, table


def init_worker(weights):
    global WORKER_DNS
    WORKER_DNS = DNSMOS(weights / "sig_bak_ovr.onnx")


def score_case(root, mode, plan_sha, methods, blocks_list, item, dns):
    rows = {blocks: [] for blocks in blocks_list}
    full_frames = max(blocks_list) * BLOCK_SAMPLES
    timings = {}
    checkpoints = {}
    execution = None
    name = item["utterance_id"]
    reference_digests = set()
    for codec in CODECS:
        directory = root / mode / codec / name
        render = read_json(directory / "render.json")
        if render["plan_sha256"] != plan_sha or render["scoring_samples"] != full_frames:
            raise ValueError(f"render does not match scoring plan: {directory}")
        if execution is None:
            execution = render["execution"]
        if render["execution"] != execution:
            raise ValueError("evaluation execution changed within the utterance")
        checkpoints[codec] = render["checkpoint"]
        timings[codec] = render["total_seconds"]
        reference_file = directory / "reference.wav"
        reference_hash = digest(reference_file)
        reference_digests.add(reference_hash)
        reference = scoring_audio(reference_file, full_frames, RATE)
        for method in methods:
            prediction_file = directory / f"{method}.wav"
            prediction = scoring_audio(prediction_file, full_frames, RATE)
            prediction_hash = digest(prediction_file)
            for blocks in blocks_list:
                count = blocks * BLOCK_SAMPLES
                result = {"id": name, "codec": codec, "method": method, "samples": count,
                          "reference_wav_sha256": reference_hash,
                          "prediction_wav_sha256": prediction_hash}
                for key in METRICS:
                    result[key] = attempt(lambda: metric(key, prediction[:count],
                                                         reference[:count], RATE, dns))
                rows[blocks].append(result)
    if len(reference_digests) != 1:
        raise ValueError(f"codecs used different references: {name}")
    return rows, timings, checkpoints, execution


def score_case_worker(job):
    return score_case(*job, WORKER_DNS)


def collect_scores(root, mode, plan, plan_sha, methods, blocks_list, weights, dns, workers):
    jobs = [(root, mode, plan_sha, methods, blocks_list, item) for item in plan["rows"]]
    if workers == 1:
        yield from (score_case(*job, dns) for job in jobs)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                                 initargs=(weights,)) as pool:
            yield from pool.map(score_case_worker, jobs)


def score_audio(root, mode, plan, plan_sha, methods, blocks_list, weights, dns, workers):
    rows = {blocks: [] for blocks in blocks_list}
    timings = {codec: [] for codec in CODECS}
    checkpoints = {}
    execution = None
    cases = collect_scores(root, mode, plan, plan_sha, methods, blocks_list, weights, dns, workers)
    for index, (case_rows, durations, snapshots, current_execution) in enumerate(cases, start=1):
        if execution is None:
            execution = current_execution
        if current_execution != execution:
            raise ValueError("evaluation execution changed within the scoring run")
        for codec in CODECS:
            checkpoint = snapshots[codec]
            if checkpoints.setdefault(codec, checkpoint) != checkpoint:
                raise ValueError(f"checkpoint changed while rendering: {codec}")
            if mode == "test" and checkpoint != plan["checkpoints"][codec]:
                raise ValueError(f"render used an unlocked checkpoint: {codec}")
            timings[codec].append(durations[codec])
        for blocks in blocks_list:
            rows[blocks].extend(case_rows[blocks])
        if index % 10 == 0 or index == len(plan["rows"]):
            print(mode, "scored", index, "/", len(plan["rows"]), flush=True)
    candidates = []
    for blocks in blocks_list:
        valid, summary = cohort_summary(rows[blocks], methods)
        candidates.append({"score_blocks": blocks, "common_valid_ids": valid, "summary": summary,
                           "rows": rows[blocks]})
    return candidates, timings, checkpoints, execution


def score(root, mode, weights, workers):
    validation = mode == "validation"
    plan_path = root / ("validation-plan.json" if validation else "test-protocol.json")
    plan_sha = digest(plan_path)
    if not validation and (root / "test-protocol.sha256").read_text().strip() != plan_sha:
        raise ValueError("test protocol changed after locking")
    plan = read_json(plan_path)
    methods = list(plan["strategies"]) if validation else plan["methods"]
    blocks_list = plan["candidate_score_blocks"] if validation else [plan["score_blocks"]]
    dns = DNSMOS(weights / "sig_bak_ovr.onnx")
    configuration = {
        "sample_rate": RATE, "stoi_extended": False, "pesq_mode": "wb",
        "dnsmos_window_samples": dns.length, "dnsmos_short_audio": "repeat",
        "dnsmos_primary": "OVRL", "dnsmos_outputs": ["SIG", "BAK", "OVRL"],
        "versions": {p: importlib.metadata.version(p) for p in ("pystoi", "pesq", "onnxruntime")},
    }
    if not validation and configuration != plan["metrics"]:
        raise ValueError("metric version or configuration differs from validation lock")
    candidates, timings, checkpoints, execution = score_audio(
        root, mode, plan, plan_sha, methods, blocks_list, weights, dns, workers
    )
    if not validation and execution != plan["execution"]:
        raise ValueError("test execution differs from locked validation execution")
    selected = max(candidates, key=lambda c: (len(c["common_valid_ids"]), c["score_blocks"]))
    report = {"plan_sha256": plan_sha, "metric_settings": configuration, "candidates": candidates,
              "render_times_seconds": timings, "checkpoints": checkpoints, "execution": execution,
              "expected_rows_per_window": len(plan["rows"]) * len(CODECS) * len(methods),
              "scoring_workers": workers}
    write_json(root / f"{mode}-scores.json", report)
    if not selected["common_valid_ids"]:
        raise RuntimeError("no utterances have complete paired scores")
    if validation:
        average = {}
        for method in methods:
            rows = [row for row in selected["summary"] if row["method"] == method]
            average[method] = {"stoi": mean(row["stoi"] for row in rows),
                               "pesq": mean(row["pesq"] for row in rows)}
        strategy = max(average, key=lambda name: (average[name]["stoi"], average[name]["pesq"]))
        # Same-machine pilot for both renderers, with margin for the oracle and baseline.
        upper = sum(sorted(values)[math.ceil(.75 * len(values)) - 1] for values in timings.values())
        selection = {"validation_plan_sha256": plan_sha, "validation_scores_sha256":
                     digest(root / "validation-scores.json"),
                     "metric_settings": configuration, "score_blocks": selected["score_blocks"],
                     "strategy": strategy, "strategy_validation_means": average,
                     "window_selection_rule": "most complete pairs, then longer window",
                     "strategy_selection_rule": "highest shared-cohort STOI pooled across codecs, then PESQ",
                     "conservative_render_seconds_per_paired_utterance": upper * 1.25,
                     "checkpoints": checkpoints, "execution": execution,
                     "common_valid_ids": selected["common_valid_ids"]}
        write_json(root / "validation-selection.json", selection)
        print("selected", strategy, "blocks", selected["score_blocks"], flush=True)
    for entry in selected["summary"]:
        print(entry, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validation", "test"))
    parser.add_argument("--run", type=Path, default=Path("stage4-run"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    score(args.run, args.mode, args.weights, args.workers)
