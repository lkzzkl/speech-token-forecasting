"""Export the locked test results and diagnose acoustic errors from stored WAVs."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean
import wave

import numpy as np

from stage3_score import scoring_audio
from stage4_score import cohort_summary
from stage2_smoke import DNSMOS, attempt, metric

ROOT = Path("stage4-final")
OUT = Path("stage5-results")
RATE = 16000
BLOCK = 3200
PAPER = "https://pmc.ncbi.nlm.nih.gov/articles/PMC13290275/"
PAPER_ROWS = {
    ("encodec", "transformer"): (.616, 2.923, 3.416),
    ("encodec", "oracle"): (.845, 3.220, 3.647),
    ("facodec", "transformer"): (.849, 3.221, 3.558),
    ("facodec", "oracle"): (.889, 3.420, 3.659),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def results():
    lock_file = ROOT / "test-protocol.json"
    lock = read(lock_file)
    scores_file = ROOT / "test-scores.json"
    scores = read(scores_file)
    expected = read(ROOT / "verification.json")
    assert hashlib.sha256(lock_file.read_bytes()).hexdigest() == scores["plan_sha256"]
    assert hashlib.sha256(scores_file.read_bytes()).hexdigest() == expected["scoring"]["score_sha256"]
    candidate, = scores["candidates"]
    cases = {r["utterance_id"]: r for r in lock["rows"]}
    valid, summary = cohort_summary(candidate["rows"], lock["methods"])
    assert valid == candidate["common_valid_ids"] and summary == candidate["summary"]
    rows = []
    for row in candidate["rows"]:
        case = cases[row["id"]]
        dns = row["dnsmos"].get("result", {})
        errors = [f"{m}: {row[m].get('error', '')}" for m in ("stoi", "pesq", "dnsmos")
                  if row[m]["status"] != "passed"]
        rows.append(dict(codec=row["codec"], method=row["method"], utterance_id=row["id"],
                         block_ms=case["target_samples"] * 1000 // RATE, blocks=len(case["target_starts"]),
                         score_start_s=case["score_start"] / RATE, score_stop_s=case["score_stop"] / RATE,
                         score_window_ms=row["samples"] * 1000 // RATE,
                         common_valid_n=int(row["id"] in valid), stoi=row["stoi"].get("result"),
                         pesq_wb=row["pesq"].get("result"), dnsmos_ovrl=dns.get("OVRL"),
                         dnsmos_sig=dns.get("SIG"), dnsmos_bak=dns.get("BAK"),
                         status="failed" if errors else "passed", error=" | ".join(errors),
                         reference_wav_sha256=row["reference_wav_sha256"],
                         prediction_wav_sha256=row["prediction_wav_sha256"]))
    assert len({(r["codec"], r["method"], r["utterance_id"]) for r in rows}) == len(rows)
    export("per_utterance.csv", rows)
    main = [dict(codec=r["codec"], method=r["method"], block_ms=200, blocks=10,
                 score_window_ms=2000, common_valid_n=r["n"], stoi=r["stoi"],
                 pesq_wb=r["pesq"], dnsmos_ovrl=r["dnsmos_ovrl"]) for r in summary]
    export("main_results.csv", main)
    comparison = []
    for r in main:
        paper_values = PAPER_ROWS.get((r["codec"], r["method"]), (None, None, None))
        comparison.append(dict(codec=r["codec"], method=r["method"],
            project_native_frame_ms=1000 / (75 if r["codec"] == "encodec" else 80),
            project_block_ms=r["block_ms"], project_score_window_ms=r["score_window_ms"],
            project_valid_n=r["common_valid_n"], project_stoi=r["stoi"], project_pesq_wb=r["pesq_wb"],
            project_dnsmos_ovrl=r["dnsmos_ovrl"],
            paper_frame_ms=(20 if r["codec"] == "encodec" else 12.5) if paper_values[0] else None,
            paper_stoi=paper_values[0], paper_pesq=paper_values[1], paper_dnsmos=paper_values[2],
            paper_source=PAPER + "#T4" if paper_values[0] else None,
            comparability="descriptive only: different horizon, scored region and metric settings"
            if paper_values[0] else "no corresponding Table 4 row"))
    export("paper_table4_comparison.csv", comparison)
    paired = []
    indexed = {(r["codec"], r["method"], r["utterance_id"]): r for r in rows}
    comparisons = [(c, "transformer", c, m) for c in ("encodec", "facodec")
                   for m in ("repeat_last", "oracle")]
    comparisons += [("facodec", m, "encodec", m) for m in lock["methods"]]
    for a, ma, b, mb in comparisons:
        for key in ("stoi", "pesq_wb", "dnsmos_ovrl"):
            values = [indexed[a, ma, sample][key] - indexed[b, mb, sample][key] for sample in valid]
            paired.append(dict(codec_a=a, method_a=ma, codec_b=b, method_b=mb, metric=key,
                               n=len(values), mean_delta_a_minus_b=mean(values),
                               higher_a=sum(v > 0 for v in values), tied=sum(v == 0 for v in values),
                               lower_a=sum(v < 0 for v in values)))
    export("paired_differences.csv", paired)
    failed = Counter(r["error"] for r in rows if r["status"] == "failed")
    assert lock["all_manifest_utterances"] == len(cases) + lock["too_short_utterances"] + lock["budget_omissions"]
    export("coverage.csv", [
        dict(unit="utterance", status="excluded", count=lock["too_short_utterances"], reason="shorter than 3 s"),
        dict(unit="utterance", status="excluded", count=lock["budget_omissions"], reason="outside locked 300 s render budget"),
        dict(unit="utterance", status="included", count=len(valid), reason="complete paired metrics"),
        dict(unit="codec-method row", status="failed", count=sum(failed.values()),
             reason=" | ".join(f"{k} ({v})" for k, v in failed.items()) or "none"),
    ])
    return cases, valid


def write_audio(path, samples):
    pcm = np.rint(samples * 32768).clip(-32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        file.writeframes(pcm.tobytes())


def errors(cases, ids):
    seam, drop = [], []
    for codec in ("encodec", "facodec"):
        for sample in ids:
            directory = ROOT / "test" / codec / sample
            model, ref, oracle = [scoring_audio(directory / (m + ".wav"), 32000, RATE)
                                  for m in ("transformer", "reference", "oracle")]
            for cut in range(BLOCK, len(ref), BLOCK):
                jumps = [float(abs(x[cut] - x[cut - 1])) for x in (model, ref, oracle)]
                baseline = float(np.quantile(np.abs(np.diff(model[cut-160:cut+160])),
                                             .95))
                seam.append((jumps[0] - max(jumps[1:]), codec, sample, cut, jumps, baseline))
            for start in range(0, len(ref), BLOCK):
                # Compare the first and last 50 ms inside one decoded 200 ms block.
                segments = (slice(start, start + 800), slice(start + 2400, start + BLOCK))
                rms = [[float(np.sqrt(np.mean(x[s] ** 2))) for s in segments]
                       for x in (model, ref, oracle)]
                if min(rms[1]) < .025 or rms[2][1] < .65 * rms[1][1]:
                    continue
                ratios = [20 * np.log10(max(rms[0][i], 1e-7) / rms[1][i]) for i in range(2)]
                if abs(ratios[0]) <= 4:
                    drop.append((ratios[1], codec, sample, start, rms, ratios))
    selected = [("boundary_jump", max(seam)), ("late_energy_loss", min(drop))]
    evidence = []
    for kind, (_, codec, sample, index, raw, secondary) in selected:
        folder = OUT / kind
        folder.mkdir(exist_ok=True)
        lo, hi = ((index - 800, index + 800) if kind == "boundary_jump"
                  else (index, index + BLOCK))
        for method in ("reference", "transformer", "repeat_last", "oracle"):
            x = scoring_audio(ROOT / "test" / codec / sample / f"{method}.wav", 32000, RATE)
            write_audio(folder / f"{method}.wav", x[lo:hi])
        evidence.append(dict(kind=kind, codec=codec, id=sample, scoring_time_s=index/RATE,
                             source_time_s=(cases[sample]["score_start"]+index)/RATE,
                             values=raw, additional=secondary))
    (OUT / "error_evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence))


def extension():
    validation = read(ROOT / "validation-plan.json")
    dns = DNSMOS(Path("weights/sig_bak_ovr.onnx"))
    ramp = np.linspace(0, 1, 80, dtype=np.float32)
    rows = []
    for codec in ("encodec", "facodec"):
        for sample in validation["rows"]:
            name = sample["utterance_id"]
            folder = ROOT / "validation" / codec / name
            ref, prediction = [scoring_audio(folder / f"{m}.wav", 32000, RATE)
                               for m in ("reference", "greedy")]
            faded = prediction.copy()
            for cut in range(BLOCK, len(ref), BLOCK):
                faded[cut-80:cut] *= ramp[::-1]
                faded[cut:cut+80] *= ramp
            for method, x in (("original", prediction), ("5ms_fade", faded)):
                results = {m: attempt(lambda: metric(m, x, ref, RATE, dns))
                           for m in ("stoi", "pesq", "dnsmos")}
                rows.append(dict(codec=codec, utterance_id=name, method=method,
                    stoi=results["stoi"].get("result"), pesq_wb=results["pesq"].get("result"),
                    dnsmos_ovrl=results["dnsmos"].get("result", {}).get("OVRL"),
                    errors=" | ".join(r["error"] for r in results.values() if r["status"] != "passed")))
    export("validation_fade_extension.csv", rows)
    for codec in ("encodec", "facodec"):
        pairs = {method: {r["utterance_id"]: r for r in rows if r["codec"] == codec
                         and r["method"] == method and not r["errors"]}
                 for method in ("original", "5ms_fade")}
        shared = set(pairs["original"]) & set(pairs["5ms_fade"])
        print(codec, len(shared), {m: mean(pairs["5ms_fade"][i][m] - pairs["original"][i][m]
                                            for i in sorted(shared))
                                  for m in ("stoi", "pesq_wb", "dnsmos_ovrl")})


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    errors(*results())
    extension()
