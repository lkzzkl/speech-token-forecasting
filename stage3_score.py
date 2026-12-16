"""Score the saved, sample-aligned validation WAVs using stage 2 metrics."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
from statistics import mean

import numpy as np

from stage2_data import read_pcm
from stage2_smoke import DNSMOS, attempt, metric

METHODS = ("transformer", "repeat_last", "oracle")
METRICS = ("stoi", "pesq", "dnsmos")
CODECS = ("encodec", "facodec")


def scoring_audio(path, expected_frames, rate):
    pcm, sample_rate, channels, width, frames, container = read_pcm(path)
    if (sample_rate, channels, width, frames, container) != (rate, 1, 2, expected_frames, "WAV"):
        raise ValueError(f"scoring format or length mismatch: {path}")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


def score(root, weights):
    dns = DNSMOS(weights / "sig_bak_ovr.onnx")
    results = []
    references = {}
    for codec in CODECS:
        output = root / codec
        run = json.loads((output / "run.json").read_text(encoding="utf-8"))
        for sample in run["validation"]:
            name, frames, rate = sample["id"], sample["waveform_samples"], sample["rate"]
            directory = output / name
            reference_path = directory / "reference.wav"
            reference = scoring_audio(reference_path, frames, rate)
            digest = hashlib.sha256(reference_path.read_bytes()).hexdigest()
            if references.setdefault(name, digest) != digest:
                raise ValueError(f"different scoring reference across codecs: {name}")
            for method in METHODS:
                prediction = scoring_audio(directory / f"{method}.wav", frames, rate)
                row = {"codec": codec, "id": name, "method": method, "samples": frames,
                       "sample_rate": rate, "reference_sha256": digest}
                for key in METRICS:
                    row[key] = attempt(lambda: metric(key, prediction, reference, rate, dns))
                results.append(row)

    valid_ids = set(references)
    for row in results:
        if any(row[key]["status"] != "passed" for key in METRICS):
            valid_ids.discard(row["id"])
    coverage = {name: sum(row["id"] == name for row in results) for name in references}
    valid_ids = {name for name in valid_ids if coverage[name] == len(CODECS) * len(METHODS)}

    summary = []
    for codec in CODECS:
        for method in METHODS:
            rows = [r for r in results if r["codec"] == codec and r["method"] == method
                    and r["id"] in valid_ids]
            entry = {"codec": codec, "method": method, "n": len(rows)}
            if rows:
                entry.update(stoi=mean(r["stoi"]["result"] for r in rows),
                             pesq=mean(r["pesq"]["result"] for r in rows),
                             dnsmos_ovrl=mean(r["dnsmos"]["result"]["OVRL"] for r in rows))
            summary.append(entry)
    versions = {package: importlib.metadata.version(package)
                for package in ("pystoi", "pesq", "onnxruntime")}
    report = {"versions": versions, "stoi_extended": False, "pesq_mode": "wb",
              "dns_window_samples": dns.length, "dns_hop_samples": dns.hop,
              "dns_short_audio": "repeat", "dns_output": ["SIG", "BAK", "OVRL"],
              "common_valid_ids": sorted(valid_ids), "summary": summary, "rows": results}
    (root / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")
    for entry in summary:
        print(entry)
    if valid_ids != set(references):
        raise RuntimeError("one or more validation utterances failed scoring; see scores.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    args = parser.parse_args()
    score(args.run, args.weights)
