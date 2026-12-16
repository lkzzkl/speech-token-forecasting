"""Recompute the formal six-row table from the archived utterance scores."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def verify(root, table):
    score_file = root / "test-scores.json"
    protocol_file = root / "test-protocol.json"
    scores = json.loads(score_file.read_bytes())
    protocol = json.loads(protocol_file.read_bytes())
    audit = json.loads((root / "verification.json").read_bytes())
    protocol_hash = hashlib.sha256(protocol_file.read_bytes()).hexdigest()
    if protocol_hash != scores["plan_sha256"] or protocol_hash != (
        root / "test-protocol.sha256"
    ).read_text().strip():
        raise ValueError("test protocol digest mismatch")
    if hashlib.sha256(score_file.read_bytes()).hexdigest() != audit["scoring"]["score_sha256"]:
        raise ValueError("score archive digest mismatch")
    candidate, = scores["candidates"]
    sample_ids = set(candidate["common_valid_ids"])
    codecs = tuple(protocol["checkpoints"])
    methods = protocol["methods"]
    groups = {(codec, method): {} for codec in codecs for method in methods}
    for row in candidate["rows"]:
        group = groups[row["codec"], row["method"]]
        if row["id"] in group:
            raise ValueError("duplicate score row")
        group[row["id"]] = row

    expected_ids = {r["utterance_id"] for r in protocol["rows"]}
    if sample_ids != expected_ids or len(sample_ids) != protocol["locked_count"]:
        raise ValueError("unexpected common test cohort")
    with table.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != len(groups):
        raise ValueError("unexpected main table size")
    for entry in rows:
        codec, method = entry["codec"], entry["method"]
        group = groups.pop((codec, method))
        if set(group) != sample_ids or int(entry["common_valid_n"]) != len(sample_ids):
            raise ValueError("test counts do not match the main table")
        if int(entry["score_window_ms"]) != protocol["score_blocks"] * int(entry["block_ms"]):
            raise ValueError("scoring window mismatch")
        values = {}
        for label, metric in (("stoi", "stoi"), ("pesq_wb", "pesq"), ("dnsmos_ovrl", "dnsmos")):
            if any(r[metric]["status"] != "passed" for r in group.values()):
                raise ValueError("failed metric on a supposedly valid utterance")
            result = [r[metric]["result"] for r in group.values()]
            values[label] = mean(v["OVRL"] for v in result) if metric == "dnsmos" else mean(result)
            if not math.isclose(values[label], float(entry[label]), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"main table mismatch for {codec}/{method}/{label}")
        print(codec, method, len(group), *(f"{v:.6f}" for v in values.values()))
    print(f"Verified {len(rows)} mean rows and {len(rows) * len(sample_ids)} utterance scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("stage4-final"))
    parser.add_argument("--table", type=Path, default=Path("stage5-results/main_results.csv"))
    args = parser.parse_args()
    verify(args.archive, args.table)
