"""Build corpus manifests and check duplicate audio across paper splits."""

import argparse
import array
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import wave

SPLITS = {"train": "si_tr_s", "validation": "si_dt_05", "test": "si_et_05"}


def read_pcm(path):
    with path.open("rb") as file:
        if file.read(8) == b"NIST_1A\n":
            header_size = int(file.readline())
            file.seek(0)
            header = file.read(header_size).decode("ascii").split("end_head", 1)[0]
            fields = dict((key, value) for key, _, value in
                          (line.split(maxsplit=2) for line in header.splitlines()[2:] if line.strip()))
            if fields["sample_coding"] != "pcm":
                raise ValueError(f"unsupported SPHERE encoding: {path}")
            rate, channels, width, frames = (
                int(fields[name]) for name in
                ("sample_rate", "channel_count", "sample_n_bytes", "sample_count")
            )
            pcm = file.read()
            if fields["sample_byte_format"] == "10" and width == 2:
                samples = array.array("h", pcm)
                samples.byteswap()
                pcm = samples.tobytes()
            elif fields["sample_byte_format"] != "01":
                raise ValueError(f"unsupported SPHERE byte format: {path}")
            container = "SPHERE"
        else:
            file.seek(0)
            with wave.open(file) as audio:
                rate = audio.getframerate()
                channels = audio.getnchannels()
                width = audio.getsampwidth()
                frames = audio.getnframes()
                pcm = audio.readframes(frames)
            container = "WAV"
    if len(pcm) != channels * width * frames:
        raise ValueError(f"truncated PCM: {path}")
    return pcm, rate, channels, width, frames, container


def build(root, output):
    output.mkdir(parents=True, exist_ok=True)
    by_id = defaultdict(list)
    by_pcm = defaultdict(list)
    summary = {}
    for split, subdir in SPLITS.items():
        files = sorted((root / subdir).rglob("*.wav"))
        if not files:
            raise ValueError(f"empty corpus split: {root / subdir}")
        rows = []
        for path in files:
            pcm, rate, channels, width, frames, container = read_pcm(path)
            digest = hashlib.sha256(f"{rate}:{channels}:{width}:".encode() + pcm).hexdigest()
            relative = path.relative_to(root).as_posix()
            by_id[path.stem.lower()].append(relative)
            by_pcm[digest].append(relative)
            rows.append(dict(path=relative, utterance_id=path.stem, speaker=path.parent.name,
                             rate=rate, channels=channels, sample_width=width, frames=frames,
                             seconds=frames / rate, container=container, pcm_sha256=digest))
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row) + "\n")
        summary[split] = dict(count=len(rows), hours=sum(r["seconds"] for r in rows) / 3600,
                              sample_rates=Counter(r["rate"] for r in rows),
                              channels=Counter(r["channels"] for r in rows),
                              sample_widths=Counter(r["sample_width"] for r in rows),
                              containers=Counter(r["container"] for r in rows))
    for key, index in (("duplicate_ids", by_id), ("duplicate_pcm", by_pcm)):
        summary[key] = [
            {"paths": paths, "cross_split": len({p.split("/")[0] for p in paths}) > 1}
            for paths in index.values() if len(paths) > 1
        ]
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/wsj0"))
    parser.add_argument("--output", type=Path, default=Path("manifests"))
    args = parser.parse_args()
    build(args.data, args.output)
