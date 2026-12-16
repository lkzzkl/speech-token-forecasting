"""Run codec and metric checks against actual validation utterances."""

import argparse
import json
from pathlib import Path
import warnings

import numpy as np

from stage2_data import read_pcm


def load_audio(data, row):
    pcm, rate, channels, width, _, _ = read_pcm(data / row["path"])
    if (channels, width) != (1, 2):
        raise ValueError("expected mono PCM16")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768, rate


def codec_checks(name, samples, weights, amphion, reconstructions):
    import torch
    from torchaudio.functional import resample
    from stage2_codecs import EnCodec, FACodec, encode_prefix

    torch.set_num_threads(2)
    codec = EnCodec(weights) if name == "encodec" else FACodec(weights, source=amphion)
    observations = []
    for row, audio, rate in samples:
        waveform = torch.from_numpy(audio)
        packet = codec.encode(waveform, rate)
        reconstructed = resample(codec.decode(packet), codec.sample_rate, rate).cpu().numpy()
        length = min(len(audio), len(reconstructed))
        if abs(len(audio) - len(reconstructed)) > 1:
            raise ValueError("unexpected length after resampling")
        reference, prediction = audio[:length], reconstructed[:length]
        if reconstructions is not None:
            reconstructions.mkdir(parents=True, exist_ok=True)
            np.save(reconstructions / f"{row['utterance_id']}.npy", prediction)
        fft_size = 1 << (2 * length - 1).bit_length()
        cross = np.fft.irfft(np.fft.rfft(prediction, fft_size) *
                             np.fft.rfft(reference, fft_size).conj())
        lags = np.arange(-320, 321)
        lag = int(lags[np.argmax(cross[lags % fft_size])])
        changed = waveform.clone()
        changed[rate:] *= -1
        if torch.equal(waveform[rate:], changed[rate:]):
            raise ValueError("prefix check needs an actually different suffix")
        first = encode_prefix(codec, waveform, rate, rate)
        second = encode_prefix(codec, changed, rate, rate)
        tokens_equal = torch.equal(first.tokens, second.tokens)
        condition_equal = (second.condition is None if first.condition is None
                           else torch.equal(first.condition, second.condition))
        if not (tokens_equal and condition_equal and torch.equal(codec.decode(first), codec.decode(second))):
            raise AssertionError("unobserved suffix changed encoded prefix or its reconstruction")
        observations.append({
            "id": row["utterance_id"], "token_shape": list(packet.tokens.shape),
            "min_by_codebook": packet.tokens.min(dim=1).values.tolist(),
            "max_by_codebook": packet.tokens.max(dim=1).values.tolist(),
            "codec_sample_rate": codec.sample_rate, "hop_samples": codec.hop_samples,
            "codec_samples": packet.sample_count, "reference_samples": len(audio),
            "reconstructed_samples": len(reconstructed), "xcorr_peak_lag_at_16khz": lag,
            "prefix_tokens_equal": tokens_equal, "prefix_condition_equal": condition_equal,
            "prefix_condition_shape": list(first.condition.shape) if first.condition is not None else None,
            "prefix_reconstructions_equal": True,
        })
    return observations


class DNSMOS:
    """Non-personalized DNSMOS P.835, using Microsoft's regular ONNX model."""

    length = 144160
    hop = 16000

    def __init__(self, path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options,
                                            providers=["CPUExecutionProvider"])

    def __call__(self, audio):
        if not len(audio):
            raise ValueError("DNSMOS needs nonempty audio")
        repeated = np.tile(audio, max(1, int(np.ceil(self.length / len(audio)))))
        scores = []
        for start in range(0, len(repeated) - self.length + 1, self.hop):
            segment = repeated[start:start + self.length][None].astype(np.float32)
            sig, bak, ovr = self.session.run(None, {self.session.get_inputs()[0].name: segment})[0][0]
            scores.append([
                np.polyval([-0.08397278, 1.22083953, 0.0052439], sig),
                np.polyval([-0.13166888, 1.60915514, -0.39604546], bak),
                np.polyval([-0.06766283, 1.11546468, 0.04602535], ovr),
            ])
        return dict(zip(("SIG", "BAK", "OVRL"), np.mean(scores, axis=0).tolist()))


def metric(name, prediction, target, rate, dns):
    if rate != 16000:
        raise ValueError("expected 16 kHz evaluation audio")
    if name == "stoi":
        from pystoi import stoi
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always", RuntimeWarning)
            score = float(stoi(target, prediction, rate, extended=False))
        if messages:
            raise ValueError(str(messages[0].message))
        return score
    if name == "pesq":
        from pesq import pesq
        return float(pesq(rate, target, prediction, "wb"))
    if isinstance(dns, Exception):
        raise dns
    return dns(prediction)


def attempt(callback):
    try:
        return {"status": "passed", "result": callback()}
    except (ImportError, OSError, ValueError, RuntimeError, AssertionError) as exc:
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def metric_checks(samples, weights, reconstructions):
    import importlib.metadata

    try:
        dns = DNSMOS(weights / "sig_bak_ovr.onnx")
    except Exception as exc:
        dns = RuntimeError(f"{type(exc).__name__}: {exc}")
    version = {}
    for package in ("pystoi", "pesq", "onnxruntime"):
        try:
            version[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version[package] = None
    rows = []
    for row, audio, rate in samples:
        durations = (200, 400, 1000, 2000) if reconstructions is None else (2000,)
        for milliseconds in durations:
            target = audio[rate:rate + milliseconds * rate // 1000]
            if reconstructions is None:
                noise = np.random.default_rng(2026).normal(0, .01, len(target)).astype(np.float32)
                prediction = target + noise
            else:
                waveform = np.load(reconstructions / f"{row['utterance_id']}.npy", allow_pickle=False)
                prediction = waveform[rate:rate + len(target)]
                if prediction.shape != target.shape:
                    raise ValueError("reconstruction does not contain the metric interval")
            rows.append(dict(id=row["utterance_id"], samples=len(target), milliseconds=milliseconds,
                             **{name: attempt(lambda: metric(name, prediction, target, rate, dns))
                                for name in ("stoi", "pesq", "dnsmos")}))
    audio_source = ("validation speech plus seeded noise" if reconstructions is None
                    else str(reconstructions))
    return dict(versions=version, audio=audio_source, sample_rate=16000,
                pesq_mode="wb", stoi_extended=False, dns_window_samples=144160,
                dns_output=("SIG", "BAK", "OVRL"), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/wsj0"))
    parser.add_argument("--manifest", type=Path, default=Path("manifests/validation.jsonl"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--amphion", type=Path, default=Path("Amphion"))
    parser.add_argument("--reconstructions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", choices=("encodec", "facodec", "metrics"), required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()]
    samples = [(row, *load_audio(args.data, row)) for row in [r for r in rows if r["seconds"] >= 3][:2]]
    if len(samples) != 2:
        raise ValueError("expected two validation utterances at least three seconds long")
    report = (metric_checks(samples, args.weights, args.reconstructions) if args.only == "metrics" else
              attempt(lambda: codec_checks(args.only, samples, args.weights, args.amphion, args.reconstructions)))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
