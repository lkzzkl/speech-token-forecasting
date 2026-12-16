"""Report project dependencies and verify CUDA with a real tensor calculation."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Path to extracted WSJCAM0")
    args = parser.parse_args()

    dependencies = {}
    for name in ("torch", "torchaudio", "encodec", "torchmetrics",
                 "soundfile", "pesq", "pystoi", "onnxruntime"):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = None

    result = {
        "python": sys.version,
        "executable": sys.executable,
        "free_disk_bytes": shutil.disk_usage(Path(__file__).parent).free,
        "dependencies": dependencies,
        "cuda": {"status": "pending"},
        "torchaudio_import": "pending",
        "data": {"status": "pending", "path": None},
    }
    if args.data is not None:
        result["data"]["path"] = str(args.data.resolve())
        result["data"]["status"] = (
            "directory_found" if args.data.is_dir() else "directory_missing"
        )

    try:
        import torch

        result["cuda"]["build"] = torch.version.cuda
        result["cuda"]["status"] = "unavailable"
        if torch.cuda.is_available():
            checksum = torch.arange(4, device="cuda").square().sum().item()
            if checksum != 14:
                raise RuntimeError(f"unexpected CUDA checksum: {checksum}")
            result["cuda"].update(
                status="passed", device=torch.cuda.get_device_name(0), checksum=checksum
            )
    except (ImportError, OSError, RuntimeError) as error:
        result["cuda"].update(status="failed", error=str(error))

    try:
        import torchaudio

        result["torchaudio_import"] = torchaudio.__version__
    except (ImportError, OSError, RuntimeError) as error:
        result["torchaudio_import"] = str(error)

    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
