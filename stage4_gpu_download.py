"""Fetch official Windows CUDA 12.4 wheels with resumable verified ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from html.parser import HTMLParser
from pathlib import Path
import shutil
import time
from urllib.parse import unquote, urldefrag, urljoin, urlsplit
from urllib.request import Request, urlopen

INDEX = "https://download.pytorch.org/whl/cu124/"
CHUNK = 32 * 1024 ** 2


class IndexLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a" and "href" in dict(attrs):
            self.links.append(dict(attrs)["href"])


def official_wheel(package):
    index = urljoin(INDEX, package + "/")
    name = f"{package}-2.6.0+cu124-cp312-cp312-win_amd64.whl"
    links = IndexLinks()
    with urlopen(index, timeout=20) as response:
        links.feed(response.read().decode())
    url, fragment = next(
        urldefrag(urljoin(index, link)) for link in links.links
        if unquote(urlsplit(link).path).endswith("/" + name)
    )
    if not fragment.startswith("sha256="):
        raise ValueError(f"official checksum unavailable: {name}")
    return name, url, fragment.split("=", 1)[1]


def fingerprint(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def range_request(url, start, end):
    request = Request(url, headers={"Range": f"bytes={start}-{end}"})
    response = urlopen(request, timeout=25)
    content_range = response.headers.get("Content-Range", "")
    if response.status != 206 or not content_range.startswith(f"bytes {start}-{end}/"):
        response.close()
        raise OSError(f"unexpected range response: {response.status} {content_range}")
    return response


def valid_seed(path, url, total):
    if path is None or not path.is_file():
        return 0
    size = path.stat().st_size
    if not 65536 <= size <= total:
        return 0
    with path.open("rb") as local:
        for start in (0, size - 65536):
            local.seek(start)
            with range_request(url, start, start + 65535) as response:
                if local.read(65536) != response.read():
                    return 0
    return size


def download(package, directory, seed=None):
    name, url, expected = official_wheel(package)
    target = directory / name
    if target.exists():
        if fingerprint(target) != expected:
            raise ValueError(f"existing wheel checksum mismatch: {target}")
        return target
    with range_request(url, 0, 0) as response:
        total = int(response.headers["Content-Range"].rsplit("/", 1)[-1])
    reused = valid_seed(seed, url, total)
    print(name, "expected bytes", total, "reused bytes", reused, flush=True)

    def fetch(start):
        end = min(start + CHUNK, total) - 1
        length = end - start + 1
        path = directory / f"{package}-{start:012d}.range"
        if path.is_file() and path.stat().st_size == length:
            return path
        for attempt in range(5):
            try:
                with range_request(url, start, end) as response, path.open("wb") as file:
                    shutil.copyfileobj(response, file, length=1024 ** 2)
                if path.stat().st_size != length:
                    raise OSError(f"short download for range {start}–{end}")
                print(package, "downloaded", start, end, flush=True)
                return path
            except (OSError, TimeoutError) as exc:
                if attempt == 4:
                    raise
                print(package, "retry", start, str(exc), flush=True)
                time.sleep(attempt + 1)

    with ThreadPoolExecutor(max_workers=10) as pool:
        parts = list(pool.map(fetch, range(reused, total, CHUNK)))
    temporary = target.with_suffix(".assembling")
    with temporary.open("wb") as output:
        if reused:
            with seed.open("rb") as source:
                shutil.copyfileobj(source, output, length=4 * 1024 ** 2)
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, output, length=4 * 1024 ** 2)
    if temporary.stat().st_size != total or fingerprint(temporary) != expected:
        raise ValueError(f"assembled wheel checksum mismatch for {name}")
    temporary.replace(target)
    for part in parts:
        part.unlink()
    print("verified official SHA-256", expected, target, flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--torch-seed", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for package in ("torch", "torchaudio"):
        download(package, args.directory, args.torch_seed if package == "torch" else None)
