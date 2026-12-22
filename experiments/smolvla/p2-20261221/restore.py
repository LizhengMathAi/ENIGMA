"""Rebuild the local, immutable P2 inputs. Requires Python >=3.12 and curl."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CACHE = Path(os.environ.get("P2_CACHE", "~/.cache/gradient-agent/smolvla")).expanduser()
DEFAULT = Path(__file__).with_name("upstream.json")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, path, digest, size=None):
    if path.exists():
        if sha(path) != digest:
            raise ValueError(f"Unexpected local contents: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    curl = [
        "curl",
        "-fsSL",
        "--connect-timeout",
        "20",
        "--max-time",
        "1500",
        "--retry",
        "6",
        "--retry-all-errors",
        "--retry-delay",
        "3",
    ]
    if size and size > 32 << 20:
        parts = CACHE / digest
        parts.mkdir(exist_ok=True)
        block = 8 << 20

        def get(start):
            end = min(start + block, size) - 1
            part = parts / str(start)
            if part.is_file() and part.stat().st_size == end - start + 1:
                return part
            headers = part.with_suffix(".headers")
            staging = part.with_suffix(".tmp")
            try:
                subprocess.run(
                    curl
                    + [
                        "-r",
                        f"{start}-{end}",
                        "-D",
                        str(headers),
                        "-o",
                        str(staging),
                        url + f"?download=true&part={start}",
                    ],
                    check=True,
                )
                if (
                    f"content-range: bytes {start}-{end}/{size}" not in headers.read_text().lower()
                    or staging.stat().st_size != end - start + 1
                ):
                    raise ValueError(f"Incorrect range {start}")
                staging.replace(part)
                print(f"received {start}-{end}", flush=True)
            finally:
                headers.unlink(missing_ok=True)
            return part

        with ThreadPoolExecutor(4) as pool, tmp.open("wb") as f:
            for part in pool.map(get, range(0, size, block)):
                with part.open("rb") as p:
                    shutil.copyfileobj(p, f, length=1 << 20)
    else:
        subprocess.run(curl + ["-o", str(tmp), url], check=True)
    if sha(tmp) != digest:
        raise ValueError(f"SHA256 mismatch: {tmp}")
    tmp.replace(path)
    print("verified", path.name, digest, flush=True)


def restore(manifest, small_only=False):
    spec = json.loads(manifest.read_text())
    rev = spec["lerobot"]["revision"]
    archive = CACHE / "upstream.tar.gz"
    fetch(
        f"https://codeload.github.com/huggingface/lerobot/tar.gz/{rev}",
        archive,
        spec["lerobot"]["sha256"],
    )
    prefix = f"lerobot-{rev}/"
    with tarfile.open(archive) as tar:
        for item in tar:
            if item.isfile() and item.name.startswith(
                tuple(prefix + s for s in ("src/", "LICENSE", "pyproject.toml"))
            ):
                path = CACHE / item.name
                if path.exists():
                    if path.read_bytes() != tar.extractfile(item).read():
                        raise ValueError(f"Modified upstream source: {path}")
                else:
                    tar.extract(item, path=CACHE, filter="data")
    for k in ("vlm", "smol"):
        rec = spec[k]
        for name, meta in sorted(rec["files"].items(), key=lambda kv: kv[1]["size"]):
            if small_only and name == "model.safetensors":
                continue
            url = f"https://huggingface.co/{rec['id']}/resolve/{rec['revision']}/{name}"
            fetch(url, CACHE / k / name, meta["sha256"], meta["size"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--manifest", type=Path, default=DEFAULT)
    cli.add_argument("--small-only", action="store_true")
    args = cli.parse_args()
    restore(args.manifest, args.small_only)
