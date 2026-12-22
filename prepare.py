"""Restore the inputs for one case. Intended for use before offline timed runs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil

from cli import CACHE, LIB, ROOT

HUB = "UniversalAlgorithmic/ENIGMA"
FOLDERS = {
    "qwen3": "qwen3-8b/p1-20261221",
    "sam3": "sam3/p4-20261222",
    "dinov2": "dinov2/p3-20261221",
    "smolvla": "smolvla/p2-20261221",
    "wan": "wan/full-p0-20261221",
}
XL = {
    256: (2700611775, "8647b85c7eb095cf35c6974f32048fb2-322"),
    512: (2704152777, "abdbfb24ac184f6ee30fff6d85cb6283-323"),
}


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def fixture(name, where=None):
    dst = where or ROOT / name
    expected = json.loads((ROOT / "fixtures.json").read_text())[name]
    if dst.exists():
        if sha(dst) != expected:
            raise ValueError(f"Changed file {dst}. Move it aside to restore the original.")
        return
    src = ROOT / name
    if not src.is_file():
        from huggingface_hub import hf_hub_download

        src = Path(hf_hub_download(repo_id=HUB, filename=name))
    if sha(src) != expected:
        raise ValueError(f"Unexpected fixture digest for {name}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("xb") as f, src.open("rb") as reader:
        shutil.copyfileobj(reader, f)


def dit_checkpoint(side, cache):
    filename = f"DiT-XL-2-{side}x{side}.pt"
    dst = cache / filename
    size, etag = XL[side]
    tmp = dst.with_suffix(".pt.partial")
    path = dst if dst.exists() else tmp
    if not dst.exists():
        subprocess.run(
            [
                "curl",
                "-fL",
                "--retry",
                "4",
                "-C",
                "-",
                "-o",
                str(tmp),
                "https://dl.fbaipublicfiles.com/DiT/models/" + filename,
            ],
            check=True,
        )
    # Upstream's multipart S3 ETag, followed by a local SHA-256 receipt.
    parts = []
    with path.open("rb") as f:
        while block := f.read(8388608):
            parts.append(hashlib.md5(block, usedforsecurity=False).digest())
    digest = hashlib.md5(b"".join(parts), usedforsecurity=False).hexdigest() + "-" + str(len(parts))
    if path.stat().st_size != size or digest != etag:
        raise ValueError(f"Unexpected upstream size or multipart ETag for {filename}")
    if path == tmp:
        tmp.rename(dst)
    print(filename, sha(dst))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("--init", choices=["random", "official", "checkpoint"])
    p.add_argument(
        "--fixtures-only",
        action="store_true",
        help="Stage embedded inputs only, skip upstream downloads",
    )
    a = p.parse_args()
    if a.case not in {x.name for x in (ROOT / "cases").iterdir() if x.is_dir()}:
        p.error("Choose a case from matrix.csv")
    family = a.case.split("-")[0]
    init = a.init or ("random" if family == "dit" else "official")
    if family == "dit":
        side = int(a.case.split("-")[3])
        cache = Path(os.environ.get("DIT_CACHE", CACHE))
        name = f"xl{side}-latents.pt"
        fixture("fixtures/" + name, cache / name)
        if init == "official" and not a.fixtures_only:
            if not a.case.startswith("dit-XL-"):
                print(
                    "Upstream provides XL/2 weights only. This case will use seeded random initialization."
                )
                return
            dit_checkpoint(side, cache)
        return
    if init == "checkpoint":
        p.error("Custom state_dict loading is for DiT")
    directory = LIB / FOLDERS[family]
    if family == "wan":
        prefix = "experiments/" + FOLDERS[family] + "/inputs/"
        for name in json.loads((ROOT / "fixtures.json").read_text()):
            if name.startswith(prefix):
                fixture(name, directory / "inputs" / Path(name).name)
    if a.fixtures_only:
        return
    args = []
    if family == "sam3":
        os.environ.setdefault("SAM3_CACHE", str(CACHE / "sam3"))
        if init == "official":
            args = ["--weights"]
    if family == "smolvla" and init == "random":
        args = ["--small-only"]
    if family == "qwen3" and init == "random":
        from huggingface_hub import snapshot_download

        snapshot_download(
            "Qwen/Qwen3-8B",
            revision="b968826d9c46dd6066d109eabc6255188de91218",
            local_dir=Path(os.environ.get("QWEN8_CACHE", CACHE / "qwen3-8b")) / "model",
            allow_patterns=["*.json", "*.txt"],
        )
        return
    if family == "wan" and init == "random":
        sys.path.insert(0, str(directory))
        import restore
        from huggingface_hub import hf_hub_download

        restore.sources()
        repo, rev = restore.REPOS["model"]
        rel = "transformer/config.json"
        path = Path(hf_hub_download(repo, rel, revision=rev, local_dir=restore.CACHE / "model"))
        row = next(
            r
            for r in json.loads((restore.PREV / "download-checks.json").read_text())
            if r["kind"] == "model" and r["file"] == rel
        )
        if sha(path) != row["sha256"]:
            raise ValueError("Wan configuration mismatch")
        return
    subprocess.run([sys.executable, "-B", str(directory / "restore.py"), *args], check=True)


if __name__ == "__main__":
    main()
