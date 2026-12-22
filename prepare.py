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


def tensor_inputs(family):
    if family == "dit":
        folder = "experiments/dit/inputs"
        manifest = ROOT / folder / "SHA256SUMS"
    else:
        folder = "experiments/" + FOLDERS[family]
        manifest = LIB / FOLDERS[family] / "SHA256SUMS"
    data = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name.endswith(".pt"):
            data[folder + "/" + name] = digest
    return data


def fixture(name, dst, expected):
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


def sam3_libraries():
    """Compile the CUDA entry points once per architecture, compiler and source revision."""
    import tempfile
    import torch

    root = Path(os.environ.get("SAM3_CACHE", CACHE / "sam3"))
    src = LIB / FOLDERS["sam3"]
    compiler = os.environ.get("CUDACXX") or shutil.which("nvcc")
    if not compiler:
        raise RuntimeError("SAM 3 needs nvcc on PATH or CUDACXX=/path/to/nvcc")
    major, minor = torch.cuda.get_device_capability()
    flags = ["-O3", "-shared", "-Xcompiler", "-fPIC", f"-arch=sm_{major}{minor}"]
    units = {"writeback": "writeback", "inverse": "transpose", "residual": "residual"}
    key = hashlib.sha256(subprocess.check_output([compiler, "--version"]))
    key.update(repr(flags).encode())
    for name in units:
        key.update((src / (name + ".cu")).read_bytes())
    target = root / "enigma-cuda" / key.hexdigest()
    target.mkdir(parents=True, exist_ok=True)
    for name, output in units.items():
        so = target / (output + ".so")
        if so.is_file():
            continue
        with tempfile.TemporaryDirectory(dir=target) as scratch:
            temp = Path(scratch) / so.name
            subprocess.run([compiler, *flags, src / (name + ".cu"), "-o", temp], check=True)
            temp.replace(so)
    return target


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
        if init == "official" and not a.case.startswith("dit-XL-"):
            p.error(
                "Official DiT weights require XL/2. Choose --init random or provide a checkpoint."
            )
        rel = "experiments/dit/inputs/" + name
        fixture(rel, cache / name, tensor_inputs(family)[rel])
        if init == "official" and not a.fixtures_only:
            dit_checkpoint(side, cache)
        return
    if init == "checkpoint":
        p.error("Custom state_dict loading is for DiT")
    directory = LIB / FOLDERS[family]
    if family == "wan":
        for name, digest in tensor_inputs(family).items():
            fixture(name, directory / "inputs" / Path(name).name, digest)
    if a.fixtures_only:
        return
    args = []
    if family == "sam3":
        os.environ.setdefault("SAM3_CACHE", str(CACHE / "sam3"))
        sam3_libraries()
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
