"""Restore public inputs at verified digests. No credentials and no modified upstream files."""

from pathlib import Path
import hashlib
import tarfile
import os
import subprocess
import tempfile
import json
import argparse

DINO = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
FIXTURE = "850d349e5038f291284e7999fcacbedc0922534b"
ADE = "https://huggingface.co/datasets/hf-internal-testing/fixtures_ade20k/resolve/" + FIXTURE + "/"
BASE = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_"
GH = "https://codeload.github.com/"
URLS = {
    "dino.tar.gz": GH + "facebookresearch/dinov2/tar.gz/" + DINO,
    "cv161.tar.gz": GH + "open-mmlab/mmcv/tar.gz/refs/tags/v1.6.1",
    "seg027.tar.gz": GH + "open-mmlab/mmsegmentation/tar.gz/refs/tags/v0.27.0",
    "config.py": BASE + "ade20k_linear_config.py",
    "linear.pth": BASE + "ade20k_linear_head.pth",
    "backbone.pth": BASE + "pretrain.pth",
}
for i in (1, 2):
    for ext in (".jpg", ".png"):
        name = f"ADE_val_{i:08d}" + ext
        URLS[name] = ADE + name

EXPECTED = {
    "dino.tar.gz": "c27dcdaf50e9fb5bbdf2bb529da357716372e19c6afab17d5350f3f0094aed4b",
    "cv161.tar.gz": "784345bd82b6638b9e8a2c684bcddf74e2b9fd44f43ad21b3b573bd6ae5929bb",
    "seg027.tar.gz": "b48482d22b9872b7b0ae56b9ce148aa603d5edaf76aca6a1b239e09de0541fd8",
    "config.py": "f64216ee8481ffb1cc72d22f4b37adfdb26645e53479756e78f9a056005a30d6",
    "linear.pth": "7c3545c3a6f79ccc130d075dfe66e84f8c32d72d2acd31fc218f8a15cd2c7b23",
    "ADE_val_00000001.jpg": "99f7af15a7bd66f3d2ad8b98f1b41941c27407a35d303f9b70724cb231a36098",
    "ADE_val_00000001.png": "7724c8b985ba9978e968fed231d74fb9e72abd4179f3c4b58bb87c525efb9ae7",
    "ADE_val_00000002.jpg": "ce373a18513e5a357d7fd2d2f70e1db2249417635068e108cd85ddca08195f30",
    "ADE_val_00000002.png": "db1497cd6acd98c61178fbff5611da0604877f55cb7b72655d4e4ecac386904f",
    "backbone.pth": "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
}


def hashfile(p):
    with p.open("rb") as buf:
        return hashlib.file_digest(buf, "sha256").hexdigest()


def unpack(file):
    # Extract into a clean directory first. Never replace an unrelated source tree.
    with tempfile.TemporaryDirectory(dir=file.parent) as td:
        with tarfile.open(file, "r:gz") as archive:
            archive.extractall(td, filter="data")
        (root,) = Path(td).iterdir()
        where = file.parent / root.name
        if not where.exists():
            root.rename(where)
        else:
            for src in root.rglob("*"):
                if src.is_file() and src.suffix in (".py", ".ipynb"):
                    if hashfile(src) != hashfile(where / src.relative_to(root)):
                        raise RuntimeError(f"Source differs under {where}, please use a clean P3_CACHE")


def main(cache, manifest=None):
    cache.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, url in URLS.items():
        dst = cache / name
        if not dst.exists():
            tmp = cache / (name + ".part")
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--retry",
                    "4",
                    "--continue-at",
                    "-",
                    "--output",
                    str(tmp),
                    url,
                ],
                check=True,
            )
            if hashfile(tmp) != EXPECTED[name]:
                raise RuntimeError(f"Bad download {tmp}, check the source or remove the partial file")
            tmp.rename(dst)
        if hashfile(dst) != EXPECTED[name]:
            raise RuntimeError(f"Unexpected contents of {dst}")
        if name.endswith(".tar.gz"):
            unpack(dst)
        records[name] = dict(url=url, sha256=EXPECTED[name], bytes=dst.stat().st_size)
        print("verified", name, flush=True)
    if manifest:
        manifest.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path)
    args = ap.parse_args()
    main(Path(os.environ.get("P3_CACHE", Path.home() / ".cache/gradient-agent/p3")), args.manifest)
