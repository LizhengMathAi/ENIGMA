"""Pin the complete official Python source tree, licensed model file and public input fixture."""

from pathlib import Path
import argparse
import os
import hashlib
import tarfile
import tempfile
import subprocess
import fixture

ROOT = Path(os.environ["SAM3_CACHE"])
REV = "86ed77094094e5cabb16b0414ec60c5ba9ce0a0f"
TREE = "26537b9dca4e632a80e70525e273bfe97bdff717ad202bec6bdeaeca330294c5"
WEIGHTS = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
MODEL_REV = "3c879f39826c281e95690f02c7821c4de09afae7"


def verify(src):
    h = hashlib.sha256()
    for x in sorted((src / "sam3").rglob("*")):
        if x.is_file() and x.suffix != ".pyc":
            h.update(str(x.relative_to(src)).encode() + b"\0" + hashlib.sha256(x.read_bytes()).digest())
    if h.hexdigest() != TREE:
        raise ValueError(f"Mismatched official SAM3 source tree {src}")


def restore():
    ROOT.mkdir(parents=True, exist_ok=True)
    src = ROOT / ("sam3-" + REV)
    if not src.exists():
        with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
            data = Path(scratch) / "official.tar.gz"
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "https://codeload.github.com/facebookresearch/sam3/tar.gz/" + REV,
                    "-o",
                    str(data),
                ],
                check=True,
            )
            with tarfile.open(data) as tf:
                members = [
                    v
                    for v in tf
                    if v.name.startswith(src.name + "/sam3/")
                    or v.name
                    in {src.name + "/" + k for k in ["README_TRAIN.md", "pyproject.toml", "LICENSE"]}
                ]
                tf.extractall(scratch, members=members, filter="data")
            verify(Path(scratch) / src.name)
            (Path(scratch) / src.name).rename(src)
    verify(src)
    print("verified source", REV, TREE)
    fixture.main()


def check_weight(weight):
    with weight.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS:
            raise ValueError("Unexpected sam3.pt checksum")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", action="store_true")
    a = p.parse_args()
    restore()
    if a.weights:
        path = Path(os.environ.get("SAM3_PT", ROOT / "sam3.pt"))
        if not path.exists():
            if "SAM3_PT" in os.environ:
                raise FileNotFoundError(path)
            from huggingface_hub import hf_hub_download

            hf_hub_download("facebook/sam3", "sam3.pt", revision=MODEL_REV, local_dir=ROOT)
        check_weight(path)
        print("verified official checkpoint", WEIGHTS)
