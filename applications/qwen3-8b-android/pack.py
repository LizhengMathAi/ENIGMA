"""Create the offline Pixel input files from five original Qwen shards."""

import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "data" / "manifest.json").read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(4 << 20):
            h.update(block)
    return h.hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Check the file or Git LFS download.")


def init(path):
    import numpy as np

    # Reproduce the CPU RNG draw order, including the discarded linear initializers.
    gen = np.random.RandomState(42)
    with path.open("wb") as f:
        for i in range(36 * 7):
            d = [4096] * 6 + [12288]
            k = [4096, 1024, 1024, 4096, 12288, 12288, 4096]
            nin, nout = d[i % 7], k[i % 7]
            gen.randint(0, 2**32, (nin + nout) * 8, dtype="u4")
            raw = gen.randint(0, 2**32, nin * 8, dtype="u4")
            sig = (raw & 0xFFFFFF).astype("f") * np.float32(2**-24)
            bits = ((sig * 2 - 1) * np.float32(nin**-0.5)).astype("<f4").view("<u4")
            rounded = (bits + 32767 + ((bits >> 16) & 1)) & 0xFFFF0000
            f.write(rounded.astype("<u4").tobytes())
            f.write(bytes(nout * 8 * 4))
        f.write(struct.pack("<64I", *SPEC["rotary_u32"]))


def lexicon(src, out, encode, buf):
    V, D, key = 151936, 4096, "lm_head.weight"
    classes = {}
    info = []
    duplicates = []
    modules = []
    # Dictionary metadata and lengths occupy fixed pages in the measured file.
    header_size = 1 << 20
    temp = out / "lex.bin"
    with src.open("rb") as f, temp.open("wb") as y, src.open("rb") as reference:
        size = struct.unpack("<Q", f.read(8))[0]
        desc = json.loads(f.read(size))[key]
        assert desc["shape"] == [V, D] and desc["dtype"] == "BF16"
        start = 8 + size + desc["data_offsets"][0]
        f.seek(start)
        y.seek(header_size)
        slots = {}
        for origin in range(0, V, 2048):
            actual = min(V - origin, 2048)
            new = []
            indices = []
            for pos in range(origin, origin + actual):
                row = f.read(2 * D)
                assert len(row) == 2 * D
                code = hashlib.sha256(row).digest()
                at = classes.setdefault(code, pos)
                if at != pos:
                    reference.seek(start + at * 2 * D)
                    # Hashing only identifies candidates; exact bytes authorize each tie.
                    assert reference.read(2 * D) == row
                    duplicates.append((pos, at))
                    slots.setdefault(at, len(slots))
                    indices.append(-at - 1)
                else:
                    indices.append(len(new))
                    new.append(row)
            n = len(new)
            width = (n + 31) // 32 * 32
            block = b"".join(new) + bytes((width - n) * D * 2)
            if n:
                used = encode(block, buf, width * D)
                assert 0 < used <= 2**24
                payload = c.string_at(buf, used) + bytes(-used % 4096)
            else:
                payload = b""
            info.append([actual, n, width, len(payload)])
            modules.extend(indices)
            y.write(payload)
        assert len(modules) == V
        assert len(slots) < 2048
        # The first occurrence in each class fills a small persistent buffer in reverse.
        slot = [-1] * V
        for i in slots:
            slot[i] = slots[i]
        for i, a in duplicates:
            modules[i] = -1 - slots[a]
        y.seek(0)
        y.write(struct.pack("<4i", 0x51AB, V, len(info), len(slots)))
        for block in info:
            y.write(struct.pack("<4i", *block))
        y.write(struct.pack("<%dh" % V, *modules))
        y.write(struct.pack("<%dh" % V, *slot))
        assert y.tell() <= header_size


def weights(paths, out, encode):
    buf = c.create_string_buffer(3 << 23)
    with (out / "weights.bin").open("wb") as target:
        for path in paths:
            print("Packing", path.name, flush=True)
            with path.open("rb") as src:
                size = struct.unpack("<Q", src.read(8))[0]
                for key, tensor in json.loads(src.read(size)).items():
                    if key == "__metadata__":
                        continue
                    if tensor["dtype"] != "BF16":
                        raise ValueError(key)
                    lo, hi = tensor["data_offsets"]
                    src.seek(8 + size + lo)
                    if key == "model.embed_tokens.weight":
                        pad = src.tell() % 4096
                        with (out / "embed.bin").open("wb") as emb:
                            emb.write(bytes(pad))
                            for start in range(lo, hi, 1 << 22):
                                emb.write(src.read(min(1 << 22, hi - start)))
                            emb.write(bytes(4096 - pad))
                        continue
                    if key == "lm_head.weight":
                        lexicon(path, out, encode, buf)
                    for start in range(lo, hi, 1 << 24):
                        n = min(1 << 24, hi - start)
                        raw = src.read(n)
                        if len(raw) != n:
                            raise EOFError(key)
                        if len(tensor["shape"]) > 1:
                            used = encode(raw, buf, n // 2)
                            if not 0 < used < n:
                                raise ValueError(key)
                            raw = c.string_at(buf, used)
                        target.write(raw)
                        target.write(bytes(-len(raw) % 4096))


def prepare(dest, model):
    if os.name != "posix" or sys.byteorder != "little":
        raise ValueError("Use Linux or WSL for preparation. The resulting folder is portable.")
    dest.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest).free < (13 << 30):
        raise ValueError("Free 13 GiB for the payload in addition to the model cache.")
    import numpy  # noqa: F401

    if not model:
        from huggingface_hub import snapshot_download

        model = Path(
            snapshot_download(
                SPEC["repo"],
                revision=SPEC["revision"],
                allow_patterns=list(SPEC["shards"]),
                max_workers=2,
            )
        )
    paths = []
    for name, checksum in sorted(SPEC["shards"].items()):
        print("Checking", name, flush=True)
        verify(model / name, checksum)
        paths.append(model / name)
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        out = Path(temp)
        init(out / "init.bin")
        verify(out / "init.bin", SPEC["files"]["init.bin"]["sha256"])
        shutil.copyfile(ROOT / "data" / "plan.bin", out / "plan.bin")
        so = out / "encode.so"
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-fopenmp",
                "-shared",
                "-fPIC",
                "-o",
                str(so),
                str(ROOT / "native" / "entropy.c"),
                "-lm",
            ],
            check=True,
        )
        encode = c.CDLL(str(so)).encode
        encode.argtypes = [c.c_void_p, c.c_void_p, c.c_int]
        weights(paths, out, encode)
        for name, spec in SPEC["files"].items():
            verify(out / name, spec["sha256"])
        for name in SPEC["files"]:
            (out / name).replace(dest / name)
    print("Verified all five offline files in", dest)
