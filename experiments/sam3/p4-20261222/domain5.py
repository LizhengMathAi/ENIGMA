"""Paired evaluation on the last twelve DAVIS dogs-jump frames. No samples enter training."""

import io
import zlib
import struct
import zipfile
from PIL import Image
import numpy as np
from fixture import fetch

RANGES = {
    "jpg": (287614117, 288878226, "2738e74868996adf6aa9899f67f9f42132f03dc79dc14665e115e9f21f276ea4"),
    "png": (6650179, 6684227, "16d117529d0602fbe76af35eaa5dba3e15ad867444572cd6567970cb3f4c2938"),
}


def images():
    start = 831365714
    index = fetch(
        "davis-index",
        start,
        start + 1401050,
        "index=1",
        "c7594a5eba0ccbd2e0ebb47feb85fc6cd6b3d79508e84c8d12b49f55e29b2eeb",
    )
    result = {}
    with zipfile.ZipFile(index) as z:
        for ext, (low, high, sha) in RANGES.items():
            key = "dogs-late-" + ext
            raw = fetch(key, low, high, key, sha).read_bytes()
            for i in range(54, 66):
                folder = "Annotations" if ext == "png" else "JPEGImages"
                name = f"DAVIS/{folder}/480p/dogs-jump/{i:05d}.{ext}"
                info = z.getinfo(name)
                j = info.header_offset + start - low
                assert j >= 0 and raw[j : j + 4] == b"PK\x03\x04"
                n, e = struct.unpack_from("<HH", raw, j + 26)
                assert raw[j + 30 : j + 30 + n].decode() == name
                j += 30 + n + e
                data = raw[j : j + info.compress_size]
                assert info.compress_type in (0, 8)
                if info.compress_type == 8:
                    data = zlib.decompress(data, -15)
                assert zlib.crc32(data) == info.CRC
                result[i, ext] = data
    return result


if __name__ == "__main__":
    src = images()
    for i in range(54, 66):
        y = np.asarray(Image.open(io.BytesIO(src[i, "png"])))
        print(i, np.unique(y, return_counts=True))


def evaluate(tr):
    from unittest.mock import patch
    import holdout

    data = images()
    prompts = {f"{i}-{label}": label for i in range(54, 66) for label in ("dog", "person")}

    def load(key, ext):
        idx, label = key.split("-")
        pic = Image.open(io.BytesIO(data[int(idx), ext]))
        if ext == "jpg":
            return pic
        ids = np.asarray(pic)
        assert set(np.unique(ids)) == {0, 1, 2, 3}
        fg = np.isin(ids, [1, 2]) if label == "dog" else ids == 3
        return Image.fromarray(fg.astype(np.uint8))

    with patch.object(holdout, "PROMPTS", prompts), patch.object(holdout, "sample", load):
        return holdout.evaluate(tr)


def install(tr):
    from audit import audit

    original = tr.train_epoch

    def train(*args, **kw):
        result = original(*args, **kw)
        tr.saved = dict(post=audit(tr), eval=evaluate(tr))
        return result

    tr.train_epoch = train
