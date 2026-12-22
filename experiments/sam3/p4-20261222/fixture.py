"""Recover only the first 24 annotated frames of DAVIS 2017 dogs-jump."""

import hashlib
import json
import zipfile
import struct
import zlib
import io
import subprocess
import os
from pathlib import Path

from PIL import Image
import numpy as np
from pycocotools import mask as coco

ROOT = Path(os.environ["SAM3_CACHE"])


def fetch(name, start, end, query, sha):
    p = ROOT / name
    if not p.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-filesize",
                "4000000",
                "-r",
                f"{start}-{end}",
                "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip?"
                + query,
                "-o",
                str(p),
            ],
            check=True,
        )
    assert hashlib.sha256(p.read_bytes()).hexdigest() == sha, name
    return p


def frames():
    index = 831365714
    d = zipfile.ZipFile(
        fetch(
            "davis-index",
            index,
            index + 1401050,
            "index=1",
            "c7594a5eba0ccbd2e0ebb47feb85fc6cd6b3d79508e84c8d12b49f55e29b2eeb",
        )
    )
    data = {}
    for ext, low, hi, sha in [
        (
            "jpg",
            281790140,
            284401652,
            "55d8ceaa4b5d819e89000bb298c2c04b672b1576770c96925f3c72938459bd91",
        ),
        ("png", 6489013, 6557548, "fe33f919240651f847565c1650320567609e5eae1e7076ca38b90df468cc4a3b"),
    ]:
        raw = fetch("dogs." + ext + ".range", low, hi, "dogs-" + ext, sha).read_bytes()
        for v in d.infolist():
            if "dogs-jump/" not in v.filename or not v.filename.endswith("." + ext):
                continue
            i = int(v.filename[-9:-4])
            if i >= 24:
                continue
            off = v.header_offset + index - low
            assert raw[off : off + 4] == b"PK\x03\x04"
            off += 30 + sum(struct.unpack_from("<HH", raw, off + 26))
            b = raw[off : off + v.compress_size]
            if v.compress_type == 8:
                b = zlib.decompress(b, -15)
            assert zlib.crc32(b) == v.CRC
            data[i, ext] = b
    assert len(data) == 48
    return data


def main():
    data = frames()
    ann = []
    images = []
    dest = ROOT / "data" / "dogs-jump" / "train"
    dest.mkdir(parents=True, exist_ok=True)
    for i in range(24):
        mask = np.asarray(Image.open(io.BytesIO(data[i, "png"])))
        name = f"{i:05d}.jpg"
        (dest / name).write_bytes(data[i, "jpg"])
        images.append(dict(id=i + 1, width=mask.shape[1], height=mask.shape[0], file_name=name))
        for k in range(1, 4):
            r = coco.encode(np.asfortranarray(mask == k, dtype=np.uint8))
            area = int(coco.area(r))
            box = coco.toBbox(r).tolist()
            if not i:
                print(k, box)
            if area:
                r["counts"] = r["counts"].decode()
                ann.append(
                    dict(
                        id=len(ann) + 1,
                        image_id=i + 1,
                        category_id=2 if k == 3 else 1,
                        bbox=box,
                        area=area,
                        iscrowd=0,
                        segmentation=r,
                    )
                )
    categories = [
        dict(id=1, name="dog", supercategory="animal"),
        dict(id=2, name="person", supercategory="person"),
    ]
    path = dest / "_annotations.coco.json"
    path.write_text(
        json.dumps(dict(images=images, annotations=ann, categories=categories, info={}, licenses=[]))
    )
    print(len(images), len(ann), hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
