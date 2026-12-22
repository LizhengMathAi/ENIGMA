"""Single-frame text-prompt diagnostics on six sequences outside the fine-tuning data."""

import io
import struct
import zlib
import numpy as np
from PIL import Image
import torch
from fixture import fetch

# (start, end, SHA-256) of two bounded ranges in the DAVIS trainval archive.
RANGES = {
    "sample-bear-png": (307, 3264, "ecca42b2d80480b47cb4310f4060fed6289d6dcd7593fe9198c01c3d8ea53398"),
    "sample-bear-jpg": (
        20304121,
        20475634,
        "ad1c4e3389909b15fe5d93047326612574f3c835e0ec341e033df30978c8b1ef",
    ),
    "sample-blackswan-png": (
        833004,
        835716,
        "287a790a941ae4b906c61b6f0897387aad93d5f1424cd5ea7783293108fff724",
    ),
    "sample-blackswan-jpg": (
        46052406,
        46182122,
        "34f087de21a16a7fc4cfc0020ad318fb15457112ba786f56d93c3b7fd99b4181",
    ),
    "sample-camel-png": (
        2599544,
        2603830,
        "0069ec93d7ec76a28eed5aa41d07a90ed0f828d39620e60b5c9434b7900b1f14",
    ),
    "sample-camel-jpg": (
        123651016,
        123805589,
        "b6ac9d3e5b96d048eaf666bb560041c78d584fea33a20be56bec2357f6e67fe4",
    ),
    "sample-cows-png": (
        4471581,
        4475110,
        "aed4a0a3eff9b5605294b40d40da6462e44c04d6bd309a3922723f4c9d179ff8",
    ),
    "sample-cows-jpg": (
        191266577,
        191448266,
        "17c6b54867326c3fde65e2d0ad7365b0c31b601e395ebcb10b4348227c5101fa",
    ),
    "sample-dog-png": (
        6076934,
        6080046,
        "fa594877285540cd24e088ff240c86c5c1c4fcf8b85b09500c9829d724b9de8e",
    ),
    "sample-dog-jpg": (
        256513178,
        256626070,
        "36f43a4ec920ab39d4825079d1e1c5c8c9fc3284ed7d3e5c06560a52d1339ce4",
    ),
    "sample-goat-png": (
        8380013,
        8383063,
        "135bd1c97a1f9125588f6fe947b781c94f5bb0034f34247b9f7264cc756f1129",
    ),
    "sample-goat-jpg": (
        345281484,
        345445910,
        "1ae12894455ca821e26b7be5de1310db4771dd66472260651d6f7a40d0d0a94d",
    ),
}
PROMPTS = {
    "bear": "bear",
    "blackswan": "black swan",
    "camel": "camel",
    "cows": "cow",
    "dog": "dog",
    "goat": "goat",
}


def sample(name, ext):
    key = f"sample-{name}-{ext}"
    lo, hi, sha = RANGES[key]
    raw = fetch(key, lo, hi, key, sha).read_bytes()
    assert raw[:4] == b"PK\x03\x04"
    method = struct.unpack_from("<H", raw, 8)[0]
    crc, n = struct.unpack_from("<II", raw, 14)
    length, extra = struct.unpack_from("<HH", raw, 26)
    assert raw[30 : 30 + length].decode().endswith(f"/{name}/00000.{ext}")
    start = 30 + length + extra
    data = raw[start : start + n]
    if method == 8:
        data = zlib.decompress(data, -15)
    assert zlib.crc32(data) == crc
    return Image.open(io.BytesIO(data))


@torch.no_grad()
def evaluate(tr):
    from official import SRC
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from audit import digest

    # Build a fresh, unmodified evaluation graph. Share the final tensors without
    # copying training hooks, optimizer, or sparse-output adapters. No disk state.
    net = build_sam3_image_model(
        bpe_path=str(SRC / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
        device="cpu",
        load_from_HF=False,
        enable_segmentation=True,
        eval_mode=True,
    )
    net.load_state_dict(tr.model.module.state_dict(), strict=True, assign=True)
    net.to("cuda").eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = Sam3Processor(net, confidence_threshold=0.5)
    out = []
    for name, prompt in PROMPTS.items():
        image = sample(name, "jpg").convert("RGB")
        target = np.asarray(sample(name, "png"))
        assert set(np.unique(target)) == {0, 1}
        target = torch.from_numpy(target == 1).to("cuda")
        for mode in ("fp32", "bf16"):
            with torch.autocast("cuda", enabled=mode == "bf16", dtype=torch.bfloat16):
                state = processor.set_image(image)
                state = processor.set_text_prompt(prompt=prompt, state=state)
            pred = state["masks"].reshape(-1, *target.shape).any(0)
            inter = (pred & target).sum().item()
            union = (pred | target).sum().item()
            out.append(
                dict(
                    source=name,
                    prompt=prompt,
                    mode=mode,
                    instances=len(state["scores"]),
                    pixels=int(target.sum()),
                    intersection=inter,
                    union=union,
                    iou=inter / union,
                    mask=digest([("union", pred)]),
                    scores=state["scores"].float().tolist(),
                )
            )
    return out


if __name__ == "__main__":
    for key in PROMPTS:
        image, mask = sample(key, "jpg"), sample(key, "png")
        assert image.size == mask.size
        print(key, image.size, sorted(np.unique(np.asarray(mask)).tolist()))
