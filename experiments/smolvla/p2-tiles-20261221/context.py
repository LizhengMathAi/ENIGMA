"""Use the pinned runtime in this module's sibling directories."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for name in ("p2-20261221", "p2-batch-20261221", "p2-vision-20261221", "p2-products-20261221"):
    sys.path.insert(0, str(ROOT.parent / name))
from extract import init, bench, rewrite  # noqa: E402, F401
from contractions import measure  # noqa: E402, F401


def build():
    init()
    return bench.build("pretrained", bench.DEFAULT)


def vision(net):
    return net.model.vlm_with_expert.get_vlm_model().vision_model
