"""Pinned dependencies from the earlier, independently archived P2 campaigns."""

from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "p2-tiles-20261221"))
from context import build, bench, vision, init, measure, rewrite  # noqa: E402, F401
from training_tiles import install_training  # noqa: E402, F401
