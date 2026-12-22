"""Pin sibling imports in this distribution. No installed project or network required."""

from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "p2-stream-20261221"))
from archive import vision, build, bench, trial, init  # noqa: E402,F401
from training_stream import install_training as gate  # noqa: E402,F401
from lattice import pull  # noqa: E402,F401
from live_probe import time_ms  # noqa: E402,F401
from vision_probe import coefficients, canonical, block64  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
INDEX = 61
