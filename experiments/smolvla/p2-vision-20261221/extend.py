"""Screen larger physical batches in an isolated worker. Require independent state validation."""

import json
import sys
from pathlib import Path

from trial import main
from partition import TILES


def select(path, b):
    data = json.loads(path.read_text())
    # Exclude the 1-row case. A single noncontiguous slice can dispatch a different kernel.
    pairs = tuple(
        tuple(next(r for r in data[shape + d] if r >= 2) for d in ("F", "R"))
        for shape in ("960x960", "960x320", "960x2560", "2560x960")
    )
    print("large", b, pairs, flush=True)
    TILES[b] = pairs


if __name__ == "__main__":
    batch = int(sys.argv[sys.argv.index("--batch") + 1])
    select(Path(sys.argv.pop(1)), batch)
    main()
