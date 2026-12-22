"""Derive grouped iteration order from contraction coordinates, without model labels.

Every tile writes a disjoint region after all old-weight reads. A permutation thus
preserves the recurrence and each tile's floating operation order exactly.
"""
from collections import defaultdict
import torch


def install(module):
    module.configs.update({"cache4": (64, 64, 32, 4), "cache8": (64, 64, 32, 4)})
    original = module.Panels.__init__
    def initialize(self, path, choices):
        original(self, path, choices)
        for key in choices:
            if key not in ("cache4", "cache8"):
                continue
            group = int(key[-1])
            sparse, table = self.tiling[key]
            rows = table.cpu().tolist()
            # [parameter, state base, row offset, column offset, height, width]
            ordered = sorted(rows, key=lambda r: (r[0], r[2] // (64 * group), r[3], r[2]))
            assert sorted(map(tuple, rows)) == sorted(map(tuple, ordered))
            self.tiling[key] = (sparse, torch.tensor(ordered, dtype=torch.int32, device="cuda"))
    module.Panels.__init__ = initialize
