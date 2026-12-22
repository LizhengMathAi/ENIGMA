"""SAM 3: keep rotated joint projections and reconstruct the wide branch independently."""

import sys
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent.parent / "p4-20261222"
sys.path.insert(0, str(ROOT))
import reconnect
import joint
import run5

install = run5.install
pack = reconnect.Tape.pack


def mixed(tr, route, compiled=False):
    if route.startswith("keep/"):
        route = route.split("/", 1)[1]

        def keep(self, value):
            if type(value.grad_fn).__name__ == "RotatedBackward":
                # Do not pin the interleaved QKV storage solely for a strided view of V.
                self.rot += 1
                if value.stride(2) == 3072:
                    return value.detach().transpose(1, 2).contiguous().transpose(1, 2)
                return value.detach()
            return pack(self, value)

        reconnect.Tape.pack = keep
    install(tr, route, compiled)


if __name__ == "__main__":
    joint.install = mixed
    runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
