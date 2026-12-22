"""R5 entry: keep the earlier official training harness unchanged."""

from pathlib import Path
import runpy
import joint

previous = joint.install


def install(tr, route, compiled=False):
    path, *extensions = route.split(":")
    previous(tr, path, compiled)
    if extensions:
        import pullback5

        pullback5.attach(tr, extensions)


if __name__ == "__main__":
    joint.install = install
    runpy.run_path(str(Path(__file__).with_name("run.py")), run_name="__main__")
