"""Evaluate the untrained official initialization on the additional same-video split."""

from pathlib import Path
import runpy
import holdout
from domain5 import evaluate

if __name__ == "__main__":
    holdout.evaluate_initial = holdout.evaluate

    # start.py imports the evaluation function at module initialization.
    def initial(tr):
        holdout.evaluate = holdout.evaluate_initial
        return evaluate(tr)

    holdout.evaluate = initial
    runpy.run_path(str(Path(__file__).with_name("start.py")), run_name="__main__")
