"""Run one matrix.csv configuration in independent processes on a single GPU."""

import argparse
import csv
import json
from pathlib import Path
import shlex
import subprocess
import sys

from compare import ARMS, compare

ROOT = Path(__file__).resolve().parent


def commands(row, output, quick, skip_prepare):
    case = row["case"]
    init = ["--init", row["measured_init"]]
    if not skip_prepare:
        yield "prepare", [sys.executable, "-B", ROOT / "prepare.py", case, *init]

    def program(arm, subdir="", audit=False):
        key = f"{arm}/{subdir}" if subdir else arm
        return key, [
            sys.executable,
            "-B",
            ROOT / "cases" / case / (ARMS[arm] + ".py"),
            *init,
            "--out",
            output / key,
            *(["--quick"] if quick or audit else []),
        ]

    for arm in ARMS:
        if row[arm + "_ms"] != "OOM":
            yield program(arm)
    if not quick and case.startswith("sam3-"):
        if case == "sam3-masks":
            for index, order in enumerate(("CRE", "REC"), 1):
                for arm in order:
                    yield program(arm, f"rotation{index}")
        for arm in ARMS:
            yield program(arm, "audit", audit=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", help="Case ID from matrix.csv")
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    p.add_argument(
        "--quick", action="store_true", help="Check execution with fewer repeats where supported"
    )
    p.add_argument(
        "--skip-prepare", action="store_true", help="Use inputs already staged by prepare.py"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without downloading inputs or creating files",
    )
    a = p.parse_args()
    with (ROOT / "matrix.csv").open() as f:
        row = next((r for r in csv.DictReader(f) if r["case"] == a.case), None)
    if row is None:
        p.error("Unknown case. See matrix.csv for the available IDs.")
    output = a.out.resolve()
    skipped = [arm for arm in ARMS if row[arm + "_ms"] == "OOM"]
    if skipped:
        print(
            "Skipping",
            ", ".join(skipped),
            "due to the recorded RTX A6000 memory limit.",
            flush=True,
        )
    if not a.dry_run:
        output.mkdir(parents=True, exist_ok=False)
    paths = {}
    for key, command in commands(row, output, a.quick, a.skip_prepare):
        print(shlex.join(list(map(str, command))), flush=True)
        if not a.dry_run:
            subprocess.run(command, check=True, cwd=ROOT)
            if key in ARMS:
                paths[key] = output / key
    if a.dry_run:
        return
    report = compare(paths)
    report["skipped_oom_on_a6000"] = skipped
    dest = output / "comparison.json"
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if report["quick"]:
        print("Quick check only. Run without --quick for a speed comparison.")
    for arm, r in report["runs"].items():
        print(f"{arm}  {r['ms']:.3f} ms   {r['peak_GiB']:.3f} GiB")
    if "C/R" in report:
        print(f"Compiled speedup {report['C/R']:.3f}x")
    for pair, check in report["checks"].items():
        print(
            pair,
            "maximum loss difference",
            check["max_abs_loss_difference"],
            "equal weights",
            check["weights_digest_equal"],
            "equal state",
            check["state_digest_equal"],
        )
    print(dest)


if __name__ == "__main__":
    main()
