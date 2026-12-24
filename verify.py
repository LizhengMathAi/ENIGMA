"""Check the local release, results and independent entry points without a GPU."""

from pathlib import Path
import argparse
import hashlib
import json
import ast
import csv
import math
import subprocess
import sys

from compare import ARMS
from reproduce import commands
from prepare import tensor_inputs

ROOT = Path(__file__).resolve().parent


def digest(path):
    # The optional Windows offline archive is larger than 11 GiB.
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(4 << 20):
            digest.update(block)
    return digest.hexdigest()


def inventory():
    for file in ["SHA256SUMS", "EXTRA.sha256"]:
        path = ROOT / file
        if file == "EXTRA.sha256" and not path.exists():
            continue
        for line in path.read_text().splitlines():
            h, f = line.split("  ", 1)
            assert digest(ROOT / f) == h, f
    inputs = tensor_inputs("wan") | tensor_inputs("dit")
    assert len(inputs) == 26
    for name, expected in inputs.items():
        if (ROOT / name).exists() or (ROOT / "EXTRA.sha256").exists():
            assert digest(ROOT / name) == expected, name


def program(src, help_all):
    code = src.read_text()
    compile(code, str(src), "exec")
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.ImportFrom):
            assert node.module not in ARMS.values()
        if isinstance(node, ast.Import):
            assert not any(a.name in ARMS.values() for a in node.names)
    assert "prepare(__file__" in code or "prepare(\n" in code
    if help_all:
        subprocess.run([sys.executable, "-B", src, "--help"], check=True, stdout=subprocess.DEVNULL)


def verify_case(row, entry, help_all):
    case = row["case"]
    folder = ROOT / "cases" / case
    assert {p.stem for p in folder.glob("*.py")} == set(ARMS.values())
    assert "".join(entry["timing_records"]) == "ECR"
    assert entry["reference_key"].split("/")[0] == row["source"].split("/")[0]
    available = []
    for arm, stem in ARMS.items():
        src = folder / (stem + ".py")
        program(src, help_all)
        err = float(row[arm + "_RMSE"])
        assert math.isfinite(err) and err >= 0
        ms, gib = row[arm + "_ms"], row[arm + "_GiB"]
        if ms == "OOM":
            assert gib == "OOM" and not row[arm + "/R"] and arm in row["staged"].split(",")
        else:
            available.append(arm)
            assert 0 < float(ms) < math.inf and 0 < float(gib) < math.inf
            if arm != "R":
                if any(arm in k and "R" in k for k in entry["timing_records"]):
                    assert math.isclose(
                        float(row[arm + "/R"]), float(ms) / float(row["R_ms"]), rel_tol=1e-8
                    )
                else:
                    assert not row[arm + "/R"]
    plan = [k for k, _ in commands(row, folder, False, False)]
    expected = ["prepare", *available]
    assert [k for k, _ in commands(row, folder, True, False)] == expected
    if case == "sam3-masks":
        expected.extend(
            f"{a}/rotation{i}" for i, order in enumerate(("CRE", "REC"), 1) for a in order
        )
    if case.startswith("sam3-"):
        expected.extend(f"{a}/audit" for a in "ECR")
    assert plan == expected, case
    for check in entry["program_checks"]:
        runs = check["runs"]
        assert set(runs) == set(ARMS) and len({d["init"] for d in runs.values()}) == 1
        for arm, run in runs.items():
            assert run["case"] == case and run["source"] == ARMS[arm] + ".py" and run["quick"]
            if "source_sha256" in run:
                # Receipts identify the source at measurement time. The current tree
                # is independently hashed in SHA256SUMS, including every entry point.
                assert len(bytes.fromhex(run["source_sha256"])) == 32
            assert all(math.isfinite(v) for v in run["loss"])
        for arm in "ER":
            delta = max(
                abs(x - y) for x, y in zip(runs[arm]["loss"], runs["C"]["loss"], strict=True)
            )
            stats = check["checks"][arm + "_vs_C"]
            assert stats["max_abs_loss_difference"] == delta
            for name in ["weights", "state"]:
                if name + "_digest_equal" in stats:
                    assert stats[name + "_digest_equal"] == (runs[arm][name] == runs["C"][name])
    if "deterministic" in entry:
        d = entry["deterministic"]
        assert math.isclose(d["C_ms"] / d["R_ms"], d["C/R"])
        assert min(d["C_GiB"], d["R_GiB"]) > 0
    for s in entry.get("state_checks", []):
        assert 0 <= s["exact_updates"] <= s["updates"] == int(row["steps"])
    if row["featured"] == "True":
        assert any(q["runs"]["R"]["init"] == row["measured_init"] for q in entry["program_checks"])
    return len(available)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--help-all", action="store_true", help="Also run --help in each isolated program"
    )
    args = parser.parse_args()
    inventory()
    with (ROOT / "matrix.csv").open() as f:
        rows = list(csv.DictReader(f))
    cases = {r["case"] for r in rows}
    assert len(rows) == len(cases) == 85
    assert sum(r["featured"] == "True" for r in rows) == 9
    assert {p.name for p in (ROOT / "cases").iterdir() if p.is_dir()} == cases
    families = {p.stem for p in (ROOT / "environments").glob("*.txt")}
    assert len(families) == 6
    for directory in ["experiments", "results"]:
        assert {p.name for p in (ROOT / directory).iterdir() if p.is_dir()} == families
    receipts = {}
    for family in families:
        folder = ROOT / "results" / family
        assert {p.name for p in folder.iterdir()} == {"README.md", "validation.json"}
        data = json.loads((folder / "validation.json").read_text())
        assert data and not receipts.keys() & data.keys()
        assert set(data) == {case for case in cases if case.startswith(family.split("-")[0] + "-")}
        receipts.update(data)
    assert set(receipts) == cases
    pairs = sum(verify_case(r, receipts[r["case"]], args.help_all) for r in rows)
    checks = [e["program_checks"] for e in receipts.values()]
    assert (pairs, sum(map(len, checks)), sum(map(bool, checks))) == (250, 34, 26)
    print(
        f"Verified {len(rows)} configurations, {len(rows) * 3} programs, {pairs} time/peak pairs, {len(rows) * 3} weight errors and {sum(map(len, checks))} independent run groups."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    main()
