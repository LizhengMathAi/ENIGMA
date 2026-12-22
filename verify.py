"""Offline inventory, file digests, table cross-checks and source independence."""

from pathlib import Path
import hashlib
import json
import ast
import csv
import math
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    rows = list(csv.DictReader((ROOT / "matrix.csv").open()))
    cases = ROOT / "cases"
    assert len(rows) == len({r["case"] for r in rows}) == 85
    assert {p.name for p in cases.iterdir() if p.is_dir()} == {r["case"] for r in rows}
    files = ["baseline_eager", "baseline_compiled", "compiled_rewrite"]
    oom = set()
    grid = list(csv.DictReader((ROOT / "results/px-grid.csv").open()))
    assert len(grid) == len(rows)
    for item, row in zip(grid, rows, strict=True):
        assert all(row[key] == value for key, value in item.items())
    reruns = {}
    for name in ("main", "deterministic"):
        data = list(csv.DictReader((ROOT / f"results/dit-{name}.csv").open()))
        assert len(data) == 40
        reruns[name] = {r["case"]: r for r in data}
        assert set(reruns[name]) == {r["case"] for r in rows if r["case"].startswith("dit-")}
        for r in data:
            assert float(r["R_MiB"]) > 0 and float(r["C_MiB"]) > 0
            assert math.isclose(float(r["C_ms"]) / float(r["R_ms"]), float(r["C/R"]))
    with (ROOT / "results/dit-precision.csv").open() as f:
        precision = list(csv.DictReader(f))
    assert len(precision) == 80 and {(r["case"], r["seed"]) for r in precision} == {
        (case, seed) for case in reruns["main"] for seed in ("2029", "2039")
    }
    assert sum(int(r["updates"]) for r in precision) == 560
    assert all(0 <= int(r["exact_updates"]) <= int(r["updates"]) for r in precision)
    quick = json.loads((ROOT / "results/quick-check.json").read_text())
    for receipt in quick:
        for arm, stem in zip("ECR", files, strict=True):
            run = receipt["runs"][arm]
            if run["case"].startswith("dit-"):
                assert (
                    hashlib.sha256((cases / run["case"] / (stem + ".py")).read_bytes()).hexdigest()
                    == run["source_sha256"]
                )
    for row in rows:
        folder = cases / row["case"]
        assert {p.stem for p in folder.glob("*.py")} == set(files)
        for m, stem in zip("ECR", files, strict=True):
            src = folder / (stem + ".py")
            code = src.read_text()
            compile(code, str(src), "exec")
            for node in ast.walk(ast.parse(code)):
                if isinstance(node, ast.ImportFrom):
                    assert node.module not in files
                if isinstance(node, ast.Import):
                    assert not any(a.name in files for a in node.names)
            assert "prepare(__file__" in code or "prepare(\n" in code
            if "--help-all" in sys.argv:
                subprocess.run(
                    [sys.executable, "-B", src, "--help"], check=True, stdout=subprocess.DEVNULL
                )
            assert math.isfinite(float(row[m + "_RMSE"])) and float(row[m + "_RMSE"]) >= 0
            if row[m + "_ms"] == "OOM":
                oom.add((row["case"], m))
                assert row[m + "_GiB"] == "OOM"
            else:
                assert float(row[m + "_ms"]) > 0 and float(row[m + "_GiB"]) > 0
                if row["case"].startswith("dit-") and m == "E":
                    assert not row["E/R"]  # E was measured before the compiled rerun.
                    continue
                if m != "R":
                    assert math.isclose(
                        float(row[m + "/R"]),
                        float(row[m + "_ms"]) / float(row["R_ms"]),
                        rel_tol=1e-8,
                    )
        if row["case"].startswith("dit-"):
            run = reruns["main"][row["case"]]
            assert float(row["C_ms"]) == float(run["C_ms"])
            assert float(row["R_ms"]) == float(run["R_ms"])
            assert float(row["C_GiB"]) * 1024 == float(run["C_MiB"])
            assert float(row["R_GiB"]) * 1024 == float(run["R_MiB"])
            assert "u.owned.pop(" in (folder / "compiled_rewrite.py").read_text()
    assert oom == {("wan-49f-b10", "E")} | {(f"wan-49f-b{n}", k) for n in (12, 17) for k in "EC"}
    # A release checkout should contain only the active DiT runtime and vendor code.
    if (ROOT / "experiments/dit").is_dir():
        runtime = json.loads((ROOT / "results/dit-runtime.json").read_text())
        scripts = {
            str(p.relative_to(ROOT))
            for p in (ROOT / "experiments/dit").rglob("*.py")
            if "vendor" not in p.parts
        }
        assert scripts == set(runtime) and len(runtime) == 7, scripts ^ set(runtime)
        for name, digest in runtime.items():
            path = ROOT / name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
            compile(path.read_text(), str(path), "exec")
    for name in ["SHA256SUMS", "EXTRA.sha256"]:
        if not (ROOT / name).exists() and name != "SHA256SUMS":
            continue
        for line in (ROOT / name).read_text().splitlines():
            h, f = line.split("  ", 1)
            assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f
    print(
        "Verified 85 configurations, 255 sources, 250 timing and memory pairs, 5 OOM entries and 255 weight errors."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    main()
