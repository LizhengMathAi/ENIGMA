"""Offline inventory, file digests, table cross-checks and source independence."""

from pathlib import Path
import hashlib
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
                if m != "R":
                    assert math.isclose(
                        float(row[m + "/R"]),
                        float(row[m + "_ms"]) / float(row["R_ms"]),
                        rel_tol=1e-8,
                    )
    assert oom == {("wan-49f-b10", "E")} | {(f"wan-49f-b{n}", k) for n in (12, 17) for k in "EC"}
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
