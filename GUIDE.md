# Reproduction guide

## Select a configuration

Choose a model in [the results table](README.md) and open its page. Each page links to the environment, all three source files for each case and the validation data. [matrix.csv](matrix.csv) contains the full-precision measurements. The `case` column is the command-line ID.

Use Linux, an idle 48 GiB RTX A6000, a driver compatible with the listed PyTorch wheel, a C++ toolchain and CUDA with `nvcc` on PATH. Set `CUDACXX` if needed. Expose one GPU with `CUDA_VISIBLE_DEVICES`. Run large or host-offloaded cases individually.

## Run the update

From the repository root, activate a fresh environment with the Python version on the model page. This example uses Python 3.12.

```bash
python -m pip install -r environments/dinov2.txt
export CUDA_VISIBLE_DEVICES=0
python -B reproduce.py dinov2-strict-2048 --out runs/dinov2-strict-2048
```

The runner reads `measured_init`, stages upstream files and launches E, C and R sequentially in fresh processes. Each run needs a new output directory. For configurations that exceeded the RTX A6000 memory limit, it runs the paths that fit and lists skipped paths in `comparison.json`. You can run individual programs separately on a larger GPU.

| Option | Effect |
|---|---|
| `--dry-run` | Print the commands without creating files or downloading inputs. |
| `--quick` | Check execution with fewer repetitions or additional state audits where supported. |
| `--skip-prepare` | Use inputs and dependencies already staged with `prepare.py`. |

The default cache is under `~/.cache/gradient-agent`. The upstream recipes may require authorization. GitHub checkouts retrieve the Wan and DiT inputs from Hugging Face. A full Hub snapshot includes these tensors. The loader checks the SHA-256 digests for [Wan](experiments/wan/full-p0-20261221/SHA256SUMS) and [DiT](experiments/dit/inputs/SHA256SUMS) before use. Download the large files themselves if your checkout contains Git LFS pointers.

## Inspect or replace one program

Each configuration has separate entry points for the eager baseline (E), compiled baseline (C) and compiled rewrite (R). The programs share input preparation and low-level operators under [experiments/](experiments/). To run them directly, use the same initialization, GPU and options for each.

```bash
case_id=dinov2-strict-2048
python -B prepare.py "$case_id" --init official
python -B "cases/$case_id/baseline_eager.py" --init official --out runs/E
python -B "cases/$case_id/baseline_compiled.py" --init official --out runs/C
python -B "cases/$case_id/compiled_rewrite.py" --init official --out runs/R
python -B compare.py --E runs/E --C runs/C --R runs/R
```

Each directory contains `invocation.json` and `result.json`. The comparison checks case identity, initialization, recorded input digests and finite losses. It reports the largest absolute loss difference and compares available weight and state digests. The fields captured by each driver are listed in [compare.py](compare.py).

## Interpret the measurements

- **Time** is wall-clock milliseconds per training update. The compilation boundary, warmup and sampling window depend on the driver. Use the measured workload and inspect the raw steps for timing comparisons. Local summaries use the median of the samples read by `compare.py`. Compilation caches, audits and allocator state can affect reruns.
- **Peak** is the maximum allocated GPU memory in GiB within the measurement window. An OOM cell marks the capacity limit on this device. Speedup is defined only for completed, matched timings.
- **Weight RMSE** compares the final trainable parameters with an independent numerical reference. Sum squared differences in FP64, divide by the number of valid parameters times the trajectory count, then take the square root. Reference `64` uses FP64. Reference `32/64` uses FP32 model and gradient arithmetic with TF32 disabled and FP64 AdamW master weights and moments. A smaller error means closer agreement on that trajectory. These short checks do not measure convergence or task accuracy.

## Verify a checkout offline

Run `python -B verify.py --help-all` to check file digests, case coverage, numerical consistency and every entry point. In a full Hugging Face checkout, run `python -B evidence/recompute.py` to verify the timing, allocation and numerical tables against the included records on CPU. Add `--extract /path/to/new/workspace` to unpack the reference programs and measurements alongside their dependencies. The [validation summary](VALIDATION.md) describes the coverage for each model.
