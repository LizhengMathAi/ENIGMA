# Reproduction guide

**Pixel 8 users** can [download the complete Windows x64 kit](https://huggingface.co/UniversalAlgorithmic/ENIGMA/resolve/main/downloads/ENIGMA-Pixel8-Windows-x64.zip?download=true) and follow the [physical phone instructions](https://github.com/LizhengMathAi/ENIGMA/tree/main/applications/qwen3-8b-android#run-on-your-pixel-8). The GPU instructions below cover the paper experiments.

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

SAM 3 requires access to the official weights and the CUDA toolkit. On first use, `prepare.py` builds `writeback.so`, `transpose.so` and `residual.so` with `nvcc`. Set `CUDACXX=/path/to/nvcc` to select a compiler. The cache in `~/.cache/gradient-agent/sam3/enigma-cuda/` is keyed by GPU architecture, compiler version, flags and kernel sources.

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

Each directory contains `invocation.json` and `result.json`. The comparison requires matching cases, initial weights and input signatures, and finite losses. See `comparison.json` for the sampling window, reducer, sample count, peak allocation, loss differences and separate weight and state digest checks against C. A differing digest indicates a byte-level difference. Use the independent weight RMSE below to assess error magnitude. The fields captured by each driver are listed in [compare.py](compare.py).

## Interpret the measurements

The default runner uses the sampling windows below. Peak memory is the maximum allocation across the same selected steps. For grouped measurements it takes the largest group peak. The Hub's offline replay calls the same function in [compare.py](compare.py).

| Model and configuration | Samples for each program | Reported time per update |
|---|---|---|
| Qwen3-8B, full and LoRA | Step 2 | Step 2 wall time |
| DINOv2 | Two trajectories of two updates | Median of four times |
| SAM 3 masks | Steps 4–7 in each of E/C/R, C/R/E and R/E/C | Mean of twelve times |
| SAM 3 boxes | Steps 4–7 in one E/C/R run | Mean of four times |
| Wan, 17 or 33 frames | Two pairs of updates | Median of the two pair means |
| Wan, 49 frames, B2 | Two pairs of updates | Mean of four times |
| Wan, 49 frames, all other batches | Step 2 | Step 2 wall time |
| SmolVLA | Two rounds of four timed updates | Median of eight times |
| DiT | Steps 5–7 after four warmups per group. E uses four groups and C/R use eight each. XL/2 BF16 256² B2 uses twelve for each program. | Median of group means |

For [Qwen3-8B](results/qwen3-8b/README.md), each batch accumulates 16 sequences. The featured full-tuning cases `qwen3-full-B` and `qwen3-full-L` time 1,142 and 29,037 tokens respectively without replay. In `qwen3-lora-R`, both batches have 699 tokens. The sequences and supervision change, while all nine lengths hit the CUDA Graph cache on step two. The reported time excludes capture. Run `qwen3-lora-M` for the mixed-length comparison without replay.

Use the default runner for SAM 3. It runs separate seven-step audits for E, C and R and checks their losses against the timing runs. For a direct three-program SAM 3 smoke test, pass `--quick` to all three sources. Quick runs include the audit and omit the speedup. Other quick runs may shorten the sampling window. Use only full runs for performance comparisons.

- **Time** is wall-clock milliseconds per training update. Compilation caches and allocator state can affect reruns.
- **Peak** is the maximum allocated GPU memory in GiB within the measurement window. An OOM cell marks the capacity limit on this device. Speedup is defined only for completed, matched timings.
- **Weight RMSE** compares the final trainable parameters with an independent numerical reference. Sum squared differences in FP64, divide by the number of valid parameters times the trajectory count, then take the square root. Reference `64` uses FP64. Reference `32/64` uses FP32 model and gradient arithmetic with TF32 disabled and FP64 AdamW master weights and moments. A smaller error means closer agreement on that trajectory. These short checks do not measure convergence or task accuracy.

## Verify a checkout offline

Run `python -B verify.py --help-all` to check file digests, case coverage, numerical consistency and every entry point. In a full Hugging Face checkout, run `python -B evidence/recompute.py` to verify the timing, allocation and numerical tables against the included records on CPU. Add `--extract /path/to/new/workspace` to unpack the reference programs and measurements alongside their dependencies. The [validation summary](VALIDATION.md) describes the coverage for each model.
