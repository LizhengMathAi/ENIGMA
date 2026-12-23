# Qwen3-8B

Full-parameter and LoRA updates follow the MS-SWIFT recipe. Each update accumulates 16 microbatches. The letter in the case ID selects a pair of token batches. The arrow gives the token count in the first and second updates.

**Baseline** · [Recipe](../../experiments/qwen3-8b/p1-20261221/recipe.py), [update](../../experiments/qwen3-8b/p1-20261221/update.py)

**Rewrite** · [Short inputs](../../experiments/qwen3-8b/p1-history-20261221/route.py), [LoRA replay](../../experiments/qwen3-8b/p1-stream-20261221/tape.py), [long sequences](../../experiments/qwen3-8b/p1-lattice-20261221/long.py), [LoRA offload](../../experiments/qwen3-8b/p1-memory-20261222/offload.py). Regional or linear-only compilation varies by input.

## Reproduce one configuration

Use Python 3.10 and one RTX A6000. Run from the repository root with a new output directory. The measured initialization is `official`.

Full B and L use host memory and run without CUDA Graph replay. B starts with zero AdamW moments and tracks input rows from the first update. LoRA R uses two different batches with the same length profile. All nine lengths hit the capture cache on step two. The speedup excludes graph capture. LoRA M tests mixed lengths without replay.

```bash
python -m pip install -r environments/qwen3-8b.txt
CUDA_VISIBLE_DEVICES=0 python -B reproduce.py qwen3-full-B --out runs/qwen3-full-B
```

Replace the case ID and output directory to run another row. The E, C and R links open the three source files.

## Time and peak GPU allocation

E is the eager baseline, C the compiled baseline and R the compiled rewrite. Time is measured in ms per update and peak allocation in GiB. C/R is the matched speedup.

| Case | Programs | E ms | C ms | R ms | C/R | E GiB | C GiB | R GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen3-full-A` | [E](../../cases/qwen3-full-A/baseline_eager.py) [C](../../cases/qwen3-full-A/baseline_compiled.py) [R](../../cases/qwen3-full-A/compiled_rewrite.py) | 4,708.05 | 4,876.87 | 4,484.52 | 1.087× | 42.297 | 42.297 | 42.297 |
| `qwen3-full-T` | [E](../../cases/qwen3-full-T/baseline_eager.py) [C](../../cases/qwen3-full-T/baseline_compiled.py) [R](../../cases/qwen3-full-T/compiled_rewrite.py) | 4,715.30 | 4,763.02 | 1,226.54 | 3.883× | 42.297 | 42.297 | 44.940 |
| `qwen3-full-B` | [E](../../cases/qwen3-full-B/baseline_eager.py) [C](../../cases/qwen3-full-B/baseline_compiled.py) [R](../../cases/qwen3-full-B/compiled_rewrite.py) | 4,778.80 | 4,806.01 | 1,460.65 | 3.290× | 42.298 | 42.298 | 44.531 |
| `qwen3-full-M` | [E](../../cases/qwen3-full-M/baseline_eager.py) [C](../../cases/qwen3-full-M/baseline_compiled.py) [R](../../cases/qwen3-full-M/compiled_rewrite.py) | 20,977.13 | 20,911.64 | 11,220.98 | 1.864× | 46.470 | 46.470 | 45.487 |
| `qwen3-full-L` | [E](../../cases/qwen3-full-L/baseline_eager.py) [C](../../cases/qwen3-full-L/baseline_compiled.py) [R](../../cases/qwen3-full-L/compiled_rewrite.py) | 31,477.63 | 31,898.99 | 16,207.31 | 1.968× | 45.213 | 45.213 | 45.738 |
| `qwen3-lora-R` | [E](../../cases/qwen3-lora-R/baseline_eager.py) [C](../../cases/qwen3-lora-R/baseline_compiled.py) [R](../../cases/qwen3-lora-R/compiled_rewrite.py) | 7,242.68 | 7,270.76 | 1,360.22 | 5.345× | 15.776 | 15.749 | 15.798 |
| `qwen3-lora-A` | [E](../../cases/qwen3-lora-A/baseline_eager.py) [C](../../cases/qwen3-lora-A/baseline_compiled.py) [R](../../cases/qwen3-lora-A/compiled_rewrite.py) | 7,356.77 | 7,075.53 | 5,062.60 | 1.398× | 15.808 | 15.785 | 16.521 |
| `qwen3-lora-T` | [E](../../cases/qwen3-lora-T/baseline_eager.py) [C](../../cases/qwen3-lora-T/baseline_compiled.py) [R](../../cases/qwen3-lora-T/compiled_rewrite.py) | 6,917.21 | 7,179.32 | 1,382.69 | 5.192× | 15.803 | 15.780 | 15.726 |
| `qwen3-lora-B` | [E](../../cases/qwen3-lora-B/baseline_eager.py) [C](../../cases/qwen3-lora-B/baseline_compiled.py) [R](../../cases/qwen3-lora-B/compiled_rewrite.py) | 7,047.00 | 7,214.48 | 4,973.63 | 1.451× | 15.882 | 15.882 | 17.074 |
| `qwen3-lora-D` | [E](../../cases/qwen3-lora-D/baseline_eager.py) [C](../../cases/qwen3-lora-D/baseline_compiled.py) [R](../../cases/qwen3-lora-D/compiled_rewrite.py) | 8,511.85 | 8,761.64 | 2,596.62 | 3.374× | 18.822 | 18.822 | 18.449 |
| `qwen3-lora-M` | [E](../../cases/qwen3-lora-M/baseline_eager.py) [C](../../cases/qwen3-lora-M/baseline_compiled.py) [R](../../cases/qwen3-lora-M/compiled_rewrite.py) | 23,257.94 | 22,947.06 | 17,684.37 | 1.298× | 18.921 | 18.921 | 18.963 |

## Final trainable-weight RMSE

Reference `32/64` · 2 updates per trajectory · 1 trajectory. Lower values indicate closer agreement with the [numerical reference](../../GUIDE.md#interpret-the-measurements).

| Case | Parameters | E | C | R |
|---|---:|---:|---:|---:|
| `qwen3-full-A` | 8,190,735,360 | 7.627429e-06 | 7.627146e-06 | 7.627146e-06 |
| `qwen3-full-T` | 8,190,735,360 | 7.636274e-05 | 7.636274e-05 | 7.636274e-05 |
| `qwen3-full-B` | 8,190,735,360 | 7.623880e-05 | 7.623880e-05 | 7.623880e-05 |
| `qwen3-full-M` | 8,190,735,360 | 7.659594e-05 | 7.659594e-05 | 7.659594e-05 |
| `qwen3-full-L` | 8,190,735,360 | 7.720444e-05 | 7.720444e-05 | 7.720444e-05 |
| `qwen3-lora-R` | 21,823,488 | 2.175209e-05 | 1.892169e-05 | 1.892169e-05 |
| `qwen3-lora-A` | 21,823,488 | 4.066206e-07 | 3.797349e-07 | 3.797349e-07 |
| `qwen3-lora-T` | 21,823,488 | 2.823804e-05 | 2.255131e-05 | 2.255131e-05 |
| `qwen3-lora-B` | 21,823,488 | 2.563605e-05 | 2.563605e-05 | 2.563605e-05 |
| `qwen3-lora-D` | 21,823,488 | 2.103043e-05 | 1.958177e-05 | 1.958177e-05 |
| `qwen3-lora-M` | 21,823,488 | 2.536638e-05 | 2.536638e-05 | 2.536638e-05 |

## Validation

[Validation records](validation.json) link all 11 cases to their measurement records. There are 7 independent E/C/R program checks covering 5 cases. The table includes 11 matched C/R timings.

[All models](../../README.md) · [Full precision](../../matrix.csv) · [Validation coverage](../../VALIDATION.md)
