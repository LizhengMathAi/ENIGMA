# Wan2.1-1.3B

The text-to-video update uses Finetrainers operations with fixed VAE and text features. The case ID gives video frames and physical batch size. All inputs use 480 × 832 frames.

**Baseline** · [Full step](../../experiments/wan/full-p0-20261221/update.py), [block compilation](../../experiments/wan/full-p0-20261221/plans.py)

**Rewrite** · [Adjoint route](../../experiments/wan/p0-adjoint-20261221/route.py), [capacity](../../experiments/wan/p0-capacity-20261221/capacity.py)

## Reproduce one configuration

Use Python 3.10 and one RTX A6000. Run from the repository root with a new output directory. The measured initialization is `official`.

Allow at least 37 GiB of free host memory for offloaded B4 and B10 runs. At 49 frames the eager baseline ran out of device memory for B10, B12 and B17. The compiled baseline also exceeded this limit for B12 and B17. Their weight errors come from separate staged runs. All frame counts include final weight, optimizer, buffer, RNG and schedule checks after timing.

```bash
python -m pip install -r environments/wan.txt
CUDA_VISIBLE_DEVICES=0 python -B reproduce.py wan-49f-b2 --out runs/wan-49f-b2
```

Replace the case ID and output directory to run another row. The E, C and R links open the three source files.

## Time and peak GPU allocation

E is the eager baseline, C the compiled baseline and R the compiled rewrite. Time is measured in ms per update and peak allocation in GiB. C/R is the matched speedup.

| Case | Programs | E ms | C ms | R ms | C/R | E GiB | C GiB | R GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `wan-17f-b1` | [E](../../cases/wan-17f-b1/baseline_eager.py) [C](../../cases/wan-17f-b1/baseline_compiled.py) [R](../../cases/wan-17f-b1/compiled_rewrite.py) | 2,211.39 | 1,610.27 | 1,502.18 | 1.072× | 11.679 | 11.360 | 11.226 |
| `wan-33f-b1` | [E](../../cases/wan-33f-b1/baseline_eager.py) [C](../../cases/wan-33f-b1/baseline_compiled.py) [R](../../cases/wan-33f-b1/compiled_rewrite.py) | 4,565.08 | 3,584.84 | 3,236.73 | 1.108× | 12.592 | 12.020 | 11.779 |
| `wan-49f-b1` | [E](../../cases/wan-49f-b1/baseline_eager.py) [C](../../cases/wan-49f-b1/baseline_compiled.py) [R](../../cases/wan-49f-b1/compiled_rewrite.py) | 11,229.89 | 9,668.95 | 6,497.79 | 1.488× | 13.506 | 12.681 | 13.683 |
| `wan-49f-b2` | [E](../../cases/wan-49f-b2/baseline_eager.py) [C](../../cases/wan-49f-b2/baseline_compiled.py) [R](../../cases/wan-49f-b2/compiled_rewrite.py) | 24,106.75 | 19,987.10 | 12,344.22 | 1.619× | 17.325 | 15.676 | 6.372 |
| `wan-49f-b4` | [E](../../cases/wan-49f-b4/baseline_eager.py) [C](../../cases/wan-49f-b4/baseline_compiled.py) [R](../../cases/wan-49f-b4/compiled_rewrite.py) | 48,304.69 | 40,379.48 | 24,015.73 | 1.681× | 26.621 | 23.321 | 12.563 |
| `wan-49f-b7` | [E](../../cases/wan-49f-b7/baseline_eager.py) [C](../../cases/wan-49f-b7/baseline_compiled.py) [R](../../cases/wan-49f-b7/compiled_rewrite.py) | 79,416.72 | 65,084.91 | 45,895.39 | 1.418× | 40.565 | 34.789 | 34.789 |
| `wan-49f-b8` | [E](../../cases/wan-49f-b8/baseline_eager.py) [C](../../cases/wan-49f-b8/baseline_compiled.py) [R](../../cases/wan-49f-b8/compiled_rewrite.py) | 97,214.57 | 80,870.92 | 47,072.04 | 1.718× | 45.212 | 38.612 | 42.534 |
| `wan-49f-b10` | [E](../../cases/wan-49f-b10/baseline_eager.py) [C](../../cases/wan-49f-b10/baseline_compiled.py) [R](../../cases/wan-49f-b10/compiled_rewrite.py) | OOM | 93,782.03 | 65,231.99 | 1.438× | OOM | 46.258 | 35.814 |
| `wan-49f-b12` | [E](../../cases/wan-49f-b12/baseline_eager.py) [C](../../cases/wan-49f-b12/baseline_compiled.py) [R](../../cases/wan-49f-b12/compiled_rewrite.py) | OOM | OOM | 79,156.74 | — | OOM | OOM | 41.371 |
| `wan-49f-b17` | [E](../../cases/wan-49f-b17/baseline_eager.py) [C](../../cases/wan-49f-b17/baseline_compiled.py) [R](../../cases/wan-49f-b17/compiled_rewrite.py) | OOM | OOM | 114,354.14 | — | OOM | OOM | 42.074 |

## Final trainable-weight RMSE

Reference `32/64` · 2 updates per trajectory · 1 trajectory. Lower values indicate closer agreement with the [numerical reference](../../GUIDE.md#interpret-the-measurements).

| Case | Parameters | E | C | R |
|---|---:|---:|---:|---:|
| `wan-17f-b1` | 1,418,996,800 | 3.751896e-08 | 3.751895e-08 | 3.751895e-08 |
| `wan-33f-b1` | 1,418,996,800 | 3.793439e-08 | 3.793440e-08 | 3.793440e-08 |
| `wan-49f-b1` | 1,418,996,800 | 3.680407e-08 | 3.680400e-08 | 3.680400e-08 |
| `wan-49f-b2` | 1,418,996,800 | 4.237580e-08 | 4.237568e-08 | 4.237568e-08 |
| `wan-49f-b4` | 1,418,996,800 | 4.105800e-08 | 4.105796e-08 | 4.105796e-08 |
| `wan-49f-b7` | 1,418,996,800 | 4.410443e-08 | 4.410437e-08 | 4.410437e-08 |
| `wan-49f-b8` | 1,418,996,800 | 4.294783e-08 | 4.294909e-08 | 4.294909e-08 |
| `wan-49f-b10` | 1,418,996,800 | 4.357198e-08 | 4.357191e-08 | 4.357191e-08 |
| `wan-49f-b12` | 1,418,996,800 | 4.425375e-08 | 4.425369e-08 | 4.425369e-08 |
| `wan-49f-b17` | 1,418,996,800 | 5.909249e-05 | 5.906973e-05 | 5.906973e-05 |

## Validation

[Validation records](validation.json) link all 10 cases to their measurement records. There are 4 independent E/C/R program checks covering 3 cases. The table includes 8 matched C/R timings.

[All models](../../README.md) · [Full precision](../../matrix.csv) · [Validation coverage](../../VALIDATION.md)
