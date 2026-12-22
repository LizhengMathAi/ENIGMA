# DINOv2-B/14

The official ViT-B/14 backbone is frozen. Each update trains a seeded ADE20K segmentation head on two images. Strict and mixed variants use the same image sizes and baseline.

**Baseline** · [Training](../../experiments/dinov2/p3-20261221/official.py), [backbone](../../experiments/dinov2/p3-20261221/body.py)

**Rewrite** · [Joint reduction](../../experiments/dinov2/p3-20261221/training.py), [paired contractions](../../experiments/dinov2/p3-pairs-20261221/replacement.py)

## Reproduce one configuration

Use Python 3.12 and one RTX A6000. Run from the repository root with a new output directory. The measured initialization is `official`.

The native baselines can produce different weight digests on repeated runs. The strict label identifies the arithmetic path. Check the RMSE alongside the digests. The 512² and 1024² cases also include independent FP64 repeats.

```bash
python -m pip install -r environments/dinov2.txt
CUDA_VISIBLE_DEVICES=0 python -B reproduce.py dinov2-strict-2048 --out runs/dinov2-strict-2048
```

Replace the case ID and output directory to run another row. The E, C and R links open the three source files.

## Time and peak GPU allocation

E is the eager baseline, C the compiled baseline and R the compiled rewrite. Time is measured in ms per update and peak allocation in GiB. C/R is the matched speedup.

| Case | Programs | E ms | C ms | R ms | C/R | E GiB | C GiB | R GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dinov2-strict-512` | [E](../../cases/dinov2-strict-512/baseline_eager.py) [C](../../cases/dinov2-strict-512/baseline_compiled.py) [R](../../cases/dinov2-strict-512/compiled_rewrite.py) | 102.39 | 100.35 | 46.65 | 2.151× | 1.260 | 1.260 | 0.472 |
| `dinov2-strict-1024` | [E](../../cases/dinov2-strict-1024/baseline_eager.py) [C](../../cases/dinov2-strict-1024/baseline_compiled.py) [R](../../cases/dinov2-strict-1024/compiled_rewrite.py) | 586.12 | 576.93 | 376.03 | 1.534× | 3.973 | 3.973 | 0.709 |
| `dinov2-strict-1536` | [E](../../cases/dinov2-strict-1536/baseline_eager.py) [C](../../cases/dinov2-strict-1536/baseline_compiled.py) [R](../../cases/dinov2-strict-1536/compiled_rewrite.py) | 2,064.52 | 2,062.06 | 935.85 | 2.203× | 8.493 | 8.493 | 1.555 |
| `dinov2-strict-2048` | [E](../../cases/dinov2-strict-2048/baseline_eager.py) [C](../../cases/dinov2-strict-2048/baseline_compiled.py) [R](../../cases/dinov2-strict-2048/compiled_rewrite.py) | 5,699.96 | 5,606.97 | 2,508.17 | 2.235× | 14.823 | 14.823 | 2.492 |
| `dinov2-strict-2560` | [E](../../cases/dinov2-strict-2560/baseline_eager.py) [C](../../cases/dinov2-strict-2560/baseline_compiled.py) [R](../../cases/dinov2-strict-2560/compiled_rewrite.py) | 13,113.43 | 13,132.35 | 5,786.47 | 2.269× | 22.957 | 22.957 | 3.669 |
| `dinov2-mixed-512` | [E](../../cases/dinov2-mixed-512/baseline_eager.py) [C](../../cases/dinov2-mixed-512/baseline_compiled.py) [R](../../cases/dinov2-mixed-512/compiled_rewrite.py) | 102.39 | 100.35 | 35.96 | 2.791× | 1.260 | 1.260 | 0.472 |
| `dinov2-mixed-1024` | [E](../../cases/dinov2-mixed-1024/baseline_eager.py) [C](../../cases/dinov2-mixed-1024/baseline_compiled.py) [R](../../cases/dinov2-mixed-1024/compiled_rewrite.py) | 586.12 | 576.93 | 189.70 | 3.041× | 3.973 | 3.973 | 0.709 |
| `dinov2-mixed-1536` | [E](../../cases/dinov2-mixed-1536/baseline_eager.py) [C](../../cases/dinov2-mixed-1536/baseline_compiled.py) [R](../../cases/dinov2-mixed-1536/compiled_rewrite.py) | 2,064.52 | 2,062.06 | 528.04 | 3.905× | 8.493 | 8.493 | 1.345 |
| `dinov2-mixed-2048` | [E](../../cases/dinov2-mixed-2048/baseline_eager.py) [C](../../cases/dinov2-mixed-2048/baseline_compiled.py) [R](../../cases/dinov2-mixed-2048/compiled_rewrite.py) | 5,699.96 | 5,606.97 | 1,310.42 | 4.279× | 14.823 | 14.823 | 2.121 |
| `dinov2-mixed-2560` | [E](../../cases/dinov2-mixed-2560/baseline_eager.py) [C](../../cases/dinov2-mixed-2560/baseline_compiled.py) [R](../../cases/dinov2-mixed-2560/compiled_rewrite.py) | 13,113.43 | 13,132.35 | 2,783.12 | 4.719× | 22.957 | 22.957 | 3.092 |

## Final trainable-weight RMSE

Reference `64` · 2 updates per trajectory · 2 trajectories. Lower values indicate closer agreement with the [numerical reference](../../GUIDE.md#interpret-the-measurements).

| Case | Parameters | E | C | R |
|---|---:|---:|---:|---:|
| `dinov2-strict-512` | 116,886 | 1.015725e-07 | 7.374442e-08 | 1.670664e-07 |
| `dinov2-strict-1024` | 116,886 | 2.005004e-07 | 2.328410e-07 | 4.446990e-07 |
| `dinov2-strict-1536` | 116,886 | 3.019291e-07 | 3.246113e-07 | 4.340793e-07 |
| `dinov2-strict-2048` | 116,886 | 1.385769e-07 | 1.537356e-07 | 2.279670e-07 |
| `dinov2-strict-2560` | 116,886 | 1.259732e-07 | 1.208968e-07 | 2.147538e-07 |
| `dinov2-mixed-512` | 116,886 | 1.015725e-07 | 7.374442e-08 | 1.751408e-07 |
| `dinov2-mixed-1024` | 116,886 | 2.005004e-07 | 2.328410e-07 | 3.145457e-07 |
| `dinov2-mixed-1536` | 116,886 | 3.019291e-07 | 3.246113e-07 | 3.652585e-07 |
| `dinov2-mixed-2048` | 116,886 | 1.385769e-07 | 1.537356e-07 | 1.153396e-07 |
| `dinov2-mixed-2560` | 116,886 | 1.259732e-07 | 1.208968e-07 | 1.554518e-07 |

## Validation

[Validation records](validation.json) link all 10 cases to their measurement records. There are 8 independent E/C/R program checks covering 6 cases. The table includes 10 matched C/R timings.

[All models](../../README.md) · [Full precision](../../matrix.csv) · [Validation coverage](../../VALIDATION.md)
