# SmolVLA

The LeRobot policy trains the action expert and projections. Each example supplies three 256² views resized to 512². The batch in the case ID counts examples.

**Baseline** · [Policy and step](../../experiments/smolvla/p2-20261221/run.py), vision encoder compilation

**Rewrite** · [Small batches](../../experiments/smolvla/p2-20261221/rewrites.py), [fresh inputs](../../experiments/smolvla/p2-vision-20261221/rewrite.py), [dense contractions](../../experiments/smolvla/p2-dense-20261221/entry8.py)

## Reproduce one configuration

Use Python 3.12 and one RTX A6000. Run from the repository root with a new output directory. The measured initialization is `official`.

B1 through B8 use replay. The larger batches use the fresh-input route. The validation receipts report the available trainable-weight, optimizer and scheduler checks.

```bash
python -m pip install -r environments/smolvla.txt
CUDA_VISIBLE_DEVICES=0 python -B reproduce.py smolvla-b144 --out runs/smolvla-b144
```

Replace the case ID and output directory to run another row. The E, C and R links open the three source files.

## Time and peak GPU allocation

E is the eager baseline, C the compiled baseline and R the compiled rewrite. Time is measured in ms per update and peak allocation in GiB. C/R is the matched speedup.

| Case | Programs | E ms | C ms | R ms | C/R | E GiB | C GiB | R GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `smolvla-b1` | [E](../../cases/smolvla-b1/baseline_eager.py) [C](../../cases/smolvla-b1/baseline_compiled.py) [R](../../cases/smolvla-b1/compiled_rewrite.py) | 119.12 | 115.35 | 42.13 | 2.738× | 1.681 | 1.933 | 1.940 |
| `smolvla-b2` | [E](../../cases/smolvla-b2/baseline_eager.py) [C](../../cases/smolvla-b2/baseline_compiled.py) [R](../../cases/smolvla-b2/compiled_rewrite.py) | 126.00 | 126.35 | 61.44 | 2.057× | 1.860 | 2.112 | 1.951 |
| `smolvla-b4` | [E](../../cases/smolvla-b4/baseline_eager.py) [C](../../cases/smolvla-b4/baseline_compiled.py) [R](../../cases/smolvla-b4/compiled_rewrite.py) | 147.43 | 141.29 | 95.85 | 1.474× | 2.427 | 2.679 | 1.973 |
| `smolvla-b8` | [E](../../cases/smolvla-b8/baseline_eager.py) [C](../../cases/smolvla-b8/baseline_compiled.py) [R](../../cases/smolvla-b8/compiled_rewrite.py) | 188.40 | 181.55 | 167.53 | 1.084× | 3.562 | 3.814 | 2.030 |
| `smolvla-b16` | [E](../../cases/smolvla-b16/baseline_eager.py) [C](../../cases/smolvla-b16/baseline_compiled.py) [R](../../cases/smolvla-b16/compiled_rewrite.py) | 334.22 | 316.71 | 234.70 | 1.349× | 5.797 | 5.797 | 2.930 |
| `smolvla-b32` | [E](../../cases/smolvla-b32/baseline_eager.py) [C](../../cases/smolvla-b32/baseline_compiled.py) [R](../../cases/smolvla-b32/compiled_rewrite.py) | 634.88 | 591.88 | 406.93 | 1.454× | 10.302 | 10.302 | 4.526 |
| `smolvla-b48` | [E](../../cases/smolvla-b48/baseline_eager.py) [C](../../cases/smolvla-b48/baseline_compiled.py) [R](../../cases/smolvla-b48/compiled_rewrite.py) | 919.61 | 862.61 | 583.48 | 1.478× | 14.807 | 14.807 | 6.122 |
| `smolvla-b64` | [E](../../cases/smolvla-b64/baseline_eager.py) [C](../../cases/smolvla-b64/baseline_compiled.py) [R](../../cases/smolvla-b64/compiled_rewrite.py) | 1,211.08 | 1,120.43 | 622.51 | 1.800× | 19.312 | 19.312 | 5.749 |
| `smolvla-b80` | [E](../../cases/smolvla-b80/baseline_eager.py) [C](../../cases/smolvla-b80/baseline_compiled.py) [R](../../cases/smolvla-b80/compiled_rewrite.py) | 1,515.07 | 1,413.27 | 947.15 | 1.492× | 23.817 | 23.817 | 9.313 |
| `smolvla-b96` | [E](../../cases/smolvla-b96/baseline_eager.py) [C](../../cases/smolvla-b96/baseline_compiled.py) [R](../../cases/smolvla-b96/compiled_rewrite.py) | 1,807.56 | 1,670.40 | 928.01 | 1.800× | 28.323 | 28.323 | 7.956 |
| `smolvla-b128` | [E](../../cases/smolvla-b128/baseline_eager.py) [C](../../cases/smolvla-b128/baseline_compiled.py) [R](../../cases/smolvla-b128/compiled_rewrite.py) | 2,419.75 | 2,228.34 | 1,235.18 | 1.804× | 37.333 | 37.333 | 10.163 |
| `smolvla-b144` | [E](../../cases/smolvla-b144/baseline_eager.py) [C](../../cases/smolvla-b144/baseline_compiled.py) [R](../../cases/smolvla-b144/compiled_rewrite.py) | 2,720.16 | 2,501.54 | 1,398.03 | 1.789× | 41.838 | 41.838 | 11.267 |

## Final trainable-weight RMSE

Reference `32/64` · 2 updates per trajectory · 1 trajectory. Lower values indicate closer agreement with the [numerical reference](../../GUIDE.md#interpret-the-measurements).

| Case | Parameters | E | C | R |
|---|---:|---:|---:|---:|
| `smolvla-b1` | 99,880,992 | 2.266627e-07 | 2.266626e-07 | 2.266626e-07 |
| `smolvla-b2` | 99,880,992 | 2.230840e-07 | 2.230879e-07 | 2.230879e-07 |
| `smolvla-b4` | 99,880,992 | 2.328837e-07 | 2.328838e-07 | 2.328838e-07 |
| `smolvla-b8` | 99,880,992 | 2.350893e-07 | 2.350899e-07 | 2.350899e-07 |
| `smolvla-b16` | 99,880,992 | 2.613748e-07 | 2.613751e-07 | 2.613751e-07 |
| `smolvla-b32` | 99,880,992 | 2.660884e-07 | 2.660884e-07 | 2.660884e-07 |
| `smolvla-b48` | 99,880,992 | 2.680307e-07 | 2.680308e-07 | 2.680308e-07 |
| `smolvla-b64` | 99,880,992 | 2.712119e-07 | 2.712119e-07 | 2.712119e-07 |
| `smolvla-b80` | 99,880,992 | 2.723402e-07 | 2.723402e-07 | 2.723402e-07 |
| `smolvla-b96` | 99,880,992 | 2.760466e-07 | 2.760467e-07 | 2.760467e-07 |
| `smolvla-b128` | 99,880,992 | 2.771441e-07 | 2.771442e-07 | 2.771442e-07 |
| `smolvla-b144` | 99,880,992 | 2.756798e-07 | 2.756799e-07 | 2.756799e-07 |

## Validation

[Validation records](validation.json) link all 12 cases to their measurement records. There are 6 independent E/C/R program checks covering 5 cases. The table includes 12 matched C/R timings.

[All models](../../README.md) · [Full precision](../../matrix.csv) · [Validation coverage](../../VALIDATION.md)
