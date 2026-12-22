# SAM 3

The official SAM 3 Hydra Trainer uses the Roboflow recipe and the dogs-jump input. The two configurations cover mask prediction and box detection at 1008².

**Baseline** · [Trainer](../../experiments/sam3/p4-20261222/official.py), compiled MLPs

**Rewrite** · [Joint execution](../../experiments/sam3/p4-20261222/joint.py), [adjoints](../../experiments/sam3/p4-20261222/pullback5.py)

## Reproduce one configuration

Use Python 3.12 and one RTX A6000. Run from the repository root with a new output directory. The measured initialization is `official`.

Obtain access to facebook/sam3 and authenticate with Hugging Face before running the official initialization. The runner builds three CUDA libraries with nvcc and validates weights and optimizer state in separate processes. Masks use three timing orders and boxes use one. See the [guide](../../GUIDE.md) for the sampling windows.

```bash
python -m pip install -r environments/sam3.txt
CUDA_VISIBLE_DEVICES=0 python -B reproduce.py sam3-masks --out runs/sam3-masks
```

Replace the case ID and output directory to run another row. The E, C and R links open the three source files.

## Time and peak GPU allocation

E is the eager baseline, C the compiled baseline and R the compiled rewrite. Time is measured in ms per update and peak allocation in GiB. C/R is the matched speedup.

| Case | Programs | E ms | C ms | R ms | C/R | E GiB | C GiB | R GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `sam3-masks` | [E](../../cases/sam3-masks/baseline_eager.py) [C](../../cases/sam3-masks/baseline_compiled.py) [R](../../cases/sam3-masks/compiled_rewrite.py) | 1,073.49 | 1,008.31 | 531.89 | 1.896× | 16.296 | 15.717 | 15.538 |
| `sam3-boxes` | [E](../../cases/sam3-boxes/baseline_eager.py) [C](../../cases/sam3-boxes/baseline_compiled.py) [R](../../cases/sam3-boxes/compiled_rewrite.py) | 896.25 | 875.90 | 549.31 | 1.595× | 15.672 | 15.094 | 14.717 |

## Final trainable-weight RMSE

Reference `32/64` · 2 updates per trajectory · 1 trajectory. Lower values indicate closer agreement with the [numerical reference](../../GUIDE.md#interpret-the-measurements).

| Case | Parameters | E | C | R |
|---|---:|---:|---:|---:|
| `sam3-masks` | 840,509,750 | 1.695381e-07 | 1.898791e-07 | 1.898791e-07 |
| `sam3-boxes` | 838,210,869 | 1.734765e-07 | 1.912784e-07 | 1.912784e-07 |

## Validation

[Validation records](validation.json) link all 2 cases to their measurement records. There are 4 independent E/C/R program checks covering 2 cases. The table includes 2 matched C/R timings.

[All models](../../README.md) · [Full precision](../../matrix.csv) · [Validation coverage](../../VALIDATION.md)
