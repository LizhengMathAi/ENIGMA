# DiT

S/2, B/2, L/2 and XL/2 use the learned-range variance objective, an explicit class-drop mask and a fused AdamW baseline. The measurements use seeded random weights. Official weights are optional for XL/2. The individual programs also accept a matching local state dictionary with `--init checkpoint --checkpoint PATH`.

**Baseline** · [Objective](../../experiments/dit/robustness-20261219/xl.py), [packed step](../../experiments/dit/robustness-20261219/step.py)

**Rewrite** · [Lifted products](../../experiments/dit/robustness-20261219/longsum.py), [XL/2 BF16 B2 schedule](../../experiments/dit/xl-a6000-search-20261219-bf16/schedule.py)

## Reproduce one configuration

Use Python 3.10 and one RTX A6000. Run from the repository root with a new output directory. The measured initialization is `random`.

Each C/R group resets the state, warms up for four updates and times the next three without replay. The table reports median time and maximum allocation across eight groups, or twelve for XL/2 BF16 at 256² B2. E was timed separately. The supplemental deterministic checks use twelve groups with `CUBLAS_WORKSPACE_CONFIG=:4096:8` and record buffer reuse per configuration. State comparisons use seeds 2029 and 2039 and include alignment padding. The FP64 reference uses seed 2029 and valid parameters only.

```bash
python -m pip install -r environments/dit.txt
CUDA_VISIBLE_DEVICES=0 python -B reproduce.py dit-XL-bf16-256-b2 --out runs/dit-XL-bf16-256-b2
```

Replace the case ID and output directory to run another row. The E, C and R links open the three source files.

## Time and peak GPU allocation

E is the eager baseline, C the compiled baseline and R the compiled rewrite. Time is measured in ms per update and peak allocation in GiB. C/R is the matched speedup.

| Case | Programs | E ms | C ms | R ms | C/R | E GiB | C GiB | R GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dit-XL-bf16-256-b1` | [E](../../cases/dit-XL-bf16-256-b1/baseline_eager.py) [C](../../cases/dit-XL-bf16-256-b1/baseline_compiled.py) [R](../../cases/dit-XL-bf16-256-b1/compiled_rewrite.py) | 83.18 | 79.16 | 56.85 | 1.392× | 12.617 | 12.625 | 11.699 |
| `dit-XL-bf16-256-b2` | [E](../../cases/dit-XL-bf16-256-b2/baseline_eager.py) [C](../../cases/dit-XL-bf16-256-b2/baseline_compiled.py) [R](../../cases/dit-XL-bf16-256-b2/compiled_rewrite.py) | 94.92 | 84.76 | 54.40 | 1.558× | 12.612 | 12.623 | 12.037 |
| `dit-XL-bf16-256-b4` | [E](../../cases/dit-XL-bf16-256-b4/baseline_eager.py) [C](../../cases/dit-XL-bf16-256-b4/baseline_compiled.py) [R](../../cases/dit-XL-bf16-256-b4/compiled_rewrite.py) | 118.02 | 106.93 | 88.96 | 1.202× | 12.934 | 12.692 | 12.630 |
| `dit-XL-bf16-256-b8` | [E](../../cases/dit-XL-bf16-256-b8/baseline_eager.py) [C](../../cases/dit-XL-bf16-256-b8/baseline_compiled.py) [R](../../cases/dit-XL-bf16-256-b8/compiled_rewrite.py) | 166.16 | 144.09 | 137.90 | 1.045× | 14.436 | 13.894 | 13.865 |
| `dit-XL-fp32-256-b1` | [E](../../cases/dit-XL-fp32-256-b1/baseline_eager.py) [C](../../cases/dit-XL-fp32-256-b1/baseline_compiled.py) [R](../../cases/dit-XL-fp32-256-b1/compiled_rewrite.py) | 109.93 | 108.43 | 91.35 | 1.187× | 12.601 | 12.595 | 10.680 |
| `dit-XL-fp32-256-b2` | [E](../../cases/dit-XL-fp32-256-b2/baseline_eager.py) [C](../../cases/dit-XL-fp32-256-b2/baseline_compiled.py) [R](../../cases/dit-XL-fp32-256-b2/compiled_rewrite.py) | 155.12 | 152.12 | 132.81 | 1.145× | 12.600 | 12.598 | 11.226 |
| `dit-XL-fp32-256-b4` | [E](../../cases/dit-XL-fp32-256-b4/baseline_eager.py) [C](../../cases/dit-XL-fp32-256-b4/baseline_compiled.py) [R](../../cases/dit-XL-fp32-256-b4/compiled_rewrite.py) | 243.85 | 239.48 | 218.29 | 1.097× | 12.661 | 12.724 | 12.360 |
| `dit-XL-fp32-256-b8` | [E](../../cases/dit-XL-fp32-256-b8/baseline_eager.py) [C](../../cases/dit-XL-fp32-256-b8/baseline_compiled.py) [R](../../cases/dit-XL-fp32-256-b8/compiled_rewrite.py) | 411.93 | 401.87 | 400.06 | 1.005× | 15.140 | 14.607 | 14.658 |
| `dit-XL-bf16-512-b1` | [E](../../cases/dit-XL-bf16-512-b1/baseline_eager.py) [C](../../cases/dit-XL-bf16-512-b1/baseline_compiled.py) [R](../../cases/dit-XL-bf16-512-b1/compiled_rewrite.py) | 124.74 | 112.34 | 93.93 | 1.196× | 12.931 | 12.697 | 12.633 |
| `dit-XL-bf16-512-b2` | [E](../../cases/dit-XL-bf16-512-b2/baseline_eager.py) [C](../../cases/dit-XL-bf16-512-b2/baseline_compiled.py) [R](../../cases/dit-XL-bf16-512-b2/compiled_rewrite.py) | 179.07 | 154.30 | 146.39 | 1.054× | 14.436 | 13.895 | 13.868 |
| `dit-XL-fp32-512-b1` | [E](../../cases/dit-XL-fp32-512-b1/baseline_eager.py) [C](../../cases/dit-XL-fp32-512-b1/baseline_compiled.py) [R](../../cases/dit-XL-fp32-512-b1/compiled_rewrite.py) | 302.16 | 297.77 | 278.18 | 1.070× | 12.664 | 12.726 | 12.360 |
| `dit-XL-fp32-512-b2` | [E](../../cases/dit-XL-fp32-512-b2/baseline_eager.py) [C](../../cases/dit-XL-fp32-512-b2/baseline_compiled.py) [R](../../cases/dit-XL-fp32-512-b2/compiled_rewrite.py) | 525.40 | 514.47 | 513.74 | 1.001× | 15.136 | 14.606 | 14.657 |
| `dit-L-bf16-256-b1` | [E](../../cases/dit-L-bf16-256-b1/baseline_eager.py) [C](../../cases/dit-L-bf16-256-b1/baseline_compiled.py) [R](../../cases/dit-L-bf16-256-b1/compiled_rewrite.py) | 60.34 | 54.63 | 38.80 | 1.408× | 8.557 | 8.562 | 7.951 |
| `dit-L-bf16-256-b2` | [E](../../cases/dit-L-bf16-256-b2/baseline_eager.py) [C](../../cases/dit-L-bf16-256-b2/baseline_compiled.py) [R](../../cases/dit-L-bf16-256-b2/compiled_rewrite.py) | 67.05 | 60.09 | 45.93 | 1.308× | 8.559 | 8.570 | 8.197 |
| `dit-L-bf16-256-b4` | [E](../../cases/dit-L-bf16-256-b4/baseline_eager.py) [C](../../cases/dit-L-bf16-256-b4/baseline_compiled.py) [R](../../cases/dit-L-bf16-256-b4/compiled_rewrite.py) | 84.31 | 74.46 | 62.20 | 1.197× | 8.873 | 8.654 | 8.659 |
| `dit-L-bf16-256-b8` | [E](../../cases/dit-L-bf16-256-b8/baseline_eager.py) [C](../../cases/dit-L-bf16-256-b8/baseline_compiled.py) [R](../../cases/dit-L-bf16-256-b8/compiled_rewrite.py) | 121.13 | 102.26 | 96.54 | 1.059× | 10.031 | 9.609 | 9.625 |
| `dit-L-fp32-256-b1` | [E](../../cases/dit-L-fp32-256-b1/baseline_eager.py) [C](../../cases/dit-L-fp32-256-b1/baseline_compiled.py) [R](../../cases/dit-L-fp32-256-b1/compiled_rewrite.py) | 76.20 | 75.80 | 62.28 | 1.217× | 8.558 | 8.551 | 7.302 |
| `dit-L-fp32-256-b2` | [E](../../cases/dit-L-fp32-256-b2/baseline_eager.py) [C](../../cases/dit-L-fp32-256-b2/baseline_compiled.py) [R](../../cases/dit-L-fp32-256-b2/compiled_rewrite.py) | 110.02 | 108.38 | 91.79 | 1.181× | 8.555 | 8.552 | 7.719 |
| `dit-L-fp32-256-b4` | [E](../../cases/dit-L-fp32-256-b4/baseline_eager.py) [C](../../cases/dit-L-fp32-256-b4/baseline_compiled.py) [R](../../cases/dit-L-fp32-256-b4/compiled_rewrite.py) | 172.98 | 170.06 | 152.60 | 1.114× | 8.786 | 8.842 | 8.585 |
| `dit-L-fp32-256-b8` | [E](../../cases/dit-L-fp32-256-b8/baseline_eager.py) [C](../../cases/dit-L-fp32-256-b8/baseline_compiled.py) [R](../../cases/dit-L-fp32-256-b8/compiled_rewrite.py) | 297.91 | 290.01 | 283.10 | 1.024× | 10.688 | 10.278 | 10.319 |
| `dit-B-bf16-256-b1` | [E](../../cases/dit-B-bf16-256-b1/baseline_eager.py) [C](../../cases/dit-B-bf16-256-b1/baseline_compiled.py) [R](../../cases/dit-B-bf16-256-b1/compiled_rewrite.py) | 22.04 | 19.31 | 13.01 | 1.485× | 2.456 | 2.461 | 2.305 |
| `dit-B-bf16-256-b2` | [E](../../cases/dit-B-bf16-256-b2/baseline_eager.py) [C](../../cases/dit-B-bf16-256-b2/baseline_compiled.py) [R](../../cases/dit-B-bf16-256-b2/compiled_rewrite.py) | 22.37 | 19.34 | 15.12 | 1.279× | 2.459 | 2.470 | 2.398 |
| `dit-B-bf16-256-b4` | [E](../../cases/dit-B-bf16-256-b4/baseline_eager.py) [C](../../cases/dit-B-bf16-256-b4/baseline_compiled.py) [R](../../cases/dit-B-bf16-256-b4/compiled_rewrite.py) | 28.10 | 23.60 | 20.01 | 1.179× | 2.671 | 2.588 | 2.581 |
| `dit-B-bf16-256-b8` | [E](../../cases/dit-B-bf16-256-b8/baseline_eager.py) [C](../../cases/dit-B-bf16-256-b8/baseline_compiled.py) [R](../../cases/dit-B-bf16-256-b8/compiled_rewrite.py) | 39.46 | 31.69 | 30.77 | 1.030× | 3.114 | 2.944 | 2.950 |
| `dit-B-fp32-256-b1` | [E](../../cases/dit-B-fp32-256-b1/baseline_eager.py) [C](../../cases/dit-B-fp32-256-b1/baseline_compiled.py) [R](../../cases/dit-B-fp32-256-b1/compiled_rewrite.py) | 25.05 | 23.09 | 20.14 | 1.146× | 2.456 | 2.450 | 2.135 |
| `dit-B-fp32-256-b2` | [E](../../cases/dit-B-fp32-256-b2/baseline_eager.py) [C](../../cases/dit-B-fp32-256-b2/baseline_compiled.py) [R](../../cases/dit-B-fp32-256-b2/compiled_rewrite.py) | 34.75 | 33.11 | 29.01 | 1.142× | 2.457 | 2.458 | 2.306 |
| `dit-B-fp32-256-b4` | [E](../../cases/dit-B-fp32-256-b4/baseline_eager.py) [C](../../cases/dit-B-fp32-256-b4/baseline_compiled.py) [R](../../cases/dit-B-fp32-256-b4/compiled_rewrite.py) | 53.23 | 50.96 | 46.06 | 1.106× | 2.706 | 2.621 | 2.632 |
| `dit-B-fp32-256-b8` | [E](../../cases/dit-B-fp32-256-b8/baseline_eager.py) [C](../../cases/dit-B-fp32-256-b8/baseline_compiled.py) [R](../../cases/dit-B-fp32-256-b8/compiled_rewrite.py) | 91.23 | 85.63 | 82.38 | 1.039× | 3.431 | 3.264 | 3.299 |
| `dit-B-bf16-512-b1` | [E](../../cases/dit-B-bf16-512-b1/baseline_eager.py) [C](../../cases/dit-B-bf16-512-b1/baseline_compiled.py) [R](../../cases/dit-B-bf16-512-b1/compiled_rewrite.py) | 30.07 | 25.31 | 21.66 | 1.169× | 2.672 | 2.590 | 2.584 |
| `dit-B-bf16-512-b2` | [E](../../cases/dit-B-bf16-512-b2/baseline_eager.py) [C](../../cases/dit-B-bf16-512-b2/baseline_compiled.py) [R](../../cases/dit-B-bf16-512-b2/compiled_rewrite.py) | 41.96 | 34.10 | 32.74 | 1.042× | 3.114 | 2.945 | 2.952 |
| `dit-B-fp32-512-b1` | [E](../../cases/dit-B-fp32-512-b1/baseline_eager.py) [C](../../cases/dit-B-fp32-512-b1/baseline_compiled.py) [R](../../cases/dit-B-fp32-512-b1/compiled_rewrite.py) | 66.41 | 63.62 | 59.03 | 1.078× | 2.707 | 2.623 | 2.633 |
| `dit-B-fp32-512-b2` | [E](../../cases/dit-B-fp32-512-b2/baseline_eager.py) [C](../../cases/dit-B-fp32-512-b2/baseline_compiled.py) [R](../../cases/dit-B-fp32-512-b2/compiled_rewrite.py) | 114.36 | 109.96 | 106.54 | 1.032× | 3.431 | 3.265 | 3.299 |
| `dit-S-bf16-256-b1` | [E](../../cases/dit-S-bf16-256-b1/baseline_eager.py) [C](../../cases/dit-S-bf16-256-b1/baseline_compiled.py) [R](../../cases/dit-S-bf16-256-b1/compiled_rewrite.py) | 20.62 | 11.89 | 7.00 | 1.697× | 0.637 | 0.639 | 0.615 |
| `dit-S-bf16-256-b2` | [E](../../cases/dit-S-bf16-256-b2/baseline_eager.py) [C](../../cases/dit-S-bf16-256-b2/baseline_compiled.py) [R](../../cases/dit-S-bf16-256-b2/compiled_rewrite.py) | 18.73 | 10.99 | 7.28 | 1.509× | 0.680 | 0.662 | 0.666 |
| `dit-S-bf16-256-b4` | [E](../../cases/dit-S-bf16-256-b4/baseline_eager.py) [C](../../cases/dit-S-bf16-256-b4/baseline_compiled.py) [R](../../cases/dit-S-bf16-256-b4/compiled_rewrite.py) | 16.13 | 12.47 | 7.98 | 1.563× | 0.804 | 0.755 | 0.761 |
| `dit-S-bf16-256-b8` | [E](../../cases/dit-S-bf16-256-b8/baseline_eager.py) [C](../../cases/dit-S-bf16-256-b8/baseline_compiled.py) [R](../../cases/dit-S-bf16-256-b8/compiled_rewrite.py) | 17.21 | 12.54 | 11.25 | 1.115× | 1.036 | 0.944 | 0.959 |
| `dit-S-fp32-256-b1` | [E](../../cases/dit-S-fp32-256-b1/baseline_eager.py) [C](../../cases/dit-S-fp32-256-b1/baseline_compiled.py) [R](../../cases/dit-S-fp32-256-b1/compiled_rewrite.py) | 17.51 | 11.17 | 8.49 | 1.316× | 0.634 | 0.636 | 0.595 |
| `dit-S-fp32-256-b2` | [E](../../cases/dit-S-fp32-256-b2/baseline_eager.py) [C](../../cases/dit-S-fp32-256-b2/baseline_compiled.py) [R](../../cases/dit-S-fp32-256-b2/compiled_rewrite.py) | 16.86 | 13.25 | 10.77 | 1.230× | 0.695 | 0.678 | 0.680 |
| `dit-S-fp32-256-b4` | [E](../../cases/dit-S-fp32-256-b4/baseline_eager.py) [C](../../cases/dit-S-fp32-256-b4/baseline_compiled.py) [R](../../cases/dit-S-fp32-256-b4/compiled_rewrite.py) | 21.10 | 18.82 | 16.63 | 1.131× | 0.885 | 0.843 | 0.851 |
| `dit-S-fp32-256-b8` | [E](../../cases/dit-S-fp32-256-b8/baseline_eager.py) [C](../../cases/dit-S-fp32-256-b8/baseline_compiled.py) [R](../../cases/dit-S-fp32-256-b8/compiled_rewrite.py) | 32.91 | 29.86 | 27.11 | 1.101× | 1.242 | 1.160 | 1.178 |

## Final trainable-weight RMSE

Reference `64` · 7 updates per trajectory · 1 trajectory. Lower values indicate closer agreement with the [numerical reference](../../GUIDE.md#interpret-the-measurements).

| Case | Parameters | E | C | R |
|---|---:|---:|---:|---:|
| `dit-XL-bf16-256-b1` | 674,834,720 | 3.232277e-06 | 3.227911e-06 | 3.227497e-06 |
| `dit-XL-bf16-256-b2` | 674,834,720 | 4.819622e-06 | 4.817653e-06 | 4.819782e-06 |
| `dit-XL-bf16-256-b4` | 674,834,720 | 3.895641e-06 | 3.893369e-06 | 3.894958e-06 |
| `dit-XL-bf16-256-b8` | 674,834,720 | 2.855073e-06 | 2.856835e-06 | 2.858010e-06 |
| `dit-XL-fp32-256-b1` | 674,834,720 | 1.052059e-09 | 1.055756e-09 | 1.054430e-09 |
| `dit-XL-fp32-256-b2` | 674,834,720 | 1.033710e-09 | 1.033671e-09 | 1.033823e-09 |
| `dit-XL-fp32-256-b4` | 674,834,720 | 1.015193e-09 | 1.014287e-09 | 1.014656e-09 |
| `dit-XL-fp32-256-b8` | 674,834,720 | 1.048723e-09 | 1.048853e-09 | 1.049297e-09 |
| `dit-XL-bf16-512-b1` | 674,834,720 | 2.668078e-06 | 2.667767e-06 | 2.665627e-06 |
| `dit-XL-bf16-512-b2` | 674,834,720 | 2.713995e-06 | 2.712340e-06 | 2.713840e-06 |
| `dit-XL-fp32-512-b1` | 674,834,720 | 1.037597e-09 | 1.028759e-09 | 1.029403e-09 |
| `dit-XL-fp32-512-b2` | 674,834,720 | 1.005246e-09 | 1.016217e-09 | 1.016738e-09 |
| `dit-L-bf16-256-b1` | 457,840,672 | 3.555801e-06 | 3.551071e-06 | 3.563411e-06 |
| `dit-L-bf16-256-b2` | 457,840,672 | 2.220729e-06 | 2.217579e-06 | 2.221272e-06 |
| `dit-L-bf16-256-b4` | 457,840,672 | 1.937098e-06 | 1.933853e-06 | 1.936483e-06 |
| `dit-L-bf16-256-b8` | 457,840,672 | 2.765212e-06 | 2.764696e-06 | 2.766995e-06 |
| `dit-L-fp32-256-b1` | 457,840,672 | 1.126428e-09 | 1.116250e-09 | 1.119044e-09 |
| `dit-L-fp32-256-b2` | 457,840,672 | 1.072692e-09 | 1.072876e-09 | 1.073154e-09 |
| `dit-L-fp32-256-b4` | 457,840,672 | 1.058670e-09 | 1.058827e-09 | 1.059060e-09 |
| `dit-L-fp32-256-b8` | 457,840,672 | 1.065137e-09 | 1.064639e-09 | 1.065148e-09 |
| `dit-B-bf16-256-b1` | 130,315,808 | 1.479720e-06 | 1.477014e-06 | 1.482630e-06 |
| `dit-B-bf16-256-b2` | 130,315,808 | 2.195673e-06 | 2.194796e-06 | 2.193267e-06 |
| `dit-B-bf16-256-b4` | 130,315,808 | 1.640272e-06 | 1.637005e-06 | 1.642652e-06 |
| `dit-B-bf16-256-b8` | 130,315,808 | 1.419364e-06 | 1.420679e-06 | 1.415176e-06 |
| `dit-B-fp32-256-b1` | 130,315,808 | 1.589037e-09 | 1.582976e-09 | 1.583230e-09 |
| `dit-B-fp32-256-b2` | 130,315,808 | 1.243434e-09 | 1.243264e-09 | 1.243308e-09 |
| `dit-B-fp32-256-b4` | 130,315,808 | 1.218555e-09 | 1.218260e-09 | 1.218209e-09 |
| `dit-B-fp32-256-b8` | 130,315,808 | 1.220258e-09 | 1.220137e-09 | 1.222021e-09 |
| `dit-B-bf16-512-b1` | 130,315,808 | 1.895477e-06 | 1.893275e-06 | 1.894251e-06 |
| `dit-B-bf16-512-b2` | 130,315,808 | 1.596416e-06 | 1.596273e-06 | 1.594759e-06 |
| `dit-B-fp32-512-b1` | 130,315,808 | 1.492882e-09 | 1.487463e-09 | 1.488923e-09 |
| `dit-B-fp32-512-b2` | 130,315,808 | 1.226943e-09 | 1.226736e-09 | 1.226834e-09 |
| `dit-S-bf16-256-b1` | 32,865,056 | 9.560513e-07 | 9.506686e-07 | 9.573430e-07 |
| `dit-S-bf16-256-b2` | 32,865,056 | 1.927017e-06 | 1.925480e-06 | 1.925643e-06 |
| `dit-S-bf16-256-b4` | 32,865,056 | 7.924884e-07 | 7.864530e-07 | 7.851643e-07 |
| `dit-S-bf16-256-b8` | 32,865,056 | 1.380160e-06 | 1.381136e-06 | 1.380946e-06 |
| `dit-S-fp32-256-b1` | 32,865,056 | 1.750186e-09 | 2.574558e-09 | 1.690044e-09 |
| `dit-S-fp32-256-b2` | 32,865,056 | 1.566561e-09 | 1.567439e-09 | 1.567407e-09 |
| `dit-S-fp32-256-b4` | 32,865,056 | 1.545827e-09 | 1.545818e-09 | 1.545877e-09 |
| `dit-S-fp32-256-b8` | 32,865,056 | 1.540858e-09 | 1.540566e-09 | 1.540668e-09 |

## Validation

[Validation records](validation.json) link all 40 cases to their measurement records. There are 5 independent E/C/R program checks covering 5 cases. The table includes 40 matched C/R timings.

Across 560 paired updates, 0 matched byte for byte across all checked tensors. The state records report differences for weights, optimizer moments, predictions and loss.

To run an independent FP64 check after [extracting the Hub evidence](../../GUIDE.md#verify-a-checkout-offline), prepare the matching inputs, then run this command from the extracted workspace.

```bash
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 python -B experiments/dit_reference.py dit-XL-bf16-256-b2 runs/reference
```

[All models](../../README.md) · [Full precision](../../matrix.csv) · [Validation coverage](../../VALIDATION.md)
