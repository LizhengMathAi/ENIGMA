# Validation

## DiT

We checked all 40 configurations on RTX A6000 GPUs. Each used two input seeds and seven consecutive updates per seed. The compiled baseline (C) and rewrite (R) matched byte for byte in **0 of 560 updates** across the checked tensors. The [state measurements](results/dit-precision.csv) report which tensors differed and the size of the final differences. The FP64 columns below measure error against an independent reference for seed 2029, excluding alignment padding.

Compared with C, R had lower final weight RMSE in 11 configurations, higher RMSE in 29 and the same RMSE in 0. These counts describe one input sequence per configuration. They do not measure downstream accuracy.

The [ordinary timings](results/dit-main.csv) and [deterministic timings](results/dit-deterministic.csv) use separate protocols. The table uses ordinary timing. Peak memory is the maximum allocated across measured groups.

| Configuration | C ms | R ms | C / R | C GiB | R GiB | C vs FP64 RMSE | R vs FP64 RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| [dit-XL-bf16-256-b1](cases/dit-XL-bf16-256-b1/) | 79.16 | 56.85 | 1.392× | 12.63 | 11.70 | 3.227911e-06 | 3.227497e-06 |
| [dit-XL-bf16-256-b2](cases/dit-XL-bf16-256-b2/) | 84.76 | 54.40 | 1.558× | 12.62 | 12.04 | 4.817653e-06 | 4.819782e-06 |
| [dit-XL-bf16-256-b4](cases/dit-XL-bf16-256-b4/) | 106.93 | 88.96 | 1.202× | 12.69 | 12.63 | 3.893369e-06 | 3.894958e-06 |
| [dit-XL-bf16-256-b8](cases/dit-XL-bf16-256-b8/) | 144.09 | 137.90 | 1.045× | 13.89 | 13.87 | 2.856835e-06 | 2.858010e-06 |
| [dit-XL-fp32-256-b1](cases/dit-XL-fp32-256-b1/) | 108.43 | 91.35 | 1.187× | 12.60 | 10.68 | 1.055756e-09 | 1.054430e-09 |
| [dit-XL-fp32-256-b2](cases/dit-XL-fp32-256-b2/) | 152.12 | 132.81 | 1.145× | 12.60 | 11.23 | 1.033671e-09 | 1.033823e-09 |
| [dit-XL-fp32-256-b4](cases/dit-XL-fp32-256-b4/) | 239.48 | 218.29 | 1.097× | 12.72 | 12.36 | 1.014287e-09 | 1.014656e-09 |
| [dit-XL-fp32-256-b8](cases/dit-XL-fp32-256-b8/) | 401.87 | 400.06 | 1.005× | 14.61 | 14.66 | 1.048853e-09 | 1.049297e-09 |
| [dit-XL-bf16-512-b1](cases/dit-XL-bf16-512-b1/) | 112.34 | 93.93 | 1.196× | 12.70 | 12.63 | 2.667767e-06 | 2.665627e-06 |
| [dit-XL-bf16-512-b2](cases/dit-XL-bf16-512-b2/) | 154.30 | 146.39 | 1.054× | 13.90 | 13.87 | 2.712340e-06 | 2.713840e-06 |
| [dit-XL-fp32-512-b1](cases/dit-XL-fp32-512-b1/) | 297.77 | 278.18 | 1.070× | 12.73 | 12.36 | 1.028759e-09 | 1.029403e-09 |
| [dit-XL-fp32-512-b2](cases/dit-XL-fp32-512-b2/) | 514.47 | 513.74 | 1.001× | 14.61 | 14.66 | 1.016217e-09 | 1.016738e-09 |
| [dit-L-bf16-256-b1](cases/dit-L-bf16-256-b1/) | 54.63 | 38.80 | 1.408× | 8.56 | 7.95 | 3.551071e-06 | 3.563411e-06 |
| [dit-L-bf16-256-b2](cases/dit-L-bf16-256-b2/) | 60.09 | 45.93 | 1.308× | 8.57 | 8.20 | 2.217579e-06 | 2.221272e-06 |
| [dit-L-bf16-256-b4](cases/dit-L-bf16-256-b4/) | 74.46 | 62.20 | 1.197× | 8.65 | 8.66 | 1.933853e-06 | 1.936483e-06 |
| [dit-L-bf16-256-b8](cases/dit-L-bf16-256-b8/) | 102.26 | 96.54 | 1.059× | 9.61 | 9.62 | 2.764696e-06 | 2.766995e-06 |
| [dit-L-fp32-256-b1](cases/dit-L-fp32-256-b1/) | 75.80 | 62.28 | 1.217× | 8.55 | 7.30 | 1.116250e-09 | 1.119044e-09 |
| [dit-L-fp32-256-b2](cases/dit-L-fp32-256-b2/) | 108.38 | 91.79 | 1.181× | 8.55 | 7.72 | 1.072876e-09 | 1.073154e-09 |
| [dit-L-fp32-256-b4](cases/dit-L-fp32-256-b4/) | 170.06 | 152.60 | 1.114× | 8.84 | 8.59 | 1.058827e-09 | 1.059060e-09 |
| [dit-L-fp32-256-b8](cases/dit-L-fp32-256-b8/) | 290.01 | 283.10 | 1.024× | 10.28 | 10.32 | 1.064639e-09 | 1.065148e-09 |
| [dit-B-bf16-256-b1](cases/dit-B-bf16-256-b1/) | 19.31 | 13.01 | 1.485× | 2.46 | 2.30 | 1.477014e-06 | 1.482630e-06 |
| [dit-B-bf16-256-b2](cases/dit-B-bf16-256-b2/) | 19.34 | 15.12 | 1.279× | 2.47 | 2.40 | 2.194796e-06 | 2.193267e-06 |
| [dit-B-bf16-256-b4](cases/dit-B-bf16-256-b4/) | 23.60 | 20.01 | 1.179× | 2.59 | 2.58 | 1.637005e-06 | 1.642652e-06 |
| [dit-B-bf16-256-b8](cases/dit-B-bf16-256-b8/) | 31.69 | 30.77 | 1.030× | 2.94 | 2.95 | 1.420679e-06 | 1.415176e-06 |
| [dit-B-fp32-256-b1](cases/dit-B-fp32-256-b1/) | 23.09 | 20.14 | 1.146× | 2.45 | 2.13 | 1.582976e-09 | 1.583230e-09 |
| [dit-B-fp32-256-b2](cases/dit-B-fp32-256-b2/) | 33.11 | 29.01 | 1.142× | 2.46 | 2.31 | 1.243264e-09 | 1.243308e-09 |
| [dit-B-fp32-256-b4](cases/dit-B-fp32-256-b4/) | 50.96 | 46.06 | 1.106× | 2.62 | 2.63 | 1.218260e-09 | 1.218209e-09 |
| [dit-B-fp32-256-b8](cases/dit-B-fp32-256-b8/) | 85.63 | 82.38 | 1.039× | 3.26 | 3.30 | 1.220137e-09 | 1.222021e-09 |
| [dit-B-bf16-512-b1](cases/dit-B-bf16-512-b1/) | 25.31 | 21.66 | 1.169× | 2.59 | 2.58 | 1.893275e-06 | 1.894251e-06 |
| [dit-B-bf16-512-b2](cases/dit-B-bf16-512-b2/) | 34.10 | 32.74 | 1.042× | 2.95 | 2.95 | 1.596273e-06 | 1.594759e-06 |
| [dit-B-fp32-512-b1](cases/dit-B-fp32-512-b1/) | 63.62 | 59.03 | 1.078× | 2.62 | 2.63 | 1.487463e-09 | 1.488923e-09 |
| [dit-B-fp32-512-b2](cases/dit-B-fp32-512-b2/) | 109.96 | 106.54 | 1.032× | 3.26 | 3.30 | 1.226736e-09 | 1.226834e-09 |
| [dit-S-bf16-256-b1](cases/dit-S-bf16-256-b1/) | 11.89 | 7.00 | 1.697× | 0.64 | 0.61 | 9.506686e-07 | 9.573430e-07 |
| [dit-S-bf16-256-b2](cases/dit-S-bf16-256-b2/) | 10.99 | 7.28 | 1.509× | 0.66 | 0.67 | 1.925480e-06 | 1.925643e-06 |
| [dit-S-bf16-256-b4](cases/dit-S-bf16-256-b4/) | 12.47 | 7.98 | 1.563× | 0.75 | 0.76 | 7.864530e-07 | 7.851643e-07 |
| [dit-S-bf16-256-b8](cases/dit-S-bf16-256-b8/) | 12.54 | 11.25 | 1.115× | 0.94 | 0.96 | 1.381136e-06 | 1.380946e-06 |
| [dit-S-fp32-256-b1](cases/dit-S-fp32-256-b1/) | 11.17 | 8.49 | 1.316× | 0.64 | 0.60 | 2.574558e-09 | 1.690044e-09 |
| [dit-S-fp32-256-b2](cases/dit-S-fp32-256-b2/) | 13.25 | 10.77 | 1.230× | 0.68 | 0.68 | 1.567439e-09 | 1.567407e-09 |
| [dit-S-fp32-256-b4](cases/dit-S-fp32-256-b4/) | 18.82 | 16.63 | 1.131× | 0.84 | 0.85 | 1.545818e-09 | 1.545877e-09 |
| [dit-S-fp32-256-b8](cases/dit-S-fp32-256-b8/) | 29.86 | 27.11 | 1.101× | 1.16 | 1.18 | 1.540566e-09 | 1.540668e-09 |

## Independent program checks

We ran **99 isolated programs** across 4 RTX A6000 GPUs, covering 25 of 85 configurations and all 9 featured inputs. Each row represents three processes with finite recorded losses. All 255 entry points passed the command-line check.

The five DiT rows use the distributed programs with seeded random initialization. Their [receipts](results/quick-check.json) include the SHA-256 digest of each entry point. The quick checks use fewer repetitions than the timing protocol.

For the other models, 20 of 20 R runs with matching reference records reproduced every recorded field checked. Depending on the model, the fields cover optimizer state, weights or loss.

The native DINOv2 baselines have nondeterministic reductions. The largest observed absolute difference from the corresponding archived DINOv2 loss was 4.76837e-07. Native baseline weight digests varied across repeats. Exact agreement between C and R is reported separately and is not a requirement for mathematical equivalence.

## Coverage

The weights column compares the saved R and C digests. A dash indicates the run did not capture both. The final column gives the maximum absolute difference across the recorded scalar losses for those two executions. The [matrix](matrix.csv) separately reports final weight RMSE against the shared high-precision references.

| Case | Initialization | GPU | R vs C weights | Max abs. loss difference |
|---|---|---:|---|---:|
| [dinov2-mixed-1024](cases/dinov2-mixed-1024/) | official | 2/3 | different | 0 |
| [dinov2-mixed-1024](cases/dinov2-mixed-1024/) | random | 2 | different | 0 |
| [dinov2-mixed-2048](cases/dinov2-mixed-2048/) | official | 2 | different | 0 |
| [dinov2-mixed-2560](cases/dinov2-mixed-2560/) | official | 0 | different | 2.38419e-07 |
| [dinov2-strict-1536](cases/dinov2-strict-1536/) | official | 0 | different | 4.76837e-07 |
| [dinov2-strict-2048](cases/dinov2-strict-2048/) | official | 2 | different | 0 |
| [dinov2-strict-512](cases/dinov2-strict-512/) | official | 1 | different | 0 |
| [dinov2-strict-512](cases/dinov2-strict-512/) | random | 1 | different | 0 |
| [dit-B-fp32-512-b1](cases/dit-B-fp32-512-b1/) | random | 2 | different | 0 |
| [dit-L-bf16-256-b2](cases/dit-L-bf16-256-b2/) | random | 1 | different | 5.59092e-05 |
| [dit-S-bf16-256-b2](cases/dit-S-bf16-256-b2/) | random | 3 | different | 3.38554e-05 |
| [dit-S-fp32-256-b1](cases/dit-S-fp32-256-b1/) | random | 3 | different | 0 |
| [dit-XL-bf16-256-b2](cases/dit-XL-bf16-256-b2/) | random | 0 | different | 5.26905e-05 |
| [qwen3-full-A](cases/qwen3-full-A/) | official | 3 | equal | 0 |
| [qwen3-full-A](cases/qwen3-full-A/) | random | 3 | equal | 0 |
| [qwen3-full-L](cases/qwen3-full-L/) | official | 1/2/3 | equal | 0 |
| [qwen3-lora-M](cases/qwen3-lora-M/) | official | 1 | equal | 0 |
| [qwen3-lora-R](cases/qwen3-lora-R/) | official | 1 | equal | 0 |
| [qwen3-lora-R](cases/qwen3-lora-R/) | random | 1 | equal | 0 |
| [sam3-boxes](cases/sam3-boxes/) | official | 3 | equal | 0 |
| [sam3-boxes](cases/sam3-boxes/) | random | 3 | equal | 0 |
| [sam3-masks](cases/sam3-masks/) | official | 0 | equal | 0 |
| [sam3-masks](cases/sam3-masks/) | random | 0 | equal | 0 |
| [smolvla-b144](cases/smolvla-b144/) | official | 2 | equal | 0 |
| [smolvla-b16](cases/smolvla-b16/) | official | 2 | equal | 0 |
| [smolvla-b2](cases/smolvla-b2/) | official | 2 | equal | 0 |
| [smolvla-b2](cases/smolvla-b2/) | random | 2 | equal | 0 |
| [smolvla-b64](cases/smolvla-b64/) | official | 2 | equal | 0 |
| [smolvla-b80](cases/smolvla-b80/) | official | 3 | equal | 0 |
| [wan-17f-b1](cases/wan-17f-b1/) | official | 0 | — | 0 |
| [wan-17f-b1](cases/wan-17f-b1/) | random | 0 | — | 0 |
| [wan-49f-b1](cases/wan-49f-b1/) | official | 3 | — | 0 |
| [wan-49f-b2](cases/wan-49f-b2/) | official | 0 | equal | 0 |

## Checkpoint coverage

Sampled Qwen3, DINOv2, SAM 3, Wan and SmolVLA configurations used official weights. DiT used seeded random weights. The DiT XL/2 official-checkpoint path has not been validated on GPU.

## DINOv2 reference checks

We repeated four configurations with independently generated FP64 references. All four R results reproduced the recorded RMSE. DINOv2 E and C varied by up to 2.816 × 10⁻⁸ in absolute RMSE. See [the paired checks](results/reference-check.json).

| Configuration | E weight RMSE | C weight RMSE | R weight RMSE |
|---|---:|---:|---:|
| dino-1024/Strict | 2.009619e-07 | 2.609983e-07 | 4.446990e-07 |
| dino-1024/Mixed | 2.009619e-07 | 2.609983e-07 | 3.145457e-07 |
| dino-512/Strict | 1.011702e-07 | 6.669536e-08 | 1.670664e-07 |
| dino-512/Mixed | 1.011702e-07 | 6.669536e-08 | 1.751408e-07 |
