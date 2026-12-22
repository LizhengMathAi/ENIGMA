# Quick reproduction checks

The receipts below cover the original release. For the revised DiT paths see [normal execution](results/dit-main.csv) and [deterministic execution](results/dit-deterministic.csv). The previous and revised rewrites matched in 560 of 560 deterministic updates. The compiled baseline differed from both rewrites.

Executed **108 isolated runs** on 4 RTX A6000 cards. These cover 25 of 85 configurations including 9 of the nine featured inputs. Multiple initializations of the same case count separately. Every row below has three completed programs with finite recorded losses. The full inventory and CLI checks cover all 255 source files.

The rewrite reproduced the compared archival fields in **26 of 26** runs with corresponding historical evidence. Depending on the model, this check uses state digests, weight digests or only recorded loss. The comparison is against the same mode and initial values. See [the receipts](results/quick-check.json) for the fields actually compared.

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
| [dit-B-fp32-512-b1](cases/dit-B-fp32-512-b1/) | random | 1 | different | 0 |
| [dit-L-bf16-256-b2](cases/dit-L-bf16-256-b2/) | random | 1 | different | 5.59092e-05 |
| [dit-S-bf16-256-b2](cases/dit-S-bf16-256-b2/) | local state dictionary | 1 | different | 3.38554e-05 |
| [dit-S-bf16-256-b2](cases/dit-S-bf16-256-b2/) | official requested → random | 0 | different | 3.38554e-05 |
| [dit-S-bf16-256-b2](cases/dit-S-bf16-256-b2/) | random | 0 | different | 3.38554e-05 |
| [dit-S-fp32-256-b1](cases/dit-S-fp32-256-b1/) | local state dictionary | 0 | different | 0 |
| [dit-S-fp32-256-b1](cases/dit-S-fp32-256-b1/) | random | 0 | different | 0 |
| [dit-XL-bf16-256-b2](cases/dit-XL-bf16-256-b2/) | random | 3 | different | 5.26905e-05 |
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

Official weights were used on sampled Qwen3, DINOv2, SAM 3, Wan and SmolVLA configurations. The DiT measurements in the paper use seeded random weights. For DiT-S/2 a local state dictionary saved from the original initializer reproduced initial weights, updated weights and both moments for each execution path. Both upstream XL/2 checkpoint indices were checked for all 292 tensor names, shapes and dtypes. Complete XL/2 weight downloads timed out, so the XL/2 official-weight GPU path remains unverified.

These runs check launchability and short-step behavior. They do not replace the original warm measurements. See the [protocol](GUIDE.md) for the differing audit and warmup schedules.

## New high-precision checks

Recomputed the following five configurations on GPU with independently generated FP64 references and the original input sequence. All five R values reproduced the archived RMSE. DiT also reproduced the E and C results. DINOv2 E and C varied by up to 2.816 × 10⁻⁸ in absolute RMSE across these checks. These values quantify the deviation from a high-precision reference. They do not establish an accuracy advantage for every rewrite. See [both sets of numbers](results/reference-check.json).

| Configuration | E weight RMSE | C weight RMSE | R weight RMSE |
|---|---:|---:|---:|
| dit-S-bf16-256-2 | 1.927017e-06 | 1.925480e-06 | 1.925643e-06 |
| dino-1024/Strict | 2.009619e-07 | 2.609983e-07 | 4.446990e-07 |
| dino-1024/Mixed | 2.009619e-07 | 2.609983e-07 | 3.145457e-07 |
| dino-512/Strict | 1.011702e-07 | 6.669536e-08 | 1.670664e-07 |
| dino-512/Mixed | 1.011702e-07 | 6.669536e-08 | 1.751408e-07 |
