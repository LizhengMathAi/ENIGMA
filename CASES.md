# Training programs

Choose a configuration, then open E for the eager baseline, C for the compiled baseline or R for the compiled rewrite. Bold rows are the nine examples in Figure 17. A capacity failure leaves the corresponding speed ratio undefined. See the [matrix](matrix.csv) for absolute timings, memory, reference precision and trainable-weight errors.

## A · P1 · Qwen3-8B

| Case | Input | Batch | Programs | E / R | C / R |
|---|---|---:|---|---:|---:|
| [qwen3-full-A](cases/qwen3-full-A/) | 1,038 → 791 tokens per update | 16 | [E](cases/qwen3-full-A/baseline_eager.py) · [C](cases/qwen3-full-A/baseline_compiled.py) · [R](cases/qwen3-full-A/compiled_rewrite.py) | 1.050× | 1.087× |
| [qwen3-full-T](cases/qwen3-full-T/) | 795 → 795 tokens per update | 16 | [E](cases/qwen3-full-T/baseline_eager.py) · [C](cases/qwen3-full-T/baseline_compiled.py) · [R](cases/qwen3-full-T/compiled_rewrite.py) | 3.844× | 3.883× |
| [qwen3-full-B](cases/qwen3-full-B/) | 795 → 1,142 tokens per update | 16 | [E](cases/qwen3-full-B/baseline_eager.py) · [C](cases/qwen3-full-B/baseline_compiled.py) · [R](cases/qwen3-full-B/compiled_rewrite.py) | 3.272× | 3.290× |
| [qwen3-full-M](cases/qwen3-full-M/) | 13,058 → 18,677 tokens per update | 16 | [E](cases/qwen3-full-M/baseline_eager.py) · [C](cases/qwen3-full-M/baseline_compiled.py) · [R](cases/qwen3-full-M/compiled_rewrite.py) | 1.869× | 1.864× |
| **[qwen3-full-L](cases/qwen3-full-L/)** | 22,140 → 29,037 tokens per update | 16 | [E](cases/qwen3-full-L/baseline_eager.py) · [C](cases/qwen3-full-L/baseline_compiled.py) · [R](cases/qwen3-full-L/compiled_rewrite.py) | 1.942× | 1.968× |
| [qwen3-lora-R](cases/qwen3-lora-R/) | 699 → 699 tokens per update | 16 | [E](cases/qwen3-lora-R/baseline_eager.py) · [C](cases/qwen3-lora-R/baseline_compiled.py) · [R](cases/qwen3-lora-R/compiled_rewrite.py) | 5.325× | 5.345× |
| [qwen3-lora-A](cases/qwen3-lora-A/) | 1,038 → 791 tokens per update | 16 | [E](cases/qwen3-lora-A/baseline_eager.py) · [C](cases/qwen3-lora-A/baseline_compiled.py) · [R](cases/qwen3-lora-A/compiled_rewrite.py) | 1.453× | 1.398× |
| [qwen3-lora-T](cases/qwen3-lora-T/) | 795 → 795 tokens per update | 16 | [E](cases/qwen3-lora-T/baseline_eager.py) · [C](cases/qwen3-lora-T/baseline_compiled.py) · [R](cases/qwen3-lora-T/compiled_rewrite.py) | 5.003× | 5.192× |
| [qwen3-lora-B](cases/qwen3-lora-B/) | 795 → 1,142 tokens per update | 16 | [E](cases/qwen3-lora-B/baseline_eager.py) · [C](cases/qwen3-lora-B/baseline_compiled.py) · [R](cases/qwen3-lora-B/compiled_rewrite.py) | 1.417× | 1.451× |
| [qwen3-lora-D](cases/qwen3-lora-D/) | 2,477 → 2,477 tokens per update | 16 | [E](cases/qwen3-lora-D/baseline_eager.py) · [C](cases/qwen3-lora-D/baseline_compiled.py) · [R](cases/qwen3-lora-D/compiled_rewrite.py) | 3.278× | 3.374× |
| **[qwen3-lora-M](cases/qwen3-lora-M/)** | 13,058 → 18,677 tokens per update | 16 | [E](cases/qwen3-lora-M/baseline_eager.py) · [C](cases/qwen3-lora-M/baseline_compiled.py) · [R](cases/qwen3-lora-M/compiled_rewrite.py) | 1.315× | 1.298× |

## B · P3 · DINOv2-B/14

| Case | Input | Batch | Programs | E / R | C / R |
|---|---|---:|---|---:|---:|
| [dinov2-strict-512](cases/dinov2-strict-512/) | 512² | 2 | [E](cases/dinov2-strict-512/baseline_eager.py) · [C](cases/dinov2-strict-512/baseline_compiled.py) · [R](cases/dinov2-strict-512/compiled_rewrite.py) | 2.195× | 2.151× |
| [dinov2-strict-1024](cases/dinov2-strict-1024/) | 1024² | 2 | [E](cases/dinov2-strict-1024/baseline_eager.py) · [C](cases/dinov2-strict-1024/baseline_compiled.py) · [R](cases/dinov2-strict-1024/compiled_rewrite.py) | 1.559× | 1.534× |
| [dinov2-strict-1536](cases/dinov2-strict-1536/) | 1536² | 2 | [E](cases/dinov2-strict-1536/baseline_eager.py) · [C](cases/dinov2-strict-1536/baseline_compiled.py) · [R](cases/dinov2-strict-1536/compiled_rewrite.py) | 2.206× | 2.203× |
| **[dinov2-strict-2048](cases/dinov2-strict-2048/)** | 2048² | 2 | [E](cases/dinov2-strict-2048/baseline_eager.py) · [C](cases/dinov2-strict-2048/baseline_compiled.py) · [R](cases/dinov2-strict-2048/compiled_rewrite.py) | 2.273× | 2.235× |
| [dinov2-strict-2560](cases/dinov2-strict-2560/) | 2560² | 2 | [E](cases/dinov2-strict-2560/baseline_eager.py) · [C](cases/dinov2-strict-2560/baseline_compiled.py) · [R](cases/dinov2-strict-2560/compiled_rewrite.py) | 2.266× | 2.269× |
| [dinov2-mixed-512](cases/dinov2-mixed-512/) | 512² | 2 | [E](cases/dinov2-mixed-512/baseline_eager.py) · [C](cases/dinov2-mixed-512/baseline_compiled.py) · [R](cases/dinov2-mixed-512/compiled_rewrite.py) | 2.847× | 2.791× |
| [dinov2-mixed-1024](cases/dinov2-mixed-1024/) | 1024² | 2 | [E](cases/dinov2-mixed-1024/baseline_eager.py) · [C](cases/dinov2-mixed-1024/baseline_compiled.py) · [R](cases/dinov2-mixed-1024/compiled_rewrite.py) | 3.090× | 3.041× |
| [dinov2-mixed-1536](cases/dinov2-mixed-1536/) | 1536² | 2 | [E](cases/dinov2-mixed-1536/baseline_eager.py) · [C](cases/dinov2-mixed-1536/baseline_compiled.py) · [R](cases/dinov2-mixed-1536/compiled_rewrite.py) | 3.910× | 3.905× |
| **[dinov2-mixed-2048](cases/dinov2-mixed-2048/)** | 2048² | 2 | [E](cases/dinov2-mixed-2048/baseline_eager.py) · [C](cases/dinov2-mixed-2048/baseline_compiled.py) · [R](cases/dinov2-mixed-2048/compiled_rewrite.py) | 4.350× | 4.279× |
| [dinov2-mixed-2560](cases/dinov2-mixed-2560/) | 2560² | 2 | [E](cases/dinov2-mixed-2560/baseline_eager.py) · [C](cases/dinov2-mixed-2560/baseline_compiled.py) · [R](cases/dinov2-mixed-2560/compiled_rewrite.py) | 4.712× | 4.719× |

## C · P4 · SAM 3

| Case | Input | Batch | Programs | E / R | C / R |
|---|---|---:|---|---:|---:|
| **[sam3-masks](cases/sam3-masks/)** | 1008², two prompts | 1 | [E](cases/sam3-masks/baseline_eager.py) · [C](cases/sam3-masks/baseline_compiled.py) · [R](cases/sam3-masks/compiled_rewrite.py) | 2.018× | 1.896× |
| **[sam3-boxes](cases/sam3-boxes/)** | 1008² | 1 | [E](cases/sam3-boxes/baseline_eager.py) · [C](cases/sam3-boxes/baseline_compiled.py) · [R](cases/sam3-boxes/compiled_rewrite.py) | 1.632× | 1.595× |

## D · P0 · Wan2.1-1.3B

| Case | Input | Batch | Programs | E / R | C / R |
|---|---|---:|---|---:|---:|
| [wan-17f-b1](cases/wan-17f-b1/) | 17 × 480 × 832 | 1 | [E](cases/wan-17f-b1/baseline_eager.py) · [C](cases/wan-17f-b1/baseline_compiled.py) · [R](cases/wan-17f-b1/compiled_rewrite.py) | 1.472× | 1.072× |
| [wan-33f-b1](cases/wan-33f-b1/) | 33 × 480 × 832 | 1 | [E](cases/wan-33f-b1/baseline_eager.py) · [C](cases/wan-33f-b1/baseline_compiled.py) · [R](cases/wan-33f-b1/compiled_rewrite.py) | 1.410× | 1.108× |
| [wan-49f-b1](cases/wan-49f-b1/) | 49 × 480 × 832 | 1 | [E](cases/wan-49f-b1/baseline_eager.py) · [C](cases/wan-49f-b1/baseline_compiled.py) · [R](cases/wan-49f-b1/compiled_rewrite.py) | 1.728× | 1.488× |
| **[wan-49f-b2](cases/wan-49f-b2/)** | 49 × 480 × 832 | 2 | [E](cases/wan-49f-b2/baseline_eager.py) · [C](cases/wan-49f-b2/baseline_compiled.py) · [R](cases/wan-49f-b2/compiled_rewrite.py) | 1.953× | 1.619× |
| [wan-49f-b4](cases/wan-49f-b4/) | 49 × 480 × 832 | 4 | [E](cases/wan-49f-b4/baseline_eager.py) · [C](cases/wan-49f-b4/baseline_compiled.py) · [R](cases/wan-49f-b4/compiled_rewrite.py) | 2.011× | 1.681× |
| [wan-49f-b7](cases/wan-49f-b7/) | 49 × 480 × 832 | 7 | [E](cases/wan-49f-b7/baseline_eager.py) · [C](cases/wan-49f-b7/baseline_compiled.py) · [R](cases/wan-49f-b7/compiled_rewrite.py) | 1.730× | 1.418× |
| [wan-49f-b8](cases/wan-49f-b8/) | 49 × 480 × 832 | 8 | [E](cases/wan-49f-b8/baseline_eager.py) · [C](cases/wan-49f-b8/baseline_compiled.py) · [R](cases/wan-49f-b8/compiled_rewrite.py) | 2.065× | 1.718× |
| [wan-49f-b10](cases/wan-49f-b10/) | 49 × 480 × 832 | 10 | [E](cases/wan-49f-b10/baseline_eager.py) · [C](cases/wan-49f-b10/baseline_compiled.py) · [R](cases/wan-49f-b10/compiled_rewrite.py) | OOM | 1.438× |
| [wan-49f-b12](cases/wan-49f-b12/) | 49 × 480 × 832 | 12 | [E](cases/wan-49f-b12/baseline_eager.py) · [C](cases/wan-49f-b12/baseline_compiled.py) · [R](cases/wan-49f-b12/compiled_rewrite.py) | OOM | OOM |
| [wan-49f-b17](cases/wan-49f-b17/) | 49 × 480 × 832 | 17 | [E](cases/wan-49f-b17/baseline_eager.py) · [C](cases/wan-49f-b17/baseline_compiled.py) · [R](cases/wan-49f-b17/compiled_rewrite.py) | OOM | OOM |

## E · P2 · SmolVLA

| Case | Input | Batch | Programs | E / R | C / R |
|---|---|---:|---|---:|---:|
| [smolvla-b1](cases/smolvla-b1/) | 3 × 256² → 512² | 1 | [E](cases/smolvla-b1/baseline_eager.py) · [C](cases/smolvla-b1/baseline_compiled.py) · [R](cases/smolvla-b1/compiled_rewrite.py) | 2.828× | 2.738× |
| [smolvla-b2](cases/smolvla-b2/) | 3 × 256² → 512² | 2 | [E](cases/smolvla-b2/baseline_eager.py) · [C](cases/smolvla-b2/baseline_compiled.py) · [R](cases/smolvla-b2/compiled_rewrite.py) | 2.051× | 2.057× |
| [smolvla-b4](cases/smolvla-b4/) | 3 × 256² → 512² | 4 | [E](cases/smolvla-b4/baseline_eager.py) · [C](cases/smolvla-b4/baseline_compiled.py) · [R](cases/smolvla-b4/compiled_rewrite.py) | 1.538× | 1.474× |
| [smolvla-b8](cases/smolvla-b8/) | 3 × 256² → 512² | 8 | [E](cases/smolvla-b8/baseline_eager.py) · [C](cases/smolvla-b8/baseline_compiled.py) · [R](cases/smolvla-b8/compiled_rewrite.py) | 1.125× | 1.084× |
| [smolvla-b16](cases/smolvla-b16/) | 3 × 256² → 512² | 16 | [E](cases/smolvla-b16/baseline_eager.py) · [C](cases/smolvla-b16/baseline_compiled.py) · [R](cases/smolvla-b16/compiled_rewrite.py) | 1.424× | 1.349× |
| [smolvla-b32](cases/smolvla-b32/) | 3 × 256² → 512² | 32 | [E](cases/smolvla-b32/baseline_eager.py) · [C](cases/smolvla-b32/baseline_compiled.py) · [R](cases/smolvla-b32/compiled_rewrite.py) | 1.560× | 1.454× |
| [smolvla-b48](cases/smolvla-b48/) | 3 × 256² → 512² | 48 | [E](cases/smolvla-b48/baseline_eager.py) · [C](cases/smolvla-b48/baseline_compiled.py) · [R](cases/smolvla-b48/compiled_rewrite.py) | 1.576× | 1.478× |
| [smolvla-b64](cases/smolvla-b64/) | 3 × 256² → 512² | 64 | [E](cases/smolvla-b64/baseline_eager.py) · [C](cases/smolvla-b64/baseline_compiled.py) · [R](cases/smolvla-b64/compiled_rewrite.py) | 1.945× | 1.800× |
| [smolvla-b80](cases/smolvla-b80/) | 3 × 256² → 512² | 80 | [E](cases/smolvla-b80/baseline_eager.py) · [C](cases/smolvla-b80/baseline_compiled.py) · [R](cases/smolvla-b80/compiled_rewrite.py) | 1.600× | 1.492× |
| [smolvla-b96](cases/smolvla-b96/) | 3 × 256² → 512² | 96 | [E](cases/smolvla-b96/baseline_eager.py) · [C](cases/smolvla-b96/baseline_compiled.py) · [R](cases/smolvla-b96/compiled_rewrite.py) | 1.948× | 1.800× |
| [smolvla-b128](cases/smolvla-b128/) | 3 × 256² → 512² | 128 | [E](cases/smolvla-b128/baseline_eager.py) · [C](cases/smolvla-b128/baseline_compiled.py) · [R](cases/smolvla-b128/compiled_rewrite.py) | 1.959× | 1.804× |
| **[smolvla-b144](cases/smolvla-b144/)** | 3 × 256² → 512² | 144 | [E](cases/smolvla-b144/baseline_eager.py) · [C](cases/smolvla-b144/baseline_compiled.py) · [R](cases/smolvla-b144/compiled_rewrite.py) | 1.946× | 1.789× |

## F · P5 · DiT

| Case | Input | Batch | Programs | E / R | C / R |
|---|---|---:|---|---:|---:|
| [dit-XL-bf16-256-b1](cases/dit-XL-bf16-256-b1/) | 256² | 1 | [E](cases/dit-XL-bf16-256-b1/baseline_eager.py) · [C](cases/dit-XL-bf16-256-b1/baseline_compiled.py) · [R](cases/dit-XL-bf16-256-b1/compiled_rewrite.py) | 1.476× | 1.364× |
| **[dit-XL-bf16-256-b2](cases/dit-XL-bf16-256-b2/)** | 256² | 2 | [E](cases/dit-XL-bf16-256-b2/baseline_eager.py) · [C](cases/dit-XL-bf16-256-b2/baseline_compiled.py) · [R](cases/dit-XL-bf16-256-b2/compiled_rewrite.py) | 1.746× | 1.580× |
| [dit-XL-bf16-256-b4](cases/dit-XL-bf16-256-b4/) | 256² | 4 | [E](cases/dit-XL-bf16-256-b4/baseline_eager.py) · [C](cases/dit-XL-bf16-256-b4/baseline_compiled.py) · [R](cases/dit-XL-bf16-256-b4/compiled_rewrite.py) | 1.345× | 1.193× |
| [dit-XL-bf16-256-b8](cases/dit-XL-bf16-256-b8/) | 256² | 8 | [E](cases/dit-XL-bf16-256-b8/baseline_eager.py) · [C](cases/dit-XL-bf16-256-b8/baseline_compiled.py) · [R](cases/dit-XL-bf16-256-b8/compiled_rewrite.py) | 1.226× | 1.039× |
| [dit-XL-fp32-256-b1](cases/dit-XL-fp32-256-b1/) | 256² | 1 | [E](cases/dit-XL-fp32-256-b1/baseline_eager.py) · [C](cases/dit-XL-fp32-256-b1/baseline_compiled.py) · [R](cases/dit-XL-fp32-256-b1/compiled_rewrite.py) | 1.226× | 1.180× |
| [dit-XL-fp32-256-b2](cases/dit-XL-fp32-256-b2/) | 256² | 2 | [E](cases/dit-XL-fp32-256-b2/baseline_eager.py) · [C](cases/dit-XL-fp32-256-b2/baseline_compiled.py) · [R](cases/dit-XL-fp32-256-b2/compiled_rewrite.py) | 1.175× | 1.137× |
| [dit-XL-fp32-256-b4](cases/dit-XL-fp32-256-b4/) | 256² | 4 | [E](cases/dit-XL-fp32-256-b4/baseline_eager.py) · [C](cases/dit-XL-fp32-256-b4/baseline_compiled.py) · [R](cases/dit-XL-fp32-256-b4/compiled_rewrite.py) | 1.153× | 1.100× |
| [dit-XL-fp32-256-b8](cases/dit-XL-fp32-256-b8/) | 256² | 8 | [E](cases/dit-XL-fp32-256-b8/baseline_eager.py) · [C](cases/dit-XL-fp32-256-b8/baseline_compiled.py) · [R](cases/dit-XL-fp32-256-b8/compiled_rewrite.py) | 1.055× | 1.007× |
| [dit-XL-bf16-512-b1](cases/dit-XL-bf16-512-b1/) | 512² | 1 | [E](cases/dit-XL-bf16-512-b1/baseline_eager.py) · [C](cases/dit-XL-bf16-512-b1/baseline_compiled.py) · [R](cases/dit-XL-bf16-512-b1/compiled_rewrite.py) | 1.340× | 1.191× |
| [dit-XL-bf16-512-b2](cases/dit-XL-bf16-512-b2/) | 512² | 2 | [E](cases/dit-XL-bf16-512-b2/baseline_eager.py) · [C](cases/dit-XL-bf16-512-b2/baseline_compiled.py) · [R](cases/dit-XL-bf16-512-b2/compiled_rewrite.py) | 1.236× | 1.056× |
| [dit-XL-fp32-512-b1](cases/dit-XL-fp32-512-b1/) | 512² | 1 | [E](cases/dit-XL-fp32-512-b1/baseline_eager.py) · [C](cases/dit-XL-fp32-512-b1/baseline_compiled.py) · [R](cases/dit-XL-fp32-512-b1/compiled_rewrite.py) | 1.112× | 1.076× |
| [dit-XL-fp32-512-b2](cases/dit-XL-fp32-512-b2/) | 512² | 2 | [E](cases/dit-XL-fp32-512-b2/baseline_eager.py) · [C](cases/dit-XL-fp32-512-b2/baseline_compiled.py) · [R](cases/dit-XL-fp32-512-b2/compiled_rewrite.py) | 1.046× | 1.005× |
| [dit-L-bf16-256-b1](cases/dit-L-bf16-256-b1/) | 256² | 1 | [E](cases/dit-L-bf16-256-b1/baseline_eager.py) · [C](cases/dit-L-bf16-256-b1/baseline_compiled.py) · [R](cases/dit-L-bf16-256-b1/compiled_rewrite.py) | 1.534× | 1.373× |
| [dit-L-bf16-256-b2](cases/dit-L-bf16-256-b2/) | 256² | 2 | [E](cases/dit-L-bf16-256-b2/baseline_eager.py) · [C](cases/dit-L-bf16-256-b2/baseline_compiled.py) · [R](cases/dit-L-bf16-256-b2/compiled_rewrite.py) | 1.469× | 1.304× |
| [dit-L-bf16-256-b4](cases/dit-L-bf16-256-b4/) | 256² | 4 | [E](cases/dit-L-bf16-256-b4/baseline_eager.py) · [C](cases/dit-L-bf16-256-b4/baseline_compiled.py) · [R](cases/dit-L-bf16-256-b4/compiled_rewrite.py) | 1.370× | 1.192× |
| [dit-L-bf16-256-b8](cases/dit-L-bf16-256-b8/) | 256² | 8 | [E](cases/dit-L-bf16-256-b8/baseline_eager.py) · [C](cases/dit-L-bf16-256-b8/baseline_compiled.py) · [R](cases/dit-L-bf16-256-b8/compiled_rewrite.py) | 1.265× | 1.055× |
| [dit-L-fp32-256-b1](cases/dit-L-fp32-256-b1/) | 256² | 1 | [E](cases/dit-L-fp32-256-b1/baseline_eager.py) · [C](cases/dit-L-fp32-256-b1/baseline_compiled.py) · [R](cases/dit-L-fp32-256-b1/compiled_rewrite.py) | 1.241× | 1.194× |
| [dit-L-fp32-256-b2](cases/dit-L-fp32-256-b2/) | 256² | 2 | [E](cases/dit-L-fp32-256-b2/baseline_eager.py) · [C](cases/dit-L-fp32-256-b2/baseline_compiled.py) · [R](cases/dit-L-fp32-256-b2/compiled_rewrite.py) | 1.220× | 1.171× |
| [dit-L-fp32-256-b4](cases/dit-L-fp32-256-b4/) | 256² | 4 | [E](cases/dit-L-fp32-256-b4/baseline_eager.py) · [C](cases/dit-L-fp32-256-b4/baseline_compiled.py) · [R](cases/dit-L-fp32-256-b4/compiled_rewrite.py) | 1.170× | 1.117× |
| [dit-L-fp32-256-b8](cases/dit-L-fp32-256-b8/) | 256² | 8 | [E](cases/dit-L-fp32-256-b8/baseline_eager.py) · [C](cases/dit-L-fp32-256-b8/baseline_compiled.py) · [R](cases/dit-L-fp32-256-b8/compiled_rewrite.py) | 1.079× | 1.024× |
| [dit-B-bf16-256-b1](cases/dit-B-bf16-256-b1/) | 256² | 1 | [E](cases/dit-B-bf16-256-b1/baseline_eager.py) · [C](cases/dit-B-bf16-256-b1/baseline_compiled.py) · [R](cases/dit-B-bf16-256-b1/compiled_rewrite.py) | 1.682× | 1.412× |
| [dit-B-bf16-256-b2](cases/dit-B-bf16-256-b2/) | 256² | 2 | [E](cases/dit-B-bf16-256-b2/baseline_eager.py) · [C](cases/dit-B-bf16-256-b2/baseline_compiled.py) · [R](cases/dit-B-bf16-256-b2/compiled_rewrite.py) | 1.489× | 1.359× |
| [dit-B-bf16-256-b4](cases/dit-B-bf16-256-b4/) | 256² | 4 | [E](cases/dit-B-bf16-256-b4/baseline_eager.py) · [C](cases/dit-B-bf16-256-b4/baseline_compiled.py) · [R](cases/dit-B-bf16-256-b4/compiled_rewrite.py) | 1.397× | 1.164× |
| [dit-B-bf16-256-b8](cases/dit-B-bf16-256-b8/) | 256² | 8 | [E](cases/dit-B-bf16-256-b8/baseline_eager.py) · [C](cases/dit-B-bf16-256-b8/baseline_compiled.py) · [R](cases/dit-B-bf16-256-b8/compiled_rewrite.py) | 1.292× | 1.019× |
| [dit-B-fp32-256-b1](cases/dit-B-fp32-256-b1/) | 256² | 1 | [E](cases/dit-B-fp32-256-b1/baseline_eager.py) · [C](cases/dit-B-fp32-256-b1/baseline_compiled.py) · [R](cases/dit-B-fp32-256-b1/compiled_rewrite.py) | 1.254× | 1.144× |
| [dit-B-fp32-256-b2](cases/dit-B-fp32-256-b2/) | 256² | 2 | [E](cases/dit-B-fp32-256-b2/baseline_eager.py) · [C](cases/dit-B-fp32-256-b2/baseline_compiled.py) · [R](cases/dit-B-fp32-256-b2/compiled_rewrite.py) | 1.212× | 1.136× |
| [dit-B-fp32-256-b4](cases/dit-B-fp32-256-b4/) | 256² | 4 | [E](cases/dit-B-fp32-256-b4/baseline_eager.py) · [C](cases/dit-B-fp32-256-b4/baseline_compiled.py) · [R](cases/dit-B-fp32-256-b4/compiled_rewrite.py) | 1.166× | 1.105× |
| [dit-B-fp32-256-b8](cases/dit-B-fp32-256-b8/) | 256² | 8 | [E](cases/dit-B-fp32-256-b8/baseline_eager.py) · [C](cases/dit-B-fp32-256-b8/baseline_compiled.py) · [R](cases/dit-B-fp32-256-b8/compiled_rewrite.py) | 1.115× | 1.038× |
| [dit-B-bf16-512-b1](cases/dit-B-bf16-512-b1/) | 512² | 1 | [E](cases/dit-B-bf16-512-b1/baseline_eager.py) · [C](cases/dit-B-bf16-512-b1/baseline_compiled.py) · [R](cases/dit-B-bf16-512-b1/compiled_rewrite.py) | 1.401× | 1.173× |
| [dit-B-bf16-512-b2](cases/dit-B-bf16-512-b2/) | 512² | 2 | [E](cases/dit-B-bf16-512-b2/baseline_eager.py) · [C](cases/dit-B-bf16-512-b2/baseline_compiled.py) · [R](cases/dit-B-bf16-512-b2/compiled_rewrite.py) | 1.290× | 1.040× |
| [dit-B-fp32-512-b1](cases/dit-B-fp32-512-b1/) | 512² | 1 | [E](cases/dit-B-fp32-512-b1/baseline_eager.py) · [C](cases/dit-B-fp32-512-b1/baseline_compiled.py) · [R](cases/dit-B-fp32-512-b1/compiled_rewrite.py) | 1.124× | 1.071× |
| [dit-B-fp32-512-b2](cases/dit-B-fp32-512-b2/) | 512² | 2 | [E](cases/dit-B-fp32-512-b2/baseline_eager.py) · [C](cases/dit-B-fp32-512-b2/baseline_compiled.py) · [R](cases/dit-B-fp32-512-b2/compiled_rewrite.py) | 1.091× | 1.035× |
| [dit-S-bf16-256-b1](cases/dit-S-bf16-256-b1/) | 256² | 1 | [E](cases/dit-S-bf16-256-b1/baseline_eager.py) · [C](cases/dit-S-bf16-256-b1/baseline_compiled.py) · [R](cases/dit-S-bf16-256-b1/compiled_rewrite.py) | 2.459× | 1.470× |
| [dit-S-bf16-256-b2](cases/dit-S-bf16-256-b2/) | 256² | 2 | [E](cases/dit-S-bf16-256-b2/baseline_eager.py) · [C](cases/dit-S-bf16-256-b2/baseline_compiled.py) · [R](cases/dit-S-bf16-256-b2/compiled_rewrite.py) | 2.134× | 1.647× |
| [dit-S-bf16-256-b4](cases/dit-S-bf16-256-b4/) | 256² | 4 | [E](cases/dit-S-bf16-256-b4/baseline_eager.py) · [C](cases/dit-S-bf16-256-b4/baseline_compiled.py) · [R](cases/dit-S-bf16-256-b4/compiled_rewrite.py) | 1.995× | 1.713× |
| [dit-S-bf16-256-b8](cases/dit-S-bf16-256-b8/) | 256² | 8 | [E](cases/dit-S-bf16-256-b8/baseline_eager.py) · [C](cases/dit-S-bf16-256-b8/baseline_compiled.py) · [R](cases/dit-S-bf16-256-b8/compiled_rewrite.py) | 1.536× | 1.100× |
| [dit-S-fp32-256-b1](cases/dit-S-fp32-256-b1/) | 256² | 1 | [E](cases/dit-S-fp32-256-b1/baseline_eager.py) · [C](cases/dit-S-fp32-256-b1/baseline_compiled.py) · [R](cases/dit-S-fp32-256-b1/compiled_rewrite.py) | 2.046× | 1.331× |
| [dit-S-fp32-256-b2](cases/dit-S-fp32-256-b2/) | 256² | 2 | [E](cases/dit-S-fp32-256-b2/baseline_eager.py) · [C](cases/dit-S-fp32-256-b2/baseline_compiled.py) · [R](cases/dit-S-fp32-256-b2/compiled_rewrite.py) | 1.566× | 1.161× |
| [dit-S-fp32-256-b4](cases/dit-S-fp32-256-b4/) | 256² | 4 | [E](cases/dit-S-fp32-256-b4/baseline_eager.py) · [C](cases/dit-S-fp32-256-b4/baseline_compiled.py) · [R](cases/dit-S-fp32-256-b4/compiled_rewrite.py) | 1.276× | 1.137× |
| [dit-S-fp32-256-b8](cases/dit-S-fp32-256-b8/) | 256² | 8 | [E](cases/dit-S-fp32-256-b8/baseline_eager.py) · [C](cases/dit-S-fp32-256-b8/baseline_compiled.py) · [R](cases/dit-S-fp32-256-b8/compiled_rewrite.py) | 1.225× | 1.105× |

