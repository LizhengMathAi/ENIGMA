---
tags:
  - training
  - pytorch
  - triton
  - benchmarking
---
# ENIGMA

**E**quivalent but **N**on-**I**somorphic Computational **G**raphs for **M**odel Training **A**cceleration

Measure one training update on a single NVIDIA RTX A6000. Each model page includes the environment, a runnable example, the measured configurations and the numerical checks. The three programs for each configuration run independently on the same preprocessed inputs.

[GitHub](https://github.com/LizhengMathAi/ENIGMA) · [Hugging Face](https://huggingface.co/UniversalAlgorithmic/ENIGMA) · [Setup](GUIDE.md) · [Validation](VALIDATION.md) · [All measurements](matrix.csv)

## Featured results

**E** runs the eager baseline, **C** compiles the baseline and **R** compiles the rewritten update. Speedup is C time divided by R time. Peak memory measures GPU allocations during the timed window.

| Model | Update | Input | Batch | E → C → R (ms) | Speedup | E → C → R (GiB) |
|---|---|---|---:|---:|---:|---:|
| [Qwen3-8B](results/qwen3-8b/README.md) | Full B | 795 → 1,142 tokens per update | 16 | 4,778.80 → 4,806.01 → 1,460.65 | **3.290×** | 42.298 → 42.298 → 44.531 |
| [Qwen3-8B](results/qwen3-8b/README.md) | Full L | 22,140 → 29,037 tokens per update | 16 | 31,477.63 → 31,898.99 → 16,207.31 | **1.968×** | 45.213 → 45.213 → 45.738 |
| [Qwen3-8B](results/qwen3-8b/README.md) | LoRA R (warm replay) | 699 → 699 tokens per update | 16 | 7,242.68 → 7,270.76 → 1,360.22 | **5.345×** | 15.776 → 15.749 → 15.798 |
| [DINOv2-B/14](results/dinov2/README.md) | Head strict | 2048² | 2 | 5,699.96 → 5,606.97 → 2,508.17 | **2.235×** | 14.823 → 14.823 → 2.492 |
| [DINOv2-B/14](results/dinov2/README.md) | Head mixed | 2048² | 2 | 5,699.96 → 5,606.97 → 1,310.42 | **4.279×** | 14.823 → 14.823 → 2.121 |
| [SAM 3](results/sam3/README.md) | Full masks | 1008², two prompts | 1 | 1,073.49 → 1,008.31 → 531.89 | **1.896×** | 16.296 → 15.717 → 15.538 |
| [Wan2.1-1.3B](results/wan/README.md) | Full | 49 × 480 × 832 | 2 | 24,106.75 → 19,987.10 → 12,344.22 | **1.619×** | 17.325 → 15.676 → 6.372 |
| [SmolVLA](results/smolvla/README.md) | Expert and projections | 3 × 256² → 512² | 144 | 2,720.16 → 2,501.54 → 1,398.03 | **1.789×** | 41.838 → 41.838 → 11.267 |
| [DiT-XL/2](results/dit/README.md) | Full BF16 | 256² | 2 | 94.92 → 84.76 → 54.40 | **1.558×** | 12.612 → 12.623 → 12.037 |

Qwen3-8B times the second update. Full B and L use no replay. [LoRA R](cases/qwen3-lora-R/) uses new sequences whose lengths all match cached CUDA Graphs. Its 5.345× excludes capture time. [LoRA M](cases/qwen3-lora-M/) reaches 1.298× on mixed lengths without replay.

## Reproduce a result

Open a model page above and run its two commands from the repository root. The [guide](GUIDE.md#interpret-the-measurements) lists the exact timing windows. The default run writes weight and state checks to `comparison.json`. Use `--quick` for a smoke test only. Use a separate Python environment for each model. To inspect a run before installing GPU dependencies, choose a case ID from [matrix.csv](matrix.csv) and print its commands.

```bash
python -B verify.py
python -B reproduce.py dinov2-strict-2048 --out runs/dinov2-strict-2048 --dry-run
```

Remove `--dry-run` to prepare the inputs and launch the programs. The run writes per-program outputs and `comparison.json`. Upstream providers supply the model weights. The Hugging Face repository also includes input tensors, measurement records, reference programs and the offline check `python -B evidence/recompute.py`.
