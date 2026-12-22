---
tags:
  - training
  - pytorch
  - triton
  - benchmarking
---
# ENIGMA

**E**quivalent but **N**on-**I**somorphic Computational **G**raphs for **M**odel Training **A**cceleration

Compare three implementations of a single-device training update on an NVIDIA RTX A6000. Each [configuration](CASES.md) has three directly executable Python sources. Start with [DINOv2 at 2048²](cases/dinov2-strict-2048/) or [DiT-XL/2](cases/dit-XL-bf16-256-b2/). The repository distributes training code and measurements. Obtain model weights from their upstream providers.

[Source repository](https://github.com/LizhengMathAi/ENIGMA) · [Companion archive](https://huggingface.co/UniversalAlgorithmic/ENIGMA) · [Setup and measurement notes](GUIDE.md)

## Reproduce one comparison

Use Linux, Python 3.10, an Ampere RTX A6000 with 48 GiB, and a matching CUDA toolchain for this DiT example. Use a fresh environment for each family. Set the visible GPU before starting Python. For a source-only checkout, authenticate with the companion Hub repository for the input tensors. An already downloaded companion archive contains these tensors.

```bash
python -m pip install -r environments/dit.txt
python -B verify.py
export CUDA_VISIBLE_DEVICES=0
case_id=dit-XL-bf16-256-b2
python -B prepare.py "$case_id" --init random
python -B "cases/$case_id/baseline_eager.py"    --init random --quick --out runs/E
python -B "cases/$case_id/baseline_compiled.py" --init random --quick --out runs/C
python -B "cases/$case_id/compiled_rewrite.py"  --init random --quick --out runs/R
python -B compare.py --E runs/E --C runs/C --R runs/R
```

Use a new output directory per process. Omit `--quick` to run the longer protocol. Each entry records initialization and writes its own result. The original baselines, compilation regions and rewrites can be inspected in the [source guide](GUIDE.md). For an immediately readable diff, compare [E](cases/dinov2-strict-2048/baseline_eager.py), [C](cases/dinov2-strict-2048/baseline_compiled.py) and [R](cases/dinov2-strict-2048/compiled_rewrite.py).

## Nine featured comparisons

The speed ratio divides compiled baseline time by compiled rewrite time. These are archived short trajectories on the same GPU model. The [full matrix](matrix.csv) includes 85 configurations, 250 completed timing and memory pairs, five capacity failures, and 255 final trainable-weight RMSE measurements. See [the numerical references](results/px-reference-errors.csv) and the [quick validation results](VALIDATION.md) for separate evidence.

| Model and update | Workload | C / R |
|---|---|---:|
| [Qwen3-8B full](cases/qwen3-full-L/) | 22,140 → 29,037 tokens | 1.968× |
| [Qwen3-8B LoRA](cases/qwen3-lora-M/) | 13,058 → 18,677 tokens | 1.298× |
| [DINOv2-B/14 strict](cases/dinov2-strict-2048/) | 2 × 2048² | 2.235× |
| [DINOv2-B/14 mixed](cases/dinov2-mixed-2048/) | 2 × 2048² | 4.279× |
| [SAM 3 masks](cases/sam3-masks/) | 1008², two prompts | 1.896× |
| [SAM 3 boxes](cases/sam3-boxes/) | 1008² | 1.595× |
| [Wan2.1-1.3B](cases/wan-49f-b2/) | 2 × 49 × 480 × 832 | 1.619× |
| [SmolVLA](cases/smolvla-b144/) | 144 × 3 views | 1.789× |
| [DiT-XL/2 BF16](cases/dit-XL-bf16-256-b2/) | 2 × 256² | 1.558× |

## DiT memory update

The revised DiT programs release factors after their final consumer on the same CUDA stream. Across [40 matched comparisons](results/dit-main.csv), every peak fell relative to the previous rewrite. The median saving was **11.98%** and the median ratio of old to new step time was **1.0007×**. For XL/2 BF16 at 256², batch two, the compiled baseline took 84.76 ms and used 12.62 GiB. The rewrite took **54.40 ms** and used **12.04 GiB**.

The [deterministic measurements](results/dit-deterministic.csv) use a separate protocol. The two rewrites matched byte for byte in 560/560 checked updates. The compiled baseline differed in every update. DiT eager timings and reference errors come from the original runs. The matrix leaves DiT E/R blank because the two timings come from different runs.

**Initialization matters.** The published DiT measurements start from seeded random weights. The other families use official model weights with the training state described in the guide. [Upstream DiT](https://github.com/facebookresearch/DiT/blob/ed81ce2229091fd4ecc9a223645f95cf379d582b/download.py) provides official checkpoints only for XL/2 at 256 and 512. For S/2, B/2 and L/2, an official request prints a notice and records the seeded random fallback. A matching original-format state dictionary can also be supplied.
