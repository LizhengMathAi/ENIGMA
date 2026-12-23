---
license: mit
tags:
  - training
  - pytorch
  - triton
  - benchmarking
  - training-acceleration
---
<h1 align="center">ENIGMA</h1>

<p align="center">
  <strong>Equivalent but Non-Isomorphic Computational Graphs for Model Training Acceleration</strong><br>
  <em>LLM-Guided Optimization of Step Time, Peak Memory, and Numerical Error</em>
</p>

<p align="center">
  Zheng Li &nbsp; · &nbsp; Jerry Cheng &nbsp; · &nbsp; Huanying Helen Gu<br>
  Department of Computer Science, New York Institute of Technology
</p>

<p align="center">
  <a href="https://github.com/LizhengMathAi/ENIGMA/blob/main/GUIDE.md"><img alt="Reproduce a training step" src="https://img.shields.io/badge/Reproduce-a_training_step-0969da?style=flat-square"></a>
  <a href="https://github.com/LizhengMathAi/ENIGMA"><img alt="GitHub source code" src="https://img.shields.io/badge/GitHub-Code-24292f?style=flat-square&amp;logo=github"></a>
  <a href="https://huggingface.co/UniversalAlgorithmic/ENIGMA/tree/main"><img alt="Hugging Face inputs and evidence" src="https://img.shields.io/badge/Hugging_Face-Inputs_%26_evidence-ffd21e?style=flat-square&amp;logo=huggingface"></a>
  <a href="https://github.com/LizhengMathAi/ENIGMA/blob/main/matrix.csv"><img alt="Browse all 85 configurations" src="https://img.shields.io/badge/Results-85_cases-087f75?style=flat-square"></a>
  <a href="https://github.com/LizhengMathAi/ENIGMA/blob/main/THIRD_PARTY_NOTICES.md"><img alt="MIT for ENIGMA code and third-party terms" src="https://img.shields.io/badge/ENIGMA_code-MIT-5850a1?style=flat-square"></a>
</p>

**We built ENIGMA to help university students and researchers run large-model experiments that would otherwise exceed their GPU memory or compute budgets.**

How much faster can a training step run if we change the computation graph? ENIGMA treats the entire update as one mathematical expression, from the preprocessed batch and current state to the next weights, optimizer moments and other persistent state. Ten claims guide an LLM in finding equivalent graphs that change how operations are combined, ordered and stored.

On one **RTX A6000**, the rewrites achieved a **1.408× median speedup** over compiled baselines across 83 matched comparisons. Peak GPU allocation fell in 55 of them. Two more [Wan workloads](results/wan/README.md) fit only after rewriting.

This paper companion provides three runnable programs per case across six model families. [Run a case](GUIDE.md) · [Check numerical agreement](VALIDATION.md) · [Browse the measurements](matrix.csv) · [View the time and memory plots](https://huggingface.co/UniversalAlgorithmic/ENIGMA/blob/main/evidence/px-time-memory.pdf)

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

- **Qwen3-8B** times the second update. Full B and L use host memory without replay. [LoRA R](cases/qwen3-lora-R/) uses new sequences whose lengths all match cached CUDA Graphs. Its 5.345× excludes capture time. [LoRA M](cases/qwen3-lora-M/) reaches 1.298× on mixed lengths without replay.
- **DINOv2** trains a segmentation head with a frozen encoder. **SAM 3** fine-tunes on individual images. **DiT** uses seeded random weights for the measured runs.
- **Numerical agreement** depends on the arithmetic path. Each model page reports final trainable-weight RMSE against an independent reference. The short runs measure update cost and error. Convergence was outside the study.

## Reproduce a result

### Inspect the DINOv2 example on CPU

Clone the code and preview the three commands without downloading weights or installing GPU dependencies.

```bash
git clone https://github.com/LizhengMathAi/ENIGMA.git
cd ENIGMA
python -B verify.py
python -B reproduce.py dinov2-strict-2048 --out runs/dinov2-strict-2048 --dry-run
```

### Measure the update on one GPU

In a fresh Python 3.12 environment with CUDA and `nvcc`, run the following from the repository root.

```bash
python -m pip install -r environments/dinov2.txt
CUDA_VISIBLE_DEVICES=0 python -B reproduce.py dinov2-strict-2048 --out runs/dinov2-strict-2048
```

The runner prepares inputs and runs E, C and R in separate processes on the same data. Read `comparison.json` for timing, peak allocation, weight and state checks. Use `--quick` only for a smoke test. For another case, follow its model page in a separate environment and use a new output directory. The [guide](GUIDE.md#interpret-the-measurements) lists the exact timing windows.

### Verify the reported numbers on CPU

The [Hugging Face snapshot](https://huggingface.co/UniversalAlgorithmic/ENIGMA/tree/main) includes the code, preprocessed input tensors, measurement records and reference programs. With the Hugging Face CLI installed, download the snapshot and recompute the tables offline.

```bash
hf download UniversalAlgorithmic/ENIGMA --local-dir ENIGMA-hub
python -B ENIGMA-hub/evidence/recompute.py
```

Both repositories distribute training programs. Model checkpoints come from upstream providers. SAM 3 requires upstream access approval.

## Citation

We have submitted the manuscript to arXiv and are awaiting moderation. If you use ENIGMA in your research, please cite the manuscript. [Machine-readable citation](CITATION.cff)

```bibtex
@unpublished{li2026enigma,
  title  = {{ENIGMA}: Equivalent but Non-Isomorphic Computational Graphs for Model Training Acceleration},
  author = {Li, Zheng and Cheng, Jerry and Gu, Huanying Helen},
  year   = {2026},
  note   = {Manuscript submitted to arXiv},
  url    = {https://github.com/LizhengMathAi/ENIGMA}
}
```

## License

ENIGMA's original code and accompanying documentation use the [MIT License](LICENSE). The bundled DiT implementation uses CC BY-NC 4.0. See [third-party notices](THIRD_PARTY_NOTICES.md) for timm, model access and input provenance. The code license does not extend to third-party materials, datasets or model weights.
