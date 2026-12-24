<h1 align="center">ENIGMA</h1>

<p align="center">
  <strong>Equivalent but Non-Isomorphic Computational Graphs for Model Training Acceleration</strong><br>
  <em>LLM-Guided Optimization of Step Time, Peak Memory, and Numerical Error</em>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.38482"><strong>arXiv:2612.38482</strong></a> ·
  <a href="https://arxiv.org/pdf/2612.38482">Read the paper (PDF)</a>
</p>

## News

- **2026-12-24** 📱 **[Run two offline Qwen3-8B LoRA updates on your Pixel 8](https://huggingface.co/UniversalAlgorithmic/ENIGMA/resolve/main/downloads/ENIGMA-Pixel8-Windows-x64.zip?download=true)**. Our first major update includes a Windows launcher, the original BF16 weights in a lossless format, and an independent baseline. [Source and measurements](https://github.com/LizhengMathAi/ENIGMA/tree/main/applications/qwen3-8b-android)

## Try it on a real Pixel 8

**[Download the Windows x64 offline kit · 11.44 GiB](https://huggingface.co/UniversalAlgorithmic/ENIGMA/resolve/main/downloads/ENIGMA-Pixel8-Windows-x64.zip?download=true)** · [SHA-256](https://huggingface.co/UniversalAlgorithmic/ENIGMA/resolve/main/downloads/ENIGMA-Pixel8-Windows-x64.zip.sha256?download=true) · [中文操作指南](https://github.com/LizhengMathAi/ENIGMA/blob/main/applications/qwen3-8b-android/README.zh-CN.md)

1. **On Windows**, extract the entire ZIP to a local NTFS drive. Allow 26 GiB for the ZIP, extracted files and results. Python, ADB and all training inputs are included.
2. **On the Pixel 8**, free 14 GiB of storage. In **Settings → About phone**, tap **Build number** seven times. Open **Settings → System → Developer options** and enable **USB debugging**.
3. **Connect by USB** with a data cable. Unlock the phone, open **Start.cmd** on the PC and select **2**. Allow debugging on the phone for this computer. If authorization interrupted the check, run it again.
4. **Train on the phone.** Reopen **Start.cmd** and choose **1**. Keep the cable connected during both updates. Open \`%USERPROFILE%\ENIGMA-results\` on Windows for \`summary.json\` and the trained adapter in \`trim\adapter\`. Choose **3** for a same-phone baseline comparison or **4** to remove the phone files.

The Pixel CPU runs the full training update. The PC transfers inputs and retrieves results. [Detailed phone guide and troubleshooting](https://github.com/LizhengMathAi/ENIGMA/blob/main/applications/qwen3-8b-android/README.md#run-on-your-pixel-8)

**Reference result** — Peak process PSS fell from 2.770 to **0.969 GiB** (−65.0%) with byte-identical state after both updates on a 7,600 MiB Android emulator. Physical Pixel 8 measurements are pending.

## Overview

**We built ENIGMA to help university students and researchers run large-model experiments that would otherwise exceed their GPU memory or compute budgets.**

How much faster can a training step run if we change the computation graph? ENIGMA treats the entire update as one mathematical expression, from the preprocessed batch and current state to the next weights, optimizer moments and other persistent state.

*A model can learn without ever making a prediction. Doing more computation can speed up training, reduce peak GPU memory use, and improve numerical accuracy.*

On one **RTX A6000**, the rewrites achieved a **1.408× median speedup** over compiled baselines across 83 matched comparisons. Peak GPU allocation fell in 55 of them. Two more [Wan workloads](results/wan/README.md) fit only after rewriting.

This paper companion provides three runnable programs per case across six model families. [Run a case](GUIDE.md) · [Check numerical agreement](VALIDATION.md) · [Browse the measurements](matrix.csv) · [View the time and memory plots](https://huggingface.co/UniversalAlgorithmic/ENIGMA/blob/main/evidence/px-time-memory.pdf)

## Featured results

<p align="center">
  <a href="assets/radar-step-time.svg"><img width="410" src="assets/radar-step-time.svg" alt="Step time across nine workloads. All nine rewrites take less time than the compiled baseline."></a>
  <a href="assets/radar-peak-memory.svg"><img width="410" src="assets/radar-peak-memory.svg" alt="Peak GPU allocation across nine workloads. DINOv2 mixed uses 14.3% of the compiled baseline at 2048 × 2048."></a>
</p>

Each axis compares one row below against its compiled baseline (100%). The blue and green numbers show the eager baseline and the rewrite, respectively. Each ring adds 25 percentage points. **Closer to the center is better.**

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

If you use ENIGMA in your research, please cite our [paper](https://doi.org/10.48550/arXiv.2612.38482). [Machine-readable citation](CITATION.cff)

```bibtex
@misc{Li_ENIGMA_Equivalent_but_2026,
  title         = {{ENIGMA: Equivalent but Non-Isomorphic Computational Graphs for Model Training Acceleration -- LLM-Guided Optimization of Step Time, Peak Memory, and Numerical Error}},
  author        = {Li, Zheng and Cheng, Jerry and Gu, Huanying Helen},
  year          = {2026},
  eprint        = {2612.38482},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2612.38482},
  url           = {https://arxiv.org/abs/2612.38482}
}
```

## License

ENIGMA's original code and accompanying documentation use the [MIT License](LICENSE). The bundled DiT implementation uses CC BY-NC 4.0. See [third-party notices](THIRD_PARTY_NOTICES.md) for timm, model access and input provenance. The code license does not extend to third-party materials, datasets or model weights.
