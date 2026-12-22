# Reproduction guide

## Setup

Each family has its own Python environment. Install the corresponding file under `environments/`. Use a driver compatible with the PyTorch wheel, a C++ toolchain and CUDA with `nvcc` on PATH. Set `CUDACXX` if needed. Use an otherwise idle RTX A6000, expose exactly one GPU per process, and run from the repository root. The original verification host had four 48 GiB cards for independent jobs and about 62 GiB of system RAM. Run large full-tuning and host-offloaded cases individually. Leave at least 37 GiB of host RAM available before running Wan B4 or B10 with offload.

| Case prefix | Environment | Python | Training recipe and input |
|---|---|---|---|
| qwen3 | [qwen3](environments/qwen3.txt) | 3.10 | Qwen3-8B with MS-SWIFT, 16 microbatches per update. The letter selects a fixed pair of token batches. |
| dinov2 | [dinov2](environments/dinov2.txt) | 3.12 | Frozen ViT-B/14 and a freshly seeded trainable ADE20K head. Two images. The official setting loads the backbone. |
| sam3 | [sam3](environments/sam3.txt) | 3.12 | Official SAM 3 Hydra Trainer and Roboflow recipe with the dogs-jump fixture. Activate the upstream mask alternative or run box detection. Request upstream access to facebook/sam3 and authenticate before restoring the official checkpoint. |
| wan | [wan](environments/wan.txt) | 3.10 | Wan2.1 T2V with pinned Finetrainers operations and fixed VAE and text features. |
| smolvla | [smolvla](environments/smolvla.txt) | 3.12 | LeRobot policy. Train the expert and projections. Three 256² inputs are resized to 512². |
| dit | [dit](environments/dit.txt) | 3.10 | Original DiT layers, learned-range variance objective, explicit class-drop mask and fused AdamW baseline. The pinned timm source is vendored with its license. |

Run `python -B prepare.py CASE --init official` once per configuration or replace `official` with `random`. This restores upstream code, configuration, and the required inputs under the cache selected by each driver. By default this is under `~/.cache/gradient-agent`. Leave the cache variables unset unless relocating it. The random setting can still require upstream files for preprocessing and architecture. Wan and DiT tensors are copied or downloaded on demand and checked against [fixtures.json](fixtures.json). In a Hub checkout use a full snapshot including large files. Git LFS pointer files cannot be used as input tensors.

Pass the same initialization to all three programs. With DiT, `--init checkpoint --checkpoint /path/to/state.pt` strictly loads a matching local state dictionary or its `ema` or `model` member. No optimizer or scheduler state is imported. A missing file for a supported official model should be restored before launching. S, B and L have no official download entry. The effective mode and the requested mode are recorded separately. Never compare timings or numerical errors across different initializations as if they shared a reference.

## Read the programs

E executes the baseline eagerly. C uses the original baseline compilation boundary. R uses the frozen reconstruction and the compilation boundary from the matched experiment. Each file runs a single mode in a fresh interpreter. Inputs, upstream adapters and low-level kernels are shared under `experiments/`. The [frozen files](results/frozen-source.json) match the experiment archive byte for byte. The [DiT runtime](results/dit-runtime.json) contains only the code used by the released cases. See [the entry points](cases/) for the exact route per configuration. All three variants use the same preprocessed data for a given case. These are single-device adaptations of the listed upstream recipes. No multi-epoch jobs are required.

| Family | Baseline path | Rewrite path |
|---|---|---|
| Qwen3 | [Recipe](experiments/qwen3-8b/p1-20261221/recipe.py), [update](experiments/qwen3-8b/p1-20261221/update.py) | [Tape](experiments/qwen3-8b/p1-stream-20261221/tape.py), [long sequences](experiments/qwen3-8b/p1-lattice-20261221/long.py), [LoRA offload](experiments/qwen3-8b/p1-memory-20261222/offload.py). Regional or linear-only compilation varies by input. |
| DINOv2 | [Training](experiments/dinov2/p3-20261221/official.py), [backbone](experiments/dinov2/p3-20261221/body.py) | [Joint reduction](experiments/dinov2/p3-20261221/training.py), [paired contractions](experiments/dinov2/p3-pairs-20261221/replacement.py) |
| SAM 3 | [Trainer](experiments/sam3/p4-20261222/official.py), compiled MLPs | [Joint execution](experiments/sam3/p4-20261222/joint.py), [adjoints](experiments/sam3/p4-20261222/pullback5.py) |
| Wan | [Full step](experiments/wan/full-p0-20261221/update.py), [block compilation](experiments/wan/full-p0-20261221/plans.py) | [Adjoint route](experiments/wan/p0-adjoint-20261221/route.py), [capacity](experiments/wan/p0-capacity-20261221/capacity.py) |
| SmolVLA | [Policy and step](experiments/smolvla/p2-20261221/run.py), vision encoder compilation | [Small batches](experiments/smolvla/p2-20261221/rewrites.py), [fresh inputs](experiments/smolvla/p2-vision-20261221/rewrite.py), [dense contractions](experiments/smolvla/p2-dense-20261221/entry8.py). B1–8 use the replay route. |
| DiT | [Objective](experiments/dit/robustness-20261219/xl.py), [packed step](experiments/dit/robustness-20261219/step.py) | [Lifted products](experiments/dit/robustness-20261219/longsum.py), [XL/2 BF16 B2 schedule](experiments/dit/xl-a6000-search-20261219-bf16/schedule.py) |

## DiT storage and timing

For a product $A^T B$, the rewrite sends each finished tile to AdamW and visits row tiles in groups of four. After all readers have been queued on the same CUDA stream, the program releases the factor references. Keep this order when changing streams.

The [ordinary timing table](results/dit-main.csv) reports C and R on the same preprocessed inputs. Each group resets the initial state, runs four warmup updates and measures the next three without replay. We report median time per step and the largest peak allocation. There are eight groups per configuration and twelve for XL/2 BF16 at 256² with batch two. E has a separate timing session. The archive retains the relative order of C and R within each group.

The [deterministic measurements](results/dit-deterministic.csv) use twelve groups, deterministic algorithms, memory initialization and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. At 256² BF16 with batch one, all four scales use disabled Inductor buffer reuse because a Triton pointer error occurred during warmup.

For [state validation](results/dit-precision.csv), we compared C and R after each of seven updates with each of two input seeds. The final C vs R tensor errors include alignment padding in the packed state. The FP64 weight errors in [the matrix](matrix.csv) exclude padding and use seed 2029. Two ordinary runs of DiT-S/2 FP32 at 256² with batch eight can give the same loss and different weight and moment hashes. We observed this for E and R.

## Interpret the results

[Table 14 and Figure 16](matrix.csv) combine timings in milliseconds, peak allocated GiB and final trainable-weight RMSE. The nine rows tagged `featured` supply Figure 17. An OOM records a failed allocation. Separate staged runs allow a numerical comparison even for those rows. Retain the archived OOM in any report on the original experiment.

Each RMSE compares all updated trainable parameters to the same reference for that row. Accumulate squared differences in FP64, divide by the number of parameters and independent trajectories, then take the square root. `64` means FP64 computation. `32/64` uses FP32 model and gradient arithmetic with TF32 disabled and FP64 AdamW master weights and moments. DiT uses step seven, the other experiments step two. DINOv2 pools two trajectories. These measurements do not establish downstream accuracy or convergence.

The quick check confirms that isolated programs execute. It can reduce repetitions or enable expensive state hashing, especially on SAM 3. Its durations include whatever cold starts and audit work the driver records. Use the archived warm measurements for the table. Compare raw step records across repeated runs on an idle card for a new benchmark. The new sources isolate each arm, so allocator history, compilation caches and timings can differ from the historical interleaved run. The comparison tool reports finite losses, matching input or initialization digests where captured and exact state comparisons where available. Floating-point differences are possible even on a strict route. Digest inequality alone does not quantify error. The separate high-precision reference jobs are outside the three timed sources.

The companion archive adds the two figure PDFs, input tensors, per-run measurements and a SHA-256 index. The DiT records contain only the selected E, C and R measurements. Run `python -B verify.py --help-all⟫ to check the tables, digests and all entry points.

## Rebuild the numerical table

From the companion archive root, run `python -B evidence/recompute.py⟫ on CPU to verify 255 weight errors, 40 DiT timing pairs in each mode and 560 paired state checks. To extract the measurements and programs into a new directory, add `--extract /path/to/new/workspace⟫.

The DiT FP64 verifier uses the same seven preprocessed batches as the timed programs. After extraction, prepare the inputs in advance, then run the following from the extracted workspace with the DiT environment active. The final argument must name a new directory.

```bash
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 python -B experiments/dit_reference.py dit-S-bf16-256-b2 /path/to/new/output
```

The verifier compares R to the separately initialized upstream FP64 model. Its output includes input hashes, the final loss and trainable-weight error. The independent E and C reference measurements use the same inputs. Use the full numerical table for reference errors and the quick-check receipts for execution checks.

## Validation scope

The quick-check file groups runs by case and initialization request. For each arm, `archive_equal` compares the new outputs to the same arm's original evidence when initialization and evidence permit. Empty entries mean that no corresponding archival check was possible. Separate `R_vs_C` and `E_vs_C` checks compare modes within the new run. A checksum of optimizer state on one model may cover a different set of fields than on another. Inspect `compare.py` for the selected fields. Wan 17-frame runs save steps and loss only. The five DiT checks include hashes of the program, initial weights, final weights and optimizer moments.

Native DINOv2 baselines retain the original nondeterministic execution setting. At 2048², two independent runs from the same input and initial hashes produced different weight digests. Use the recorded absolute loss differences and trajectory RMSE alongside the hash checks. No deterministic substitution was made. Timings in the quick-check file describe a short diagnostic run, including audits where requested. They do not supersede the archived figures.
