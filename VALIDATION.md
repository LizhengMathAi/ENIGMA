# Validation

The [measurement table](matrix.csv) covers 85 configurations on a single RTX A6000. Every configuration has a trainable-weight RMSE for each of E, C and R. The table below counts matched timing comparisons and independent checks of the distributed programs.

| Model | Cases | C/R timings | Cases checked | E/C/R checks | R weight RMSE vs C (lower / equal / higher) |
|---|---:|---:|---:|---:|---:|
| [Qwen3-8B](results/qwen3-8b/README.md) | 11 | 11 | 4 | [6](results/qwen3-8b/validation.json) | 0 / 11 / 0 |
| [DINOv2-B/14](results/dinov2/README.md) | 10 | 10 | 6 | [8](results/dinov2/validation.json) | 1 / 0 / 9 |
| [SAM 3](results/sam3/README.md) | 2 | 2 | 2 | [4](results/sam3/validation.json) | 0 / 2 / 0 |
| [Wan2.1-1.3B](results/wan/README.md) | 10 | 8 | 3 | [4](results/wan/validation.json) | 1 / 8 / 1 |
| [SmolVLA](results/smolvla/README.md) | 12 | 12 | 5 | [6](results/smolvla/validation.json) | 0 / 12 / 0 |
| [DiT](results/dit/README.md) | 40 | 40 | 5 | [5](results/dit/validation.json) | 11 / 0 / 29 |

## What the checks cover

- **Measurements.** The Hub includes 250 completed time and peak-allocation pairs. Five Wan baseline runs exceeded device capacity. Separate staged measurements supply their weight errors. DiT has matched C/R timings and separate eager timings.
- **Independent runs.** Each of the 33 checks runs all three entry points for one case and initialization. They cover 25 distinct configurations, including all nine featured cases with their measured initialization. Use quick checks to test execution. Their timings can include audit work.
- **Numerical agreement.** The counts compare unrounded weight RMSE against the same reference. Equal RMSE does not imply identical tensors. Each model page specifies the update count, reference arithmetic and additional checks where available.

## Verify the records

Run `python -B verify.py --help-all` from either repository. In the Hugging Face repository, `python -B evidence/recompute.py` replays the same statistic and time window as the runner for every completed measurement, checks the five OOM records and recomputes 255 weight errors.

Each `validation.json` is keyed by case ID. `timing_records` points into the Hub measurement archive, `reference_key` selects the numerical reference row and `program_checks` contains the independent runs. Source digests there identify the programs at measurement time. [SHA256SUMS](SHA256SUMS) covers the distributed programs, including post-timing checks. An empty list means that the case has no separate quick run. See the [reproduction guide](GUIDE.md) for the commands and metric definitions.
