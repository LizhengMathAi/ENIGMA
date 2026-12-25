# Licenses and provenance

The [MIT License](LICENSE) covers original ENIGMA source code and accompanying software documentation. The license in the repository metadata refers to that code. Third-party works retain their own licenses and attribution requirements. The MIT grant excludes the research manuscript, model weights, datasets, derived input tensors and archived experimental results.

## Source included in both repositories

| Component | Source and terms |
| --- | --- |
| DiT | Copyright © Meta Platforms, Inc. and affiliates. The bundled [models.py](experiments/dit/official-variants-20261215/vendor/DiT/models.py) comes from [facebookresearch/DiT at ed81ce2](https://github.com/facebookresearch/DiT/blob/ed81ce2229091fd4ecc9a223645f95cf379d582b/models.py). The [source record](experiments/dit/official-variants-20261215/vendor/DiT/SOURCE.json) identifies the original file and checksum. Its [CC BY-NC 4.0 license](experiments/dit/official-variants-20261215/vendor/DiT/LICENSE.txt) restricts use to noncommercial purposes. ENIGMA supplies separate training and measurement programs. |
| timm 0.9.16 | Ross Wightman and contributors, [PyTorch Image Models](https://github.com/huggingface/pytorch-image-models/tree/v0.9.16). The bundled Python sources include the package's [Apache License 2.0](experiments/dit/official-variants-20261215/vendor/timm_package/timm-0.9.16.dist-info/licenses/LICENSE). Keep the copyright notices and any additional terms in individual source files. |

## Pixel 8 Android app and offline kit

The APK includes the ENIGMA training code, its MIT license and the [Qwen license](applications/qwen3-8b-android/android/licenses/QWEN-LICENSE.txt). The app fetches or imports the five training files from the versioned archive described below. No Windows software is installed on the phone.

The Windows x64 ZIP on Hugging Face contains a lossless repack of [Qwen3-8B at b968826](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) under [Apache 2.0](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/LICENSE). ENIGMA changed the storage layout and added a row dictionary. All frozen BF16 values are preserved. The archive includes the original license in QWEN-LICENSE.txt. The two token batches come from the Qwen fixture described below. The adapter is created locally during training.

The archive also includes the Windows embeddable distribution of [CPython 3.13.12](https://www.python.org/downloads/release/python-31312/) with tools/python/LICENSE.txt, and the [Android Debug Bridge](https://android.googlesource.com/platform/packages/modules/adb/+/refs/heads/main/Android.bp) and Windows USB support libraries from Platform-Tools 37.0.0 with tools/platform-tools/NOTICE.txt. These components retain their respective licenses.

## Models, datasets and inputs

The paper reproduction programs obtain model weights from upstream providers. Access restrictions and licenses for those downloads still apply. The [Hugging Face snapshot](https://huggingface.co/UniversalAlgorithmic/ENIGMA/tree/main) includes preprocessed inputs for Wan and DiT. Check the relevant source terms before using or redistributing inputs.

| Workload | Sources and input preparation |
| --- | --- |
| Qwen3-8B | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) and [MS-SWIFT](https://github.com/modelscope/ms-swift). The [recipe](experiments/qwen3-8b/p1-20261221/recipe.py) identifies the self-cognition and Qwen3-SFT-Mixin data used for the token batches. |
| DINOv2 | [DINOv2](https://github.com/facebookresearch/dinov2) with ADE20K examples. The [loader](experiments/dinov2/p3-20261221/restore.py) records the sources and input checksums. |
| SAM 3 | [Official implementation](https://github.com/facebookresearch/sam3), [access-controlled weights](https://huggingface.co/facebook/sam3) and individual frames from the [DAVIS 2017 dogs-jump sequence](experiments/sam3/p4-20261222/fixture.py). |
| Wan2.1 | [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers), [Finetrainers](https://github.com/huggingface/finetrainers) and [crush-smol](https://huggingface.co/datasets/finetrainers/crush-smol). The Hub includes precomputed video and text features with [checksums](experiments/wan/full-p0-20261221/SHA256SUMS). |
| SmolVLA | [LeRobot](https://github.com/huggingface/lerobot) and [SmolVLA](https://huggingface.co/lerobot/smolvla_base) with synthetic camera views. See [pinned revisions](experiments/smolvla/p2-20261221/upstream.json). |
| DiT | [DiT](https://github.com/facebookresearch/DiT) with seeded random initialization for the reported runs. The Hub includes precomputed latents with [checksums](experiments/dit/inputs/SHA256SUMS). See the ImageNet sample records for [256](experiments/dit/robustness-20261219/images.json) and [512](experiments/dit/robustness-20261219/images512.json) pixel inputs. |
