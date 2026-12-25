# Qwen3-8B LoRA on Android

**[Download APK](https://huggingface.co/UniversalAlgorithmic/ENIGMA/resolve/main/applications/qwen3-8b-android/ENIGMA-Pixel8.apk?download=true) · [SHA-256](https://huggingface.co/UniversalAlgorithmic/ENIGMA/resolve/main/applications/qwen3-8b-android/ENIGMA-Pixel8.apk.sha256?download=true)** · [Android source](android/) · [Emulator results](data/apk-emulator.json)

Run two consecutive LoRA updates, compare them with an independent baseline and export the adapter. Everything runs locally on the phone CPU. You can leave your computer disconnected.

Screens below show the Android 14 emulator. The steps are for a physical Pixel 8. Measurements on the phone are pending.

## Run on your Pixel 8

**Earlier native benchmark** · Two offline updates on the Android 14 emulator gave a **1.44× speedup** and **65.0% lower peak PSS**. [Native run data](data/emulator.json) · [APK benchmark](#android-app-measurements)

![Baseline and ENIGMA on the Android emulator. Two updates took 354.50 s and 245.73 s respectively. Peak PSS fell from 2.770 to 0.969 GiB, with byte-identical states after both steps.](comparison.png)

### 1. Install and set up the model

Open the [signed APK](https://huggingface.co/UniversalAlgorithmic/ENIGMA/resolve/main/applications/qwen3-8b-android/ENIGMA-Pixel8.apk?download=true) on your Pixel 8. If prompted, temporarily allow your browser or file manager to install the app. Revoke that setting after installation. This build targets ARM64, Android 11 or newer and 4 KiB memory pages. The test target is a Pixel 8 with 8 GB of RAM.

| Choose Download or Import | Wait for SHA-256 verification |
| :---: | :---: |
| <img src="screens/setup.png" alt="Choose Download or Import" width="265"> | <img src="screens/import.png" alt="Wait for SHA-256 verification" width="265"> |

- **Download** on Wi-Fi with **14 GiB free**. The app requests 11.41 GiB of training files from Hugging Face. Tap **Pause setup** and **Resume** to continue a partial download.
- **Import ZIP or model files** if you already have the ENIGMA kit. Select the ZIP directly, or select *plan.bin*, *init.bin*, *embed.bin*, *lex.bin* and *weights.bin* together in its *payload* folder. Generic safetensors and GGUF files use a different layout. Allow **26 GiB** if the source and the app copy will both be on the phone.

Once **Offline ready** appears, you can remove the source ZIP and switch to airplane mode. Each file is checked against the [manifest](data/manifest.json). Android needs no USB debugging, root, Python or Windows tools.

**[Existing offline ZIP · 11.44 GiB](https://huggingface.co/UniversalAlgorithmic/ENIGMA/resolve/main/downloads/ENIGMA-Pixel8-Windows-x64.zip?download=true)** · [SHA-256](https://huggingface.co/UniversalAlgorithmic/ENIGMA/resolve/main/downloads/ENIGMA-Pixel8-Windows-x64.zip.sha256?download=true) · [Legacy USB launcher](WINDOWS.md)

### 2. Train offline

Tap **Train → Start training**. Each run starts with the same initialization and two fixed batches. ENIGMA updates 21,823,488 adapter parameters. Custom datasets and continuing from a previous adapter are outside this release.

| Start two local updates | Track the step and elapsed time |
| :---: | :---: |
| <img src="screens/train.png" alt="Start two local updates" width="265"> | <img src="screens/progress.png" alt="Track the step and elapsed time" width="265"> |

Keep ENIGMA open. The screen stays awake. If the phone gets hot, tap **Stop run** and let it cool. An interrupted run starts over. Save a completed result **before** starting a new run if you want to keep it.

### 3. Export or run a comparison

Tap **Export → Save ZIP** and choose a folder in Files. The ZIP contains the PEFT adapter, its configuration, the JSON report and logs. Base weights stay on the phone.

To check numerical agreement, close other apps, let the phone cool and tap **Benchmark → Run benchmark**. The app runs two baseline steps and then two ENIGMA steps in independent processes. Look for **Both states match exactly**. Export again to save this paired report.

| Check both states and peak PSS | Save the adapter and report |
| :---: | :---: |
| <img src="screens/benchmark.png" alt="Check both states and peak PSS" width="265"> | <img src="screens/export.png" alt="Save the adapter and report" width="265"> |

If Android stops the larger baseline for lack of RAM, try **Train** alone. To remove the downloaded data and internal result, clear ENIGMA’s app storage in Android Settings. Exported files remain in the folder you chose.

## What to check

- **Train** exports *adapter/adapter_model.safetensors* and *adapter/adapter_config.json*. The file contains the 504 updated FP32 factors for [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218).
- **Benchmark** compares SHA-256 digests of both complete 261,882,124-byte states. At each step it also compares all 16 loss terms, the gradient norm, learning rates, seed and counters. If either check fails, only diagnostics are exported. A Train-only run has no baseline comparison.
- **Export** saves *summary.json*, native logs, timing traces and memory samples alongside the adapter. For an optional offline check on a computer, run the command below from this directory with Python 3.10+. It verifies the tensor layout, factor digest and report consistency. The full optimizer snapshots stay on the phone only during validation.

~~~bash
python3 -B android/check_export.py /path/to/ENIGMA-Qwen3-8B.zip
~~~

## Android app measurements

The [paired benchmark](data/apk-emulator.json) ran in airplane mode on an Android 14 x86-64 emulator with four KVM vCPUs and 7,600 MiB RAM. **Physical Pixel 8 results are pending.** The phone APK uses ARM64 code. The table describes one run of the emulator build.

| Metric | Baseline | ENIGMA |
| --- | ---: | ---: |
| Step 1 · 795 tokens | 173.20 s | 106.88 s |
| Step 2 · 1,142 tokens | 234.90 s | 169.02 s |
| Both steps | 408.10 s | 275.90 s |
| Peak trainer PSS | 2.776 GiB | 0.976 GiB |
| Estimated peak PSS including UI | 2.798 GiB | 1.000 GiB |
| Trainer peak RSS | 2.857 GiB | 1.059 GiB |

The observed speed ratio was **1.48×**. Peak trainer PSS fell **64.8%**. Both state digests also matched the earlier [native reference](data/emulator.json). A separate **Train** run took 278.33 s and produced the same state hashes and adapter. An independent host check compared all exported tensor bytes with the final reference factors.

Timing starts with the step’s input reads and ends after the optimizer update. Initialization, writing snapshots, hashing and ZIP export are excluded. Each process requests eviction of the three large input files before starting. Cache eviction is advisory. The trainer samples proportional set size (PSS) about every 80 ms. The app also adds a UI-process sample to the latest trainer sample about every 500 ms. These sampled estimates may miss short peaks. RSS uses the kernel high-water mark. Android blocked the trainer’s I/O counter, so *read_bytes* is null. The exported results include no physical storage estimate.

## What changes in the computation

- **Freeze without quantizing.** A block entropy code preserves the original BF16 words. The decoder streams the next coefficient blocks into bounded buffers. Repeated vocabulary rows share exact representatives, with the original order restored where rounding depends on it.
- **Track which rows still matter.** Causal boundaries and the shifted supervision mask remove dead products. The first update shares identical prefixes where the zero initial B factors make this valid. The second update uses the new factors.
- **Rebuild state when needed.** Clipped gradients determine the first AdamW moments of initially zero B factors. The implementation checks reconstructed values against the actual update before releasing pages, then restores the full state for the next update.
- **Prove rounding before skipping a product.** For the last 384 coefficients of a contraction, an interval test checks whether the remaining sum can change the BF16 result. Uncertain rows run the full ordered contraction. The [self-test](native/trim/test.cpp) exercises both paths.

The [MS-SWIFT fixture](../../experiments/qwen3-8b/p1-20261221/recipe.py) uses short, distinct batches with microbatch 1 and accumulation 16. There are 518 and 842 supervised positions. All 8,190,735,360 base parameters retain BF16 values. Rank 8, alpha 32 and dropout 0.05 apply to seven projections in each of 36 layers. The 504 FP32 trainable factors contain 21,823,488 parameters. The loss covers the full vocabulary. AdamW uses betas (0.9, 0.95), epsilon 1e-8, decay 0.1 and global norm clipping at 1. Initial moments are zero. The scheduler starts at position 9 of a 163-step cosine schedule, with learning rates 0.0001 and 0.00009998959640946033. The two steps use a fixed Philox stream. State snapshots contain the factors, both moments, rotary frequencies, optimizer count, scheduler position and Philox offset. The strict reference is the native baseline on the same device. No cross-architecture bitwise identity is assumed.

## Build and verify the APK

Use Linux x86-64, a JDK 11 installation, Android SDK Platform 35, Build Tools 35.0.0, NDK r27d and *zip*. The [build script](android/build.sh) compiles the same two native graphs into separate JNI libraries. Supply your own signing key with the same password for the keystore and key. Use an output directory outside the source tree.

~~~bash
export ANDROID_NDK_HOME="$ANDROID_HOME/ndk/27.3.13750724"
export BT="$ANDROID_HOME/build-tools/35.0.0"
export PLATFORM="$ANDROID_HOME/platforms/android-35/android.jar"
export OUT="$HOME/enigma-build"
export KEYSTORE="$HOME/your-signing-key.p12"
read -rs -p "Signing password " KS_PASS
export KS_PASS
bash android/build.sh
unset KS_PASS
~~~

The distributed package is *org.enigma.pixel* version 1.0. Its signing certificate SHA-256 is *e032988520cc63b90cb0bc942d94cd5eb4dcbeba80ae64f9f7619989534f0701*. Rebuilding with a different key produces a separately signed APK. For the lab emulator only, set *ABI=x86_64* on a KVM host exposing AVX-512 F, DQ, BW, VL and FMA to the guest.

See [licenses and input provenance](../../THIRD_PARTY_NOTICES.md) and **About → Licenses** in the app.
