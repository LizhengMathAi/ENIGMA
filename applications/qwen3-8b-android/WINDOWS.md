# Windows and USB launcher for Pixel 8

For the standalone Android version, see the [APK guide](README.md).

Run **two consecutive offline training updates** on the phone and take home a LoRA adapter. The phone runs the entire update on four CPU workers. A computer prepares the inputs once, starts the native program over USB and collects the results. The phone needs neither root access nor Python, PyTorch, a GPU runtime or a network connection.

[Check the reference run](data/emulator.json) · [Inspect the implementation](native/trim/main.cpp)

## Run on your Pixel 8

**[Download the Windows x64 offline kit · 11.44 GiB](https://huggingface.co/UniversalAlgorithmic/ENIGMA/resolve/main/downloads/ENIGMA-Pixel8-Windows-x64.zip?download=true)** · [SHA-256](https://huggingface.co/UniversalAlgorithmic/ENIGMA/resolve/main/downloads/ENIGMA-Pixel8-Windows-x64.zip.sha256?download=true)

The ZIP includes the launcher, portable Python, ADB, the ARM64 programs, both input batches and all frozen BF16 weights in lossless form. No model download, login or compilation is needed after extraction. You can disconnect both devices from the network once USB works.

1. **Prepare the PC.** Download on Windows x64. Keep at least 26 GiB free if you keep both the ZIP and extracted copy. Use **Extract All** to a short local path such as `C:\ENIGMA` on NTFS. Open the extracted **ENIGMA-Pixel8** folder. Keep all subfolders together.
2. **Prepare the phone.** Use a Pixel 8 with at least 14 GiB of free storage. Open **Settings → About phone → Build number**, tap seven times and enter the device PIN if requested. In **Settings → System → Developer options**, enable **USB debugging**. [Android instructions](https://developer.android.com/studio/debug/dev-options)
3. **Check USB.** Connect this phone alone using a data cable. Unlock it. Double-click **Start.cmd** and choose **2**. Accept the debugging prompt only on your own computer. If the first check says *unauthorized*, reopen the menu and repeat **2**. Expect the Pixel model, free storage and four successful native checks.
4. **Train.** Open **Start.cmd** again and choose **1**. The first transfer is 11.41 GiB. Later runs reuse verified data. Keep USB connected and the PC awake until the report path is printed. Training runs on the Pixel CPU. Android needs no app installation or root.
5. **See the update.** Press **Win+R**, enter `%USERPROFILE%\ENIGMA-results` and open the newest folder. Check `summary.json` for two steps and `trim\adapter` for the updated FP32 adapter. **3** runs the baseline and ENIGMA on the same phone. Look for `"matched": true` under `strict_comparison`. **4** frees the phone storage and retains the PC results. Turn off USB debugging when done.

**If the phone is missing**, try a data cable, unlock the phone and reconnect. Check Device Manager and install the [Google USB driver](https://developer.android.com/studio/run/win-usb) if needed. Use a 4 KiB page configuration. A Pixel 8 Pro, a 16 KiB configuration or an emulator will fail the device check. If the phone gets too warm, stop and let it cool before repeating. For a paired comparison, close other apps and start with a cool device.

To verify the ZIP before extraction, compare the following PowerShell output with the linked SHA-256 file.

~~~powershell
Get-FileHash .\ENIGMA-Pixel8-Windows-x64.zip -Algorithm SHA256
~~~

**Validation status** — A 7,600 MiB Android 14 x86-64 emulator completed both updates. The ARM64 build is ready for a physical Pixel 8 test. Its time, memory, storage traffic and agreement on the phone remain unmeasured.

![Baseline and ENIGMA on a 7,600 MiB Android emulator. Peak process PSS falls from 2.770 to 0.969 GiB while two updates take 354.50 and 245.73 seconds respectively.](comparison.png)

## Build your own kit or use the command line

Run the commands below from this directory on the **computer connected to the phone**. For a prepared kit with a *payload* directory, skip step 1.

### 1. Prepare once on Linux or WSL

Use Python 3.10+, GCC with OpenMP, and about 32 GiB free for the original shards, temporary space and offline payload. No GPU is needed.

~~~bash
python3 -m pip install numpy==2.1.2 huggingface_hub==1.11.0
python3 -B run.py prepare
~~~

Already have the [pinned Qwen3-8B snapshot](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)? Use the directory containing its five safetensors shards. This path needs NumPy but requires no network access.

~~~bash
python3 -B run.py prepare --model /path/to/Qwen3-8B --payload ./payload
~~~

The packer checks each original shard, builds the lossless BF16 layout and verifies all five outputs against the [manifest](data/manifest.json). By default it uses *~/.cache/enigma/qwen3-8b-v1*. For another computer, copy this application and the five files into its *payload/* subdirectory. Use a file system supporting files larger than 10 GB. Keep the payload private. GitHub hosts the code, plan and ARM64 programs. The full ZIP is in the Hub downloads folder. When cloning from Hugging Face, fetch the LFS objects you need.

### 2. Connect and check

Use a Google Pixel 8 (*shiba*, ARM64, 4 KiB pages), one USB data cable and **at least 14 GiB of free phone storage**. Enable USB debugging, unlock the phone and authorize this computer. Install [Android SDK Platform-Tools](https://developer.android.com/tools/releases/platform-tools) on the computer and put *adb* on PATH, or use *--adb PATH*. A remote terminal only sees USB devices attached to its own host.

~~~bash
python3 -B run.py check
~~~

The check selects the physical USB device, verifies the programs and executes four small numerical tests. It also reports any missing inputs and estimates transfer space. It does not transfer the large payload or train. On Windows with Python and ADB available, double-click **Start.cmd** and choose **2**.

### 3. Run ENIGMA

~~~bash
python3 -B run.py
~~~

Windows users can select **1** in *Start.cmd*. The first run sends about 11.41 GiB. Subsequent runs verify and reuse intact files. The terminal shows both steps and progress through the 36 layers. Keep USB connected and prevent the host from sleeping. To test offline operation, disable phone networking yourself before starting. The launcher leaves network and power settings unchanged.

Each run creates a new folder under **~/ENIGMA-results/**. The last lines print its location.

| Output | Contents |
| --- | --- |
| *summary.json* | Input hashes, device build, per-step loss, gradient norm, learning rates, time, memory, reads and state checksums |
| *trim/adapter/* | Updated LoRA factors in *adapter_model.safetensors* and *adapter_config.json* for PEFT |
| *trim/usage.csv* and *trace.csv* | Process memory samples and progress by phase and layer |
| *trim/step0.json*, *step1.json*, *console.txt* | Raw measurements, I/O mode and numerical diagnostics |

The adapter demonstrates that parameters changed. Two steps on a fixed fixture do not establish task quality. Each launch starts from the same initial state. This release supports the bundled two batches only.

### 4. Check agreement and reclaim space

~~~bash
python3 -B run.py compare
python3 -B run.py clean
~~~

Choose **3** on Windows for comparison and **4** for cleanup. Comparison launches the independent [plain baseline](native/plain/main.cpp) first, then [ENIGMA](native/trim/main.cpp) in a fresh process from the same inputs. It takes four updates and needs more RAM than the default run. Compare only when the phone has cooled and other apps are idle. The baseline may be stopped by Android under memory pressure.

*compare* requires matching SHA-256 hashes of the complete 261,882,124-byte snapshots after **each** update, as well as agreement of 16 loss terms, gradient norm, LR and counters. A mismatch exits with an error and keeps the report. A single ENIGMA run leaves *strict_comparison* unset. Add *--keep-states* for full local snapshots, or *--out DIR* to choose the output root. Results stay on the computer. Cleanup removes only this app's staged phone files.

**Interrupted runs.** Reconnect USB and run *check*. Wait for any active trainer to finish. Repeating a run verifies cached inputs, discards incomplete outputs on the phone and starts from step one. If storage is tight, run *clean* first. A 16 KiB page configuration is unsupported. Buffered reads are automatically selected if direct reads fail the aligned probe. Review *storage* and *cold_start_observed* before interpreting timings.

## What was measured

| Android emulator, one cold process per graph | Baseline | ENIGMA |
| --- | ---: | ---: |
| Update 1 · 795 tokens | 149.46 s | 94.92 s |
| Update 2 · 1,142 tokens | 205.04 s | 150.81 s |
| Combined training time | 354.50 s | 245.73 s |
| Peak process PSS | 2.770 GiB | 0.969 GiB |
| Guest read_bytes across both steps | 26.991 GiB | 23.740 GiB |
| Logical bytes requested | 36.107 GiB | 37.450 GiB |
| Activation spill to disk | 0 | 0 |

These [reference measurements](data/emulator.json) used Android 14, KVM, four x86-64 vCPUs and 7,600 MiB of RAM. The two state files were compared byte for byte. Time covers input reads within each step through the completed optimizer update. It excludes packing, USB, process initialization, writing validation snapshots and exporting the adapter. Whole-process PSS is sampled about every 80 ms, including snapshot writes. It can miss short peaks and excludes the system page cache. The launcher also records VmHWM, battery temperature when available and counters from the training process. A missing counter appears as *null* in the summary. Guest read_bytes measures kernel accounting, not physical NAND traffic. The cache probe requests eviction for the input files only. Hardware, thermal state, filesystem and cached pages can change results.

## What changes in the computation

- **Freeze without quantizing.** A block entropy code preserves the original BF16 words. The decoder streams the next coefficient blocks into bounded buffers. Repeated vocabulary rows share exact representatives, with the original order restored where rounding depends on it.
- **Track which rows still matter.** Causal boundaries and the shifted supervision mask remove dead products. The first update shares identical prefixes where the zero initial B factors make this valid. The second update uses the new factors.
- **Rebuild state when needed.** Clipped gradients determine the first AdamW moments of initially zero B factors. The implementation checks reconstructed values against the actual update before releasing pages, then restores the full state for the next update.
- **Prove rounding before skipping a product.** For the last 384 coefficients of a contraction, an interval test checks whether the remaining sum can change the BF16 result. Uncertain rows run the full ordered contraction. The [self-test](native/trim/test.cpp) exercises both paths.

The [MS-SWIFT fixture](../../experiments/qwen3-8b/p1-20261221/recipe.py) uses short, distinct batches with microbatch 1 and accumulation 16. There are 518 and 842 supervised positions. All 8,190,735,360 base parameters retain BF16 values. Rank 8, alpha 32 and dropout 0.05 apply to seven projections in each of 36 layers. The 504 FP32 trainable factors contain 21,823,488 parameters. The loss covers the full vocabulary. AdamW uses betas (0.9, 0.95), epsilon 1e-8, decay 0.1 and global norm clipping at 1. Initial moments are zero. The scheduler starts at position 9 of a 163-step cosine schedule, with learning rates 0.0001 and 0.00009998959640946033. The two steps use a fixed Philox stream. State snapshots contain the factors, both moments, rotary frequencies, optimizer count, scheduler position and Philox offset. The strict reference is the native baseline on the same device. No cross-architecture bitwise identity is assumed.

## Rebuild or verify

The supplied binaries target Android API 30+ and were built with Android NDK r27d on Linux x86-64. To reproduce them, set *ANDROID_NDK_HOME* to that NDK and run the following from this directory.

~~~bash
bash build.sh
python3 -B -m unittest -v test_app
~~~

The launcher checks binary hashes in *data/manifest.json*. Changes to the toolchain or source require a separate review of rebuilt binaries before changing that manifest. See [licenses and input provenance](../../THIRD_PARTY_NOTICES.md).
