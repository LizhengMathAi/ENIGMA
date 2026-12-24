# 在 Pixel 8 上离线微调 Qwen3-8B

手机完成两次连续的 LoRA 参数更新，电脑通过 USB 发送输入并收回更新后的适配器和测量结果。只需要在电脑上运行启动程序，手机无需 root、Python 或 PyTorch。

**[直接下载 Windows x64 离线测试包 · 11.44 GiB](https://huggingface.co/UniversalAlgorithmic/ENIGMA/resolve/main/downloads/ENIGMA-Pixel8-Windows-x64.zip?download=true)** · [SHA-256 校验文件](https://huggingface.co/UniversalAlgorithmic/ENIGMA/resolve/main/downloads/ENIGMA-Pixel8-Windows-x64.zip.sha256?download=true)

## 在 Pixel 8 真机上运行

1. **电脑端**　请在 Windows x64 上下载压缩包。电脑预留 26 GiB，选择“全部解压”到本地 NTFS 磁盘，打开解压后的 \`ENIGMA-Pixel8\` 文件夹。请保留全部子文件夹，无需另装 Python、ADB 或下载权重。
2. **手机端**　预留 14 GiB 存储空间。在“设置 → 关于手机”找到“版本号（Build number）”，连续点按七次，必要时输入解锁密码。返回“设置 → 系统 → 开发者选项”，开启“USB 调试”。
3. **检查连接**　只连接一部 Pixel 8，使用可传输数据的 USB 线，保持手机解锁。双击电脑上的 **Start.cmd**，按 **2**。手机弹出“允许 USB 调试”时，仅对自己的电脑点“允许”。如首次显示未授权，再次打开菜单按 **2**。确认显示手机型号、可用空间和四项原生自测通过。
4. **开始训练**　再次双击 **Start.cmd**，按 **1**。首次会传输约 11.41 GiB，此后复用校验通过的文件。两步更新均由手机 CPU 完成。可在确认 USB 连接后让手机和电脑断网。保持 USB 连接，避免电脑休眠，等待终端显示报告路径。
5. **查看结果**　在电脑按下 **Win+R**，输入 \`%USERPROFILE%\ENIGMA-results\`，打开最新目录。检查 \`summary.json\` 里是否有两步结果，更新后的适配器在 \`trim\adapter\\`。待手机冷却后，按 **3** 可做完整对照。按 **4** 清理手机端文件，电脑结果保留。完成后可以关闭 USB 调试。

**找不到手机时**，请先更换数据线、解锁并重新授权。在 Windows 设备管理器查看设备，必要时安装 [Google USB 驱动](https://developer.android.com/studio/run/win-usb)。仅支持 ARM64、4 KiB 内存页的 Pixel 8。若手机过热，请先停止测试，冷却后再继续。

可在下载目录的 PowerShell 中运行下方命令，与上方校验文件核对。

\`\`\`powershell
Get-FileHash .\ENIGMA-Pixel8-Windows-x64.zip -Algorithm SHA256
\`\`\`

**当前验证范围**　已在 7,600 MiB 的 Android 14 x86-64 模拟器完成两步更新，训练进程峰值 PSS 从 2.770 GiB 降至 0.969 GiB。两步结束时的完整状态均与基线逐字节一致。Pixel 8 真机的速度、内存和数值结果仍待测试。

| Windows 菜单 | 终端命令 | 用途 |
| --- | --- | --- |
| 2 | `python3 -B run.py check` | 检查 Pixel 8、4 KiB 内存页、磁盘空间和 ARM64 数值自测 |
| 1 | `python3 -B run.py` | 默认运行最优图 trim，连续两步后导出适配器 |
| 3 | `python3 -B run.py compare` | 依次运行 plain 和 trim，各两步，并比较每一步的完整状态 |
| 4 | `python3 -B run.py clean` | 清理手机端输入、程序和验证文件 |

## 可选：从源码准备

在 Linux 或 WSL 的应用目录中运行下面两条命令。准备阶段需要 Python 3.10 以上、带 OpenMP 的 GCC 和约 32 GiB 可用磁盘。安装 [Android Platform-Tools](https://developer.android.com/tools/releases/platform-tools) 并让连接手机的电脑能运行 `adb`。通过 Hugging Face 克隆时请拉取 Git LFS 实际内容。

```bash
python3 -m pip install numpy==2.1.2 huggingface_hub==1.11.0
python3 -B run.py prepare --payload ./payload
```

已有固定版本的原始五个分片时，加上 `--model /path/to/Qwen3-8B` 即可完全离线准备。程序会核对原始分片和输出的 SHA-256。准备完成后可将整个应用目录连同 `payload` 复制到任意装好 Python 和 ADB 的 Windows 或 Linux 电脑上。GitHub 源码目录不包含权重和 Windows 工具链。上方的 Hugging Face 离线包已包含运行所需文件。

## 如何判断结果

- 默认结果目录为用户主目录下的 `ENIGMA-results`，每次单独建一个时间戳子目录。`trim/adapter` 内含 PEFT 配置和 504 个训练后 FP32 因子。
- **只有对照模式**会给出 `strict_comparison.matched`。两步各比较一次完整状态的 SHA-256、16 项损失、梯度范数、学习率和训练计数。任一步不符，程序返回失败。可加 `--keep-states` 保存完整状态。单独运行时该比较项为空。
- 查看 `seconds`、`peak_pss_gib`、`vmhwm_gib`、`read_gib`，并核对 `cold_start_observed` 和 `storage`。时间只统计训练更新。PSS 是进程采样值。系统未提供的计数器显示为空。内核读取计数无法直接代表闪存芯片的实际读取量。
- 基线需要更多内存。如系统中止进程，先让手机降温，检查存储和剩余内存，再单独运行选项 1。USB 中断后请重新连接，等已有训练退出再重试。已通过校验的输入可复用，每次训练从相同初态开始。

本版本固定使用两批短样本和原始 BF16 冻结权重。适合验证训练可行性、数值一致性和设备开销，暂不支持自定义数据或长程续训。具体训练配置、计时边界和构建方法见[英文说明](README.md)。
