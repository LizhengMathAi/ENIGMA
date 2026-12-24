# 在 Pixel 8 上离线微调 Qwen3-8B

手机完成两次连续的 LoRA 参数更新，电脑通过 USB 发送输入并收回更新后的适配器和测量结果。只需要在电脑上运行启动程序，手机无需 root、Python 或 PyTorch。

**当前验证范围**　已在 7,600 MiB 的 Android 14 x86-64 模拟器完成两步更新，训练进程峰值 PSS 从 2.770 GiB 降至 0.969 GiB。两步结束时的完整状态均与基线逐字节一致。Pixel 8 真机的速度、内存和数值结果仍待测试。

## 已有准备好的离线包

1. 把整个文件夹放在 **连接手机的电脑** 上。若使用 Windows 离线压缩包，先完整解压，保留 `payload`、`tools`、`bin` 和 `data` 等目录。远程终端只能直接访问远端主机连接的 USB 设备。
2. 在手机上预留至少 **14 GiB 存储空间**，开启开发者选项里的 USB 调试，用数据线连接，解锁并同意调试授权。只连接这一部 Pixel 8。测试时保持电脑唤醒，关闭其他高负载应用。需要验证离线运行时可自行断网。
3. Windows 双击 **Start.cmd**，先选 **2** 检查设备。四项原生自测通过后，再次打开并选 **1**。首次会传输 11.41 GiB，以后会核验并复用已传好的文件。运行时请保持 USB 连接。
4. 终端会显示两步进度和结果目录。查看 `summary.json` 与 `trim/adapter/`。若要核验严格一致性，待手机冷却后再选 **3**。选 **4** 可以清除本应用放在手机上的文件，电脑端结果保留。

| Windows 菜单 | 终端命令 | 用途 |
| --- | --- | --- |
| 2 | `python3 -B run.py check` | 检查 Pixel 8、4 KiB 内存页、磁盘空间和 ARM64 数值自测 |
| 1 | `python3 -B run.py` | 默认运行最优图 trim，连续两步后导出适配器 |
| 3 | `python3 -B run.py compare` | 依次运行 plain 和 trim，各两步，并比较每一步的完整状态 |
| 4 | `python3 -B run.py clean` | 清理手机端输入、程序和验证文件 |

## 从公开仓库准备

在 Linux 或 WSL 的应用目录中运行下面两条命令。准备阶段需要 Python 3.10 以上、带 OpenMP 的 GCC 和约 32 GiB 可用磁盘。安装 [Android Platform-Tools](https://developer.android.com/tools/releases/platform-tools) 并让连接手机的电脑能运行 `adb`。通过 Hugging Face 克隆时请拉取 Git LFS 实际内容。

```bash
python3 -m pip install numpy==2.1.2 huggingface_hub==1.11.0
python3 -B run.py prepare --payload ./payload
```

已有固定版本的原始五个分片时，加上 `--model /path/to/Qwen3-8B` 即可完全离线准备。程序会核对原始分片和输出的 SHA-256。准备完成后可将整个应用目录连同 `payload` 复制到任意装好 Python 和 ADB 的 Windows 或 Linux 电脑上。公开仓库不包含模型权重或 Windows 工具链。

## 如何判断结果

- 默认结果目录为用户主目录下的 `ENIGMA-results`，每次单独建一个时间戳子目录。`trim/adapter` 内含 PEFT 配置和 504 个训练后 FP32 因子。
- **只有对照模式**会给出 `strict_comparison.matched`。两步各比较一次完整状态的 SHA-256、16 项损失、梯度范数、学习率和训练计数。任一步不符，程序返回失败。可加 `--keep-states` 保存完整状态。单独运行时该比较项为空。
- 查看 `seconds`、`peak_pss_gib`、`vmhwm_gib`、`read_gib`，并核对 `cold_start_observed` 和 `storage`。时间只统计训练更新。PSS 是进程采样值。系统未提供的计数器显示为空。内核读取计数无法直接代表闪存芯片的实际读取量。
- 基线需要更多内存。如系统中止进程，先让手机降温，检查存储和剩余内存，再单独运行选项 1。USB 中断后请重新连接，等已有训练退出再重试。已通过校验的输入可复用，每次训练从相同初态开始。

本版本固定使用两批短样本和原始 BF16 冻结权重。适合验证训练可行性、数值一致性和设备开销，暂不支持自定义数据或长程续训。具体训练配置、计时边界和构建方法见[英文说明](README.md)。
