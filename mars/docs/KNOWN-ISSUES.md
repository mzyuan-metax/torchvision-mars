# KNOWN-ISSUES — 已知问题与规避

> 与「不支持项」（能力缺口，见 `../reports/`）分开记录。每条：现象 → 根因 →
> 规避 → 影响版本 → 是否上游缺陷 → 状态。

## KI-TV-01 hcjpeg GPU JPEG 解码最小尺寸边界（已定界）

- **现象**：`decode_jpeg(data, device="cuda")` 对**任一维 < ~44px** 的 JPEG 返回
  垃圾输出（与参考 mean 差 ~85-104），伴随 hcjpeg 报错 `Error ret = 4096`；
  两维均 ≥48px 时解码正常（48x48 起全尺寸段实测通过，含 50x50/47x64/64x47 等
  非 16 对齐尺寸——非对齐约束，纯尺寸下限）。CPU 路径（libjpeg）全尺寸精确，
  不受影响。
- **实测边界**（平滑合成图、quality=95、2026-12-24 真机）：
  - BAD：16x16 / 24x24 / 32x32 / 40x40 / 64x32 / 64x40 / 80x36 / 80x40 / 96x32
    等（任一维 ≤40）；
  - OK：47x48 起（两维 ≥~44-48 区间），48x48 / 50x50 / 64x47 / 64x48 / 以上全过。
- **根因**：hcjpeg（SDK 媒体库）内部 tile/缓冲对最小图像尺寸有约束；cu-bridge
  nvjpeg 外观层未透传该约束的错误码（返回垃圾而非抛错）。
- **规避**：GPU 解码前检查 `min(H,W) ≥ 48`（安全阈值），小图走 CPU 路径或 PIL。
- **影响版本**：0.25.0 + SDK 3.10.2.6 线；SDK 换代须复测（PROMPT.md 复核清单⑤）。
- **是否上游缺陷**：否（SDK 媒体库行为；上游 nvjpeg 路径在 CUDA 栈无此约束）。
- **状态**：已定界（测试表征入 `mars/tests/test_image.py`「hcjpeg min-size
  boundary」项）。**反哺去向**：项目技能 `mars-hpcc-torchvision` + 平台技能
  `mars-hpcc-dev-libraries`（hcJPEG 条目）候选。

## KI-TV-02 libhtomp.so 运行解析（非交互 shell）

- **现象**：非交互 ssh shell 不读 `~/.bashrc`，直接 import torchvision 报
  `OSError: libhtomp.so: cannot open shared object file`。
- **根因**：mars 扩展 wheel RUNPATH 指向构建机路径；`libhtomp.so` 实在
  `$HPCC_PATH/htgpu_llvm/lib`。
- **规避**：`LD_LIBRARY_PATH` 加入 `$HPCC_PATH/htgpu_llvm/lib`（env.sh 已含；
  且 `HPCC_PATH` 必须先于 `import torch`）。
- **影响版本**：所有 mars 扩展 wheel（跨项目共性）。**状态**：已规避。
- **反哺去向**：平台技能 `mars-hpcc-offline-build`（运行环境坑节，已有条目——
  本项目复现计数 +1）。

## KI-TV-03 ffmpeg 二进制 X11 xcb 库依赖

- **现象**：真机 ffmpeg 二进制（系统/SDK 同）报
  `libxcb-shm.so.0: cannot open shared object file`。
- **根因**：ffmpeg 链接 X11 xcb 库，库仅存在于 miniconda 目录。
- **规避**：`bin/ffmpeg` wrapper 局部注入
  `LD_LIBRARY_PATH=<miniconda>/lib`（不污染全局；仅影响 ffmpeg 二进制本身，
  **不影响 video_reader.so**——后者直接链接 libav*）。
- **影响版本**：0.25.0 真机环境。**状态**：已规避（wrapper 入 env 体系）。

## KI-TV-04 历史 wheel 缺 video_reader 扩展（产物完整性）

- **现象**：早期发布的 wheel（2026-11 批次）仅含 `_C.so` + `image.so`，
  缺 `video_reader.so`——`TORCHVISION_USE_FFMPEG` 未显式置 1（上游默认 0）。
- **根因**：构建开关缺省值 + 产物完整性无门禁。
- **规避**：构建必显式 `TORCHVISION_USE_FFMPEG=1`；装后核验三 .so 齐备
  （`mars/tests/test_env_probe.py` 首三项即此门禁）。
- **影响版本**：2026-11 批次 wheel。**状态**：已规避（完整三扩展 wheel 已发布
  于验证环境；新构建按 QUICK_START 口径）。

## KI-TV-05 VideoReader 元数据不全（pyav mpeg4 容器）

- **现象**：`VideoReader.get_metadata()` 对 mpeg4 容器返回
  `video_width/height/fps/num_frames = None`（帧数据本身正常）。
- **根因**：pyav 对 mpeg4-in-mp4 的流元数据探测限制（容器/编码组合相关）。
- **规避**：判过口径以**帧数据**为准（形状/有限/帧数/与 ffmpeg rawvideo 参考
  对拍），元数据为信息项不判过。
- **影响版本**：0.25.0 + pyav 15.1.0。**是否上游缺陷**：否（pyav 侧行为）。
- **状态**：已定界（测试口径已按此固化）。

## KI-TV-06 resnet18 GPU vs CPU fp32 归约顺序差（非缺陷）

- **现象**：随机权重 resnet18 GPU vs CPU 输出 maxdiff ~2.5e-3。
- **根因**：GPU/CPU 卷积归约顺序不同（fp32 深层网络固有），非数值缺陷。
- **规避**：对拍容差 rtol/atol=1e-2（测试固化）；训练用途无影响。
- **状态**：已定界（记录为判过口径，非问题）。

## KI-TV-07 需联网下载的数据集离线不可用（环境约束）

- **现象**：CIFAR10/COCO/ImageNet 等需下载的数据集类在 air-gapped 环境不可实例化。
- **根因**：无网络（环境约束，非移植缺口）。
- **规避**：本地构造数据集（ImageFolder/DatasetFolder/FakeData 合成目录，
  `test_datasets_utils.py` 已覆盖）；下载类数据集不计入支持面缺口。
- **状态**：如实记录（环境约束）。