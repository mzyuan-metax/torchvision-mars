# torchvision-mars

[中文版](README_CN.md)

## 1. 概述

**torchvision** is the computer-vision library of PyTorch: popular datasets,
model architectures, and common image transformations. This repository is the
**Mars HTHPCC (hpcc) port** of torchvision: the upstream algorithms and
interfaces are preserved as-is, adapted to the hpcc toolchain (`htcc` compiler
+ `cu-bridge` CUDA compatibility layer) through build-time environment
configuration only — **zero source-code changes** — and verified on real Mars
GPUs.

> Upstream source: [pytorch/vision](https://github.com/pytorch/vision)
> (BSD-3-Clause).

### 版本

| 上游版本 | 分支 | 状态 | 要点 |
|---|---|---|---|
| 0.25.0 | `main` / `0.25.0` | ✅ 真卡验证 | 零源码改动；三扩展产物（`_C` / `image` / `video_reader`）；功能测试 73/73 |

## 2. 特性

**支持**：

- 上游原样代码、零源码改动——全部适配经构建环境变量完成（后端开关与搜索路径）；
- 核心算子：nms / batched_nms / roi_align / roi_pool / ps_roi_align /
  ps_roi_pool / deform_conv2d（GPU 内核路径与 CPU 参考一致）；
- 图像编解码：GPU JPEG（SDK hcjpeg 链）+ libjpeg/libpng/libwebp/gif CPU 后端 +
  JPEG/PNG 编码；
- 视频解码扩展：libavcodec CPU 软解（`video_reader`，含 VideoReader 与弃用路径
  read_video/write_video）；
- 模型库前向（resnet/mobilenet/vgg/efficientnet/densenet 等 85 个公开构造器，
  GPU 验证 5 个代表模型）、transforms v1/v2、datasets（本地构造）、utils。

**不支持 / 已知限制**：

- `decode_avif` / `decode_heic`：上游设计需外部包 `torchvision-extra-decoders`
  （wheel 不内置；离线环境不可用）；
- GPU 视频解码不在本栈范围（视频解码为 CPU libavcodec 软解）；
- `read_video`/`write_video` 上游已弃用（推荐 TorchCodec）；`VideoReader` 需 pyav；
- GPU JPEG 解码要求图像两维 ≥48px（hcjpeg 最小尺寸边界，小图走 CPU 路径）；
- nvjpeg 的 YUV→RGB 转换与色度上采样在合成极端值像素上与 libjpeg 有局部数值
  差异（自然图像不受影响，判过口径见 AGENTS.md）。

## 3. 功能

核心能力：检测/分割常用 GPU 算子（NMS 系列、ROI 池化系列、可变形卷积）、图像
编解码（GPU JPEG 加速 + 多格式 CPU 后端）、视频帧解码、模型库与数据变换管线。

**测试覆盖**（清单见 [mars/reports/](mars/reports/)，一键复现
`bash mars/tests/run_all.sh`）：

- 算子：三扩展面 26/29 支持（89.7%）——`_C` 视觉算子 9/9、image 编解码 13/15、
  video_reader 4/5；不支持项为 decode_avif/heic（上游外部包）与 GPU 视频解码
  （不在栈范围）；
- 函数 API：7 模块族 441/443 接口（99.5%）——功能验证实测 61 项 + 纯 Python/torch
  编排面间接覆盖 380 项；不支持 2 项（同上 avif/heic）。

## 4. 提示词

```text
将 pytorch/vision（version.txt 所示版本）移植到 Mars HTHPCC：零源码改动，
全部适配经构建环境变量（TORCHVISION_USE_NVJPEG=1、TORCHVISION_USE_FFMPEG=1、
TORCHVISION_INCLUDE 含 SDK hcjpeg/hcimage/hcr 头链、TORCHVISION_LIBRARY 指向
离线自建图像库）；编译链 nvcc/gnu→cu-bridge→htcc；产物三扩展 _C/image/
video_reader；真机 Mars GPU 上跑 mars/tests/run_all.sh 全量功能测试（GPU 排队锁）。
```

完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)。

## 5. 编译

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge
export TORCHVISION_USE_NVJPEG=1
export TORCHVISION_USE_FFMPEG=1
export TORCHVISION_INCLUDE=$HPCC_PATH/include/hcjpeg:$HPCC_PATH/include/hcimage:$HPCC_PATH/include/hcr:$HOME/tv-deps/include
export TORCHVISION_LIBRARY=$HOME/tv-deps/lib
python setup.py bdist_wheel
```

详细环境、第三方图像库离线自建与注意事项见 [mars/QUICK_START.md](mars/QUICK_START.md)
与 [AGENTS.md](AGENTS.md)。

## 6. 验证

```bash
pip install --no-index --find-links <wheels-dir> dist/torchvision-*.whl
pip install --no-index --find-links <wheels-dir> av   # 可选：VideoReader 需要
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
```

## 7. 运行（Demo）

```python
import torch
from torchvision.io import decode_jpeg
from torchvision import ops

img = decode_jpeg(torch.frombuffer(open("a.jpg", "rb").read(), dtype=torch.uint8),
                  device="cuda")
keep = ops.nms(boxes, scores, iou_threshold=0.5)
```

Demo 案例（GPU 解码→transforms→resnet18 前向→nms 后处理端到端管线）见
[mars/samples/README.md](mars/samples/README.md)。

## 8. Requirements

- **硬件**：Mars GPU
- **软件门槛**：HTHPCC SDK ≥ 3.10.2.6；驱动与 `/opt/hpcc` 工具链就绪
- **关键依赖**：

| 依赖 | 版本/口径 |
|---|---|
| PyTorch（Mars 构建） | 2.13 线（版本口径见 AGENTS.md） |
| Python | 3.12（实测） |
| pillow / numpy | 11.3.0 / 2.2.6 |
| av（pyav，可选） | 15.1.0（VideoReader 运行依赖） |
| 图像后端库 | libjpeg-turbo / libpng / libwebp / zlib（系统缺 dev 头时离线自建） |

依赖文件 [mars/requirements.txt](mars/requirements.txt)；安装脚本
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)（离线感知）。

## 9. Release 情况

各版本以 tag 发布（当前 `v0.25.0`），预编译 wheel 见附件；见
[Releases](../../releases) 页。许可：BSD-3-Clause（上游 LICENSE，上游引用
bibtex 见 [CITATION.cff](CITATION.cff)）。

## 免责声明

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.