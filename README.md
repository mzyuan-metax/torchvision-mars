# torchvision-mars

## 概述

**torchvision** 是 PyTorch 的计算机视觉库：提供数据集、模型架构与常用图像变换。本仓是 torchvision 的 **Mars HTHPCC（hpcc）源码移植版**：保持 torchvision 算法与接口，完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的适配，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[pytorch/vision](https://github.com/pytorch/vision)（BSD-3-Clause）。
> **Mars 版本**：`torchvision0.25.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 上游原样代码、无源码改动——全部适配经构建环境变量完成（后端开关与搜索路径）；
- 核心算子：nms / roi_align / ps_roi_align / ps_roi_pool / deform_conv2d 等（GPU 与 CPU 参考一致）；
- 图像解码：GPU JPEG（SDK nvjpeg 兼容链）+ libjpeg/libpng/libwebp CPU 后端；
- 视频解码扩展：libavcodec CPU 软解（`video_reader`）；
- 模型前向（如 resnet18，GPU）与 transforms 路径真卡验证通过。

**不支持 / 已知限制**：
- GPU 视频解码（nvCodec 类）不在本栈范围（视频解码扩展为 CPU 后端）；
- `read_video`/`write_video` 上游已弃用（推荐 TorchCodec）；`VideoReader` 可用但需 pyav；
- nvjpeg 的 YUV→RGB 转换与色度上采样在合成极端值像素上与 libjpeg 有局部数值差异（自然图像不受影响，判过口径见 AGENTS.md）。

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.25.0 | 当前基线 |
| `0.25.0` | 0.25.0 | 同版本线历史分支 |

## 编译

前置条件：HPCC SDK（`htcc` + cu-bridge + 媒体头文件 + ffmpeg）+ Mars 版 PyTorch venv + 图像后端第三方库（系统缺失时离线自建，见 AGENTS.md）。

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge
python setup.py bdist_wheel
```

完整构建环境、依赖与实机注意事项（含图像/视频后端开关、`TORCHVISION_INCLUDE`/`TORCHVISION_LIBRARY` 等环境变量全量配置）见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
CUDA_VISIBLE_DEVICES=0 python test_torchvision_mars.py
```

测试条件：Mars GPU 真卡；`VideoReader` 项需 pyav。算子、变换与图像/视频解码各项验证全部通过、与参考实现精度内一致（逐项判过标准与实测数据见 [AGENTS.md](AGENTS.md)）。

## 运行

- 使用形态：安装 wheel 后以 `import torchvision` 使用（ops / transforms / io / models）。
- 验证脚本与判过标准见 [AGENTS.md](AGENTS.md)「真卡功能验证」节。
- 算子性能：未开展专项基准（如实标注）。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD-3-Clause，保留上游许可证）。本库是下载和准备公共数据集的工具库，不托管或分发这些数据集；预训练模型可能有各自的许可条款，使用者需自行确认使用权限。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
