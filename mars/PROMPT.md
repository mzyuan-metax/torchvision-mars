# PROMPT — torchvision-mars 移植提示词（完整版）

> 结构化移植任务文档（非技能）。根 README「提示词」节为精简版；本文件为完整口径。
> 维护技能：`mars-hpcc-torchvision`（项目专属）+ `mars-hpcc-offline-build`（编译底座）。

## 任务定义

将 pytorch/vision（上游版本见 version.txt）移植到 Mars HTHPCC（hpcc）软件栈：
**零源码改动**——上游树原样，全部适配经构建环境变量完成
（`TORCHVISION_INCLUDE` / `TORCHVISION_LIBRARY` / `TORCHVISION_USE_NVJPEG` /
`TORCHVISION_USE_FFMPEG`）。编译链 `nvcc/gnu → cu-bridge(cucc) → htcc`。

## 环境检测

```bash
ls /opt/hpcc/include/hcjpeg /opt/hpcc/include/hcimage /opt/hpcc/include/hcr  # 媒体头链
ls /opt/hpcc/tools/cu-bridge/include/nvjpeg.h /opt/hpcc/tools/cu-bridge/lib*/*nvjpeg*
ls /opt/hpcc/ffmpeg/{bin,lib}
ht-smi | tail -12   # GPU 空闲确认
```

## 依赖准备（离线）

1. Mars 版 torch wheel（基线 2.13 线）+ Python 3.12 venv；
2. 构建依赖：setuptools / wheel / packaging / ninja / numpy / pillow；
3. 图像后端库（系统无 dev 头时自建到 `$HOME/tv-deps`）：
   zlib → libjpeg-turbo → libpng → libwebp；
4. 可选运行依赖：`av`（pyav，VideoReader 容器解封装）。

## 编译（关键开关）

```bash
export TORCHVISION_USE_NVJPEG=1   # GPU JPEG：SDK nvjpeg.h → hcjpeg.h → hc_g2d_api/hc_vpu_api 链
export TORCHVISION_USE_FFMPEG=1   # 视频解码扩展（默认 0！不打开则无 video_reader.so）
export TORCHVISION_INCLUDE=$HPCC_PATH/include/hcjpeg:$HPCC_PATH/include/hcimage:$HPCC_PATH/include/hcr:$HOME/tv-deps/include
export TORCHVISION_LIBRARY=$HOME/tv-deps/lib
export BUILD_VERSION="<上游版本>+mars<SDK版本>torch<torch版本>"
python setup.py bdist_wheel       # 共享机：taskset -c 0-7 nice -n 10 + 低 MAX_JOBS
```

产物三扩展：`_C.so`（视觉算子）/ `image.so`（编解码）/ `video_reader.so`（视频解码）。

## 验证（判过口径）

- 算子：nms/batched_nms CUDA vs CPU 完全一致；roi_align 前向 <1e-4 / 反向 <1e-3；
  roi_pool/ps_roi_* 前向 CPU 对拍 <1e-4；deform_conv2d 前向相对差 <1e-3 + 梯度有限；
- 图像：decode_jpeg CPU(libjpeg) vs PIL max≤8；GPU(nvjpeg/hcjpeg) vs PIL
  **mean≤3 且 p99≤16**（hcjpeg YUV→RGB 极端值像素局部差异——测试图用平滑低频
  图案、不用 max）；decode_png 无损逐位；encode_png 回环逐位；
- **hcjpeg 最小尺寸边界（KI-TV-01）**：两维 ≥48 安全；<44 区间 GPU 解码降级
  （ret=4096 垃圾输出），CPU 路径不受影响；
- 视频：VideoReader 帧形状/有限/帧数；vs ffmpeg rawvideo 参考（同 SDK libav*）
  mean≤1；read_video（弃用路径）可用即过；
- 模型：代表模型 GPU 前向形状/有限 + resnet18 GPU vs CPU（fp32 归约序差，
  rtol/atol=1e-2）+ 训练步梯度有限。

一键复现：`bash mars/tests/run_all.sh`（HPCC_PATH 自动 export、GPU 锁排队、
PYTHONSAFEPATH 防源码遮蔽）。

## 已知边界

1. 视频解码为 CPU 后端（libavcodec 软解）；GPU 视频解码不在栈范围；
2. read_video/write_video 上游已弃用（推荐 TorchCodec）；VideoReader 需 pyav；
3. ffmpeg 二进制依赖 3 个 X11 库——wrapper 注入（见 ENV.md）；
4. hcjpeg 小图（<48px 维）GPU 解码降级——KI-TV-01。

## SDK 换代复核清单

① cu-bridge libnvjpeg.so/nvjpeg.h；② hcjpeg/hcimage/hcr 头链；③ ffmpeg/ 目录
结构（bin/lib/thirdparty/lib）；④ 重跑 `mars/tests/run_all.sh` 全量作门禁；
⑤ 重测 hcjpeg 最小尺寸边界（KI-TV-01 是否变化）。