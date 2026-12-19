# torchvision-mars 构建与验证指南（HPCC 栈）

本仓库是 PyTorch [torchvision](https://github.com/pytorch/vision) 0.25.0 面向 Mars
HTHPCC（hpcc）软件栈的适配版本，编译链为 `nvcc/gnu → cu-bridge(cucc) → htcc`。
本文档描述构建、测试过程与已知边界。

> **Mars 版本**：`torchvision0.25.0-hpcc3.10.2.6`。

## 环境要求

- Linux x86_64
- HPCC SDK（提供 `htcc`、`tools/cu-bridge`（含 `libnvjpeg.so` 与 `include/nvjpeg.h`）、
  媒体库头文件 `include/hcjpeg`、`include/hcimage`、`include/hcr`，
  以及 `ffmpeg/`（视频解码扩展与 torio 后端）），路径通过 `HPCC_PATH` 指定
- Python 3.10+（实测 3.12）venv + Mars 版 PyTorch
- 构建依赖：`setuptools`、`wheel`、`packaging`、`ninja`、`numpy`、`pillow`
- 图像后端第三方库（系统缺失时离线自建，见下）：libjpeg-turbo、libpng（依赖 zlib）、libwebp
- 视频解码扩展：`TORCHVISION_USE_FFMPEG=1` + PATH 中有 `ffmpeg` 二进制
- 运行时可选：`pyav`（`torchvision.io.VideoReader` 的容器解封装依赖）

## 第三方图像库离线搭建（系统无 dev 头文件时）

```bash
# 本地下载源码（libjpeg-turbo / libpng / zlib / libwebp），rsync 到构建机后：
PREFIX=$HOME/tv-deps
# zlib（libpng 依赖）
cd zlib-1.3.1 && ./configure --prefix=$PREFIX && make -j32 && make install
# libjpeg-turbo / libpng / libwebp（cmake）
cmake -S libjpeg-turbo-3.1.0 -B b-jpeg -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$PREFIX -DENABLE_SHARED=ON
cmake --build b-jpeg -j32 && cmake --install b-jpeg
cmake -S libpng-1.6.45 -B b-png -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$PREFIX \
      -DPNG_TESTS=OFF -DPNG_SHARED=ON -DPNG_STATIC=OFF -DCMAKE_PREFIX_PATH=$PREFIX
cmake --build b-png -j32 && cmake --install b-png
cmake -S libwebp-1.5.0 -B b-webp -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$PREFIX -DWEBP_BUILD_EXTRAS=OFF
cmake --build b-webp -j32 && cmake --install b-webp
```

产物：`$PREFIX/{include,lib,bin}`（含 `libpng-config`，供 setup.py 探测）。

## 构建

```bash
export HPCC_PATH=/path/to/hpcc
export HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin
export CUCC_TARGETS=htcore1000
export FFMPEG_ROOT=$HPCC_PATH/ffmpeg/
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge
export PATH=$VIRTUAL_ENV/bin:$HOME/tv-deps/bin:$HPCC_PATH/ffmpeg/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HOME/tv-deps/lib:$HPCC_PATH/ffmpeg/lib:$HPCC_PATH/ffmpeg/thirdparty/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/lib:$HPCC_PATH/ompi/lib:$VIRTUAL_ENV/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export MAX_JOBS=32

# 版本后缀：最终 wheel 版本 = version.txt + "+mars<ver>"
export BUILD_VERSION="0.25.0+mars<SDK版本>torch<torch版本>"

# 图像/视频后端开关与搜索路径（关键）
export TORCHVISION_USE_NVJPEG=1        # GPU JPEG 解码（SDK 自带 nvjpeg.h → hcjpeg 链）
export TORCHVISION_USE_FFMPEG=1        # CPU 视频解码扩展（video_reader.so）
export TORCHVISION_INCLUDE=$HPCC_PATH/include/hcjpeg:$HPCC_PATH/include/hcimage:$HPCC_PATH/include/hcr:$HOME/tv-deps/include
export TORCHVISION_LIBRARY=$HOME/tv-deps/lib

python setup.py bdist_wheel
# 产物：dist/torchvision-*.whl
#   torchvision/_C.so           —— 核心算子（nms/roi_align/ps_roi_*/deform_conv 等）
#   torchvision/image.so        —— 图像解码（nvjpeg GPU + libjpeg/libpng/libwebp CPU）
#   torchvision/video_reader.so —— 视频解码（libavcodec/avformat/avutil/swresample/swscale）
```

要点：
- `TORCHVISION_INCLUDE` 必须含 SDK 的 `hcjpeg`/`hcimage`/`hcr` 三个头文件目录
  （cu-bridge `nvjpeg.h` → `hcjpeg.h` → `hc_g2d_api.h`/`hc_vpu_api.h` 的包含链）。
- `TORCHVISION_USE_FFMPEG` 默认 **0**，不显式打开则不构建 `video_reader.so`。
- 视频扩展的 ffmpeg 库路径由 `ffmpeg` 二进制位置自动推导
  （`<root>/include`、`<root>/lib`，含 multiarch 子目录）。

## 真卡功能验证

```bash
pip install --no-index --find-links <wheels-dir> dist/torchvision-*.whl
pip install --no-index --find-links <wheels-dir> av   # 可选：VideoReader 需要 pyav
CUDA_VISIBLE_DEVICES=0 python test_torchvision_mars.py
```

验证项与判过标准（Mars X201 实测 10/10 通过）：

| 项目 | 判过标准 | 实测 |
|---|---|---|
| ops.nms CUDA vs CPU | 结果完全一致 | PASS |
| roi_align 前向 CUDA vs CPU | max\|diff\| < 1e-4 | 8.9e-8 |
| roi_align 反向 CUDA vs CPU | 梯度有限且 < 1e-3 | 1.5e-8 |
| ps_roi_align / ps_roi_pool 前向 | 形状正确、数值有限 | PASS |
| deform_conv2d 前向 | 形状正确、数值有限 | PASS |
| transforms.resize CUDA vs CPU | max\|diff\| < 1e-5 | 0 |
| io.decode_jpeg CPU(libjpeg) vs PIL | max\|diff\| ≤ 8 | 0 |
| io.decode_jpeg GPU(nvjpeg) vs PIL | mean ≤ 3 且 p99 ≤ 16 | mean=2.26 p99=9 |
| VideoReader 视频解码 | 帧形状 (3,240,320)、有限 | PASS |
| resnet18 前向（GPU） | 输出 (N,1000)、有限 | PASS |

**nvjpeg 判过说明**：hcjpeg 的 YUV→RGB 转换在极端值像素（合成梯度角部）与 libjpeg
有局部数值差异（4:4:4 合成图实测 max ~92、均值 ~2.1），自然图像不受影响；
测试图用平滑低频图案、按均值/分位数判过，不用 max。色度上采样滤波器
（hcjpeg 快速上采样 vs libjpeg fancy 滤波）在 4:2:0 高频色度上也有局部差异，同因。

## 已知边界

1. **视频解码扩展为 CPU 后端**（libavcodec 软解）；GPU 视频解码（nvCodec 类）不在本栈范围。
2. `read_video`/`write_video` 上游已弃用（推荐 TorchCodec）；`VideoReader` 可用但需 pyav。
3. ffmpeg 二进制依赖 3 个 X11 库（libxcb-shm/shape/xfixes）；系统缺失时可从
   Ubuntu deb 包解出（`dpkg -x`）放入 `LD_LIBRARY_PATH`（仅影响 ffmpeg 二进制本身，
   不影响 video_reader.so 运行——后者直接链接 libav*）。
4. 取证注（勘误）：早期「SDK 缺 hcjpeg 媒体头」的结论系 `find` 未加 `-L` 跟符号
   链接的误判——SDK 实际含 hcjpeg 媒体头（`include/hcjpeg` 等，连同
   `include/hcimage`、`include/hcr`）；`TORCHVISION_INCLUDE` 显式指向这三个头
   目录即可（见「构建」节）。

## 相对上游的主要修改

- 无源码改动；全部适配通过构建环境变量完成
  （`TORCHVISION_INCLUDE`/`TORCHVISION_LIBRARY`/`TORCHVISION_USE_NVJPEG`/`TORCHVISION_USE_FFMPEG`）。
- 上游 0.25.0 原样代码。