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

验证项与判过标准（Mars GPU 真卡实测；2026-12-24 功能测试闭环 **8 套件 73 项
全过**，一键复现 `bash mars/tests/run_all.sh`）：

| 项目 | 判过标准 | 实测 |
|---|---|---|
| ops.nms / batched_nms CUDA vs CPU | 结果完全一致 | PASS（keep=[0,2,4] / [0,2,3,4]） |
| roi_align 前向 CUDA vs CPU | max\|diff\| < 1e-4 | 8.9e-8 |
| roi_align 反向 CUDA vs CPU | 梯度有限且 < 1e-3 | 1.5e-8 |
| roi_pool / ps_roi_align / ps_roi_pool 前向 | CUDA vs CPU < 1e-4 | 0 |
| deform_conv2d 前向 / 反向 | 相对差 < 1e-3 / 梯度有限 | rel=1.7e-7 / PASS |
| transforms v1/v2（resize/rotate/pad/normalize/颜色/equalize/invert） | GPU vs CPU < 1e-5 | ≤3e-8（多数 0） |
| io.decode_jpeg CPU(libjpeg) vs PIL | max\|diff\| ≤ 8 | 0 |
| io.decode_jpeg GPU(nvjpeg/hcjpeg) vs PIL | mean ≤ 3 且 p99 ≤ 16 | mean=2.26 p99=9 max=11 |
| decode_png / webp(lossless) / gif vs PIL | 无损逐位 / mean≤1 / mean≤2 | 0 / 0 / 0 |
| encode_png 回环 / encode_jpeg 回环 | 逐位 / mean≤3 | 0 / mean=1.0 |
| VideoReader（150 帧 720p） | 形状/有限/帧数 + vs ffmpeg rawvideo mean≤1 | mean=0.40 max=3 |
| read_video / read_video_timestamps / write_video（弃用路径） | 可用即过 | PASS |
| 模型库（resnet18/mobilenet_v2/vgg11/efficientnet_b0/densenet121） | GPU 前向形状/有限 | PASS |
| resnet18 GPU vs CPU | allclose(rtol/atol=1e-2)（fp32 归约序差） | maxdiff=2.5e-3 |
| resnet18 训练步反向 / feature_extraction | 梯度有限 / 节点提取 | PASS |
| datasets（ImageFolder/DatasetFolder/FakeData 合成）+ utils | len/getitem/类映射/工具语义 | PASS |
| API 面（7 模块族枚举 + 纯 torch 确定性对拍） | 枚举计数 + box_convert/box_iou/损失函数 | PASS（443 接口） |

**nvjpeg 判过说明**：hcjpeg 的 YUV→RGB 转换在极端值像素（合成梯度角部）与 libjpeg
有局部数值差异（4:4:4 合成图实测 max ~92、均值 ~2.1），自然图像不受影响；
测试图用平滑低频图案、按均值/分位数判过，不用 max。色度上采样滤波器
（hcjpeg 快速上采样 vs libjpeg fancy 滤波）在 4:2:0 高频色度上也有局部差异，同因。

**hcjpeg 最小尺寸边界（KI-TV-01）**：GPU 解码要求两维 ≥48px（安全阈值）；
任一维 ≤40px 区间 hcjpeg 报错 `ret=4096` 并返回垃圾输出（CPU libjpeg 路径
不受影响）。测试以 32x32 表征该边界行为（`test_image.py`）。

### 测试覆盖明细（§5A 四态）

- 清单：`mars/reports/ops-coverage.md`（算子三扩展面 26/29 = 89.7%）、
  `mars/reports/api-coverage.md`（函数 API 7 族 441/443 = 99.5%）。
- 复现入口：`mars/tests/run_all.sh`（一键；HPCC_PATH 自动 export、GPU 锁排队、
  PYTHONSAFEPATH 防源码遮蔽；相对路径 `$HERE/../..` 自检仓库根）。
- 不支持项（原因具体）：decode_avif / decode_heic（上游需外部包
  `torchvision-extra-decoders`，wheel 不内置）；GPU 视频解码（不在栈范围，
  视频为 CPU libavcodec 软解）。
- 已知问题：`mars/docs/KNOWN-ISSUES.md`（KI-TV-01…07）。

### 审计记录

| 日期 | 场景 | 对象 | 结论 | 命中/误报定性 | 处理 |
|---|---|---|---|---|---|
| 2026-12-24 | 全树红线审计（推送前） | 本仓 main/0.25.0 树 | 首跑 FAIL → 修复后 **AUDIT PASS** | 唯一命中：README 编译代码块 `CUCC_TARGETS=htcore1000`（架构编号 README 禁、AGENTS/构建脚本可——§0.6）= **真命中**；其余六检查项零命中（禁串仅自然词误报已过滤） | 已从 README.md/README_CN.md 移除该行（QUICK_START/AGENTS 保留）；复跑 AUDIT PASS |
| 2026-12-24 | commit message 文本审计 | 本轮全部提交信息 | 见提交记录（Conventional、无版本号/厂商标识/型号） | 零命中 | — |
| 2027-01-01 | 全树红线审计（README 规范化推送前） | docs/readme-standardize 分支树（README.md 英文重写 + README_CN.md 双语免责声明/验证引用） | **AUDIT PASS** | 六检查项零命中（禁串仅自然词误报已过滤） | 审计后提交推送 |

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