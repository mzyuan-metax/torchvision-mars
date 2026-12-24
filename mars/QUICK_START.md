# QUICK_START — torchvision-mars 编译 / 验证 / 运行

根 README 的「编译 / 验证 / 运行」三节只保留可复制代码块；完整步骤、环境与
注意事项以本文件为准。

## 1. 环境前置

- Linux x86_64 + Mars GPU（泛称；型号见运行环境，不在仓库文本出现）
- HTHPCC SDK（`/opt/hpcc`）：`htcc` + `tools/cu-bridge`（含 `libnvjpeg.so` 与
  `include/nvjpeg.h`）+ 媒体头 `include/hcjpeg`、`include/hcimage`、`include/hcr`
  + `ffmpeg/`（bin/lib/thirdparty/lib）
- Python 3.12 venv + Mars 版 PyTorch（基线 2.13 线）
- 图像后端第三方库（系统无 dev 头时离线自建到 `$HOME/tv-deps`）：
  zlib → libjpeg-turbo → libpng → libwebp（cmake 口径见 AGENTS.md）
- 构建依赖：setuptools / wheel / packaging / ninja / numpy / pillow
- 运行可选：`av`（pyav，`torchvision.io.VideoReader` 容器解封装依赖）

环境变量全量配置（HPCC_PATH 必须先于 import torch）：

```bash
export HPCC_PATH=/opt/hpcc
export HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin
export CUCC_TARGETS=htcore1000
export FFMPEG_ROOT=$HPCC_PATH/ffmpeg/
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge
export PATH=$VIRTUAL_ENV/bin:$HOME/tv-deps/bin:$HPCC_PATH/ffmpeg/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HOME/tv-deps/lib:$HPCC_PATH/ffmpeg/lib:$HPCC_PATH/ffmpeg/thirdparty/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/lib:$HPCC_PATH/ompi/lib:$VIRTUAL_ENV/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export MAX_JOBS=32   # 共享机建议限核：taskset -c 0-7 nice -n 10 + MAX_JOBS=8
```

## 2. 编译（三扩展产物）

```bash
export BUILD_VERSION="<上游版本>+mars<SDK版本>torch<torch版本>"
export TORCHVISION_USE_NVJPEG=1        # GPU JPEG（SDK nvjpeg.h → hcjpeg 链）
export TORCHVISION_USE_FFMPEG=1        # 视频解码扩展 video_reader.so（默认 0！）
export TORCHVISION_INCLUDE=$HPCC_PATH/include/hcjpeg:$HPCC_PATH/include/hcimage:$HPCC_PATH/include/hcr:$HOME/tv-deps/include
export TORCHVISION_LIBRARY=$HOME/tv-deps/lib
python setup.py bdist_wheel
# 产物 dist/torchvision-*.whl：
#   torchvision/_C.so            核心算子（nms/roi_align/ps_roi_*/deform_conv 等）
#   torchvision/image.so         图像编解码（nvjpeg GPU + libjpeg/libpng/libwebp CPU）
#   torchvision/video_reader.so  视频解码（libavcodec/avformat/avutil/swresample/swscale）
```

要点：
- `TORCHVISION_INCLUDE` 必须含 SDK 的 `hcjpeg`/`hcimage`/`hcr` 三个头文件目录
  （cu-bridge `nvjpeg.h` → `hcjpeg.h` → `hc_g2d_api.h`/`hc_vpu_api.h` 包含链）。
- `TORCHVISION_USE_FFMPEG` 默认 **0**——不显式打开则不构建 `video_reader.so`
  （历史 wheel 缺失该扩展即此因；三扩展齐备才算完整产物）。
- 视频扩展的 ffmpeg 库路径由 PATH 中 `ffmpeg` 二进制位置自动推导
  （`<root>/include`、`<root>/lib`，含 multiarch 子目录）。
- 编译限核：共享真机用 `taskset -c 0-7 nice -n 10` + 较低 `MAX_JOBS`；
  长构建用 `nohup ... & disown` + 日志轮询，避免 ssh 长连接中断。

## 3. 安装

```bash
pip install --no-index --find-links <wheels-dir> dist/torchvision-*.whl
pip install --no-index --find-links <wheels-dir> av   # 可选：VideoReader 需要
```

运行时库解析：mars 扩展 wheel 的 RUNPATH 指向构建机路径，`libhtomp.so` 等在
`$HPCC_PATH/htgpu_llvm/lib`——非交互 shell 需把该目录加入 `LD_LIBRARY_PATH`
（见 `env.sh` 样例与 AGENTS.md 已知问题）。

## 4. 验证（功能测试）

```bash
# 一键 runner（自动 export HPCC_PATH；GPU 锁排队；相对路径自检）
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
```

覆盖：环境探针（三扩展 + 开关实证）/ _C 算子对拍 / image 编解码 vs PIL /
video_reader vs ffmpeg 参考 / transforms v1+v2 / 模型库前向 / datasets+utils /
API 面。判过口径与四态清单见 `reports/` 与 AGENTS.md。

单文件运行（调试用）：

```bash
source <env.sh>   # HPCC_PATH 等
CUDA_VISIBLE_DEVICES=1 PYTHONSAFEPATH=1 python mars/tests/test_ops.py
```

注意：在仓库根目录直接 `import torchvision` 会命中源码目录（无 .so）——runner
已用 `PYTHONSAFEPATH=1` + 测试目录入 sys.path 规避；手动调试勿在仓库根跑。

## 5. 运行（使用形态）

安装 wheel 后以 Python 包使用：

```python
import torch, torchvision
from torchvision import ops, transforms
from torchvision.io import decode_jpeg, VideoReader

# GPU JPEG 解码（hcjpeg 链）
img = decode_jpeg(torch.frombuffer(open("a.jpg","rb").read(), dtype=torch.uint8), device="cuda")

# 检测算子（GPU 内核路径）
keep = ops.nms(boxes, scores, iou_threshold=0.5)

# 视频解码（CPU 软解；需 pyav）
reader = VideoReader("video.mp4")
for frame in reader:
    ...
```

Demo 案例见 `samples/README.md`。