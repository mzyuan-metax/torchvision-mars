# ENV — 真机环境快照

> 不含内网 IP / 凭据 / SSH 密码（红线）。主机寻址见运维通道（会话级），不入库。

## 硬件

- GPU：Mars GPU ×2（测试用 GPU1，`CUDA_VISIBLE_DEVICES=1` + flock 排队锁）
- 主机：16 核 x86_64（编译限核 `taskset -c 0-7 nice -n 10`）

## 软件栈

| 项 | 值 |
|---|---|
| HTHPCC SDK | `/opt/hpcc`（3.10.2.6 线；AGENTS.md §1 承载 mars 版本标识） |
| 编译器 | `htcc`（`/opt/hpcc/bin`）+ cu-bridge（`/opt/hpcc/tools/cu-bridge`，nvcc/gnu→cucc→htcc） |
| LLVM | `/opt/hpcc/htgpu_llvm`（`libhtomp.so` 在 `htgpu_llvm/lib`——运行解析关键） |
| Python | 3.12.11（conda base：`~/mars-build/py312/conda`） |
| torch | 2.13.1+torch2.13.1-hpcc3.10.2.6（mars 构建） |
| ffmpeg | SDK 自带 `/opt/hpcc/ffmpeg/`（bin/lib/thirdparty/lib，n4.4.3 系） |

## 测试 venv

- `~/mars-build/venv-test-torchvision`（`make-test-venvs.sh torchvision` 创建）
- 安装：torch 2.13.1 wheel + pillow 11.3.0 + av 15.1.0 + torchvision-mars wheel
  （三扩展完整版：`_C.so` / `image.so` / `video_reader.so`）
- 离线安装口径：`pip install --no-index --find-links <wheelhouse目录>`

## 环境变量（测试口径）

```bash
export HPCC_PATH=/opt/hpcc                    # 必须先于 import torch
export HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge
export PATH=~/tv-mars-work/bin:$VIRTUAL_ENV/bin:~/tv-deps/bin:$HPCC_PATH/ffmpeg/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=~/tv-deps/lib:$HPCC_PATH/ffmpeg/lib:$HPCC_PATH/ffmpeg/thirdparty/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/lib:$HPCC_PATH/ompi/lib:$VIRTUAL_ENV/lib/python3.12/site-packages/torch/lib
export PYTHONSAFEPATH=1                       # 防仓库源码目录遮蔽已安装 wheel
```

- `~/tv-mars-work/env.sh`：上述内容的机器侧脚本（source 后使用）
- `~/tv-mars-work/bin/ffmpeg`：ffmpeg wrapper——真机 ffmpeg 二进制依赖 miniconda
  自带 X11 xcb 库（libxcb-shm/shape/xfixes），wrapper 局部注入库路径（不污染全局；
  仅影响 ffmpeg 二进制，不影响 video_reader.so——后者直接链接 libav*）

## 第三方图像库（离线自建）

`~/tv-deps/{include,lib,bin}`：zlib 1.3.1 → libjpeg-turbo 3.1.0 → libpng 1.6.45 →
libwebp 1.5.0（cmake 口径见 AGENTS.md）。image.so 运行链接 `libjpeg.so.62` /
`libpng16.so.16`（tv-deps 提供）+ `libhcjpeg.so.1`（SDK 提供，GPU JPEG 路径）。

## GPU 排队

- 锁文件：`~/.gpu-test.lock`（`flock -w 7200`；run_all.sh 自动使用）
- 测前 `ht-smi` 查空闲；测毕复核 Process 段无残留