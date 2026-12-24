# PORT-DIFF — 相对上游（pytorch/vision）的差异清单

## 总口径：零源码改动

上游 0.25.0 源码**原样保留**，无任何 .py/.cpp/.cu 改动。全部 Mars HTHPCC 适配
通过**构建环境变量**完成（构建层适配，非源码层）。验证方式：与上游 tag 树
diff 仅余本仓新增文件（`mars/`、`AGENTS.md`、README 替换、CI 配置移除）。

## 构建开关（全部适配所在）

| 开关 | 取值 | 作用 |
|---|---|---|
| `TORCHVISION_USE_NVJPEG` | `1` | GPU JPEG 解码：SDK `nvjpeg.h`（cu-bridge）→ `hcjpeg.h` → `hc_g2d_api.h`/`hc_vpu_api.h` 包含链；产物 `image.so` 链接 `libhcjpeg.so.1` |
| `TORCHVISION_USE_FFMPEG` | `1`（**上游默认 0**） | 视频解码扩展 `video_reader.so`（libavcodec/avformat/avutil/swresample/swscale，CPU 软解）；不开启则 wheel 缺该扩展 |
| `TORCHVISION_INCLUDE` | SDK 三媒体头目录 + tv-deps | **必须含** `$HPCC_PATH/include/hcjpeg`、`hcimage`、`hcr`（nvjpeg.h 包含链）+ 图像库头 |
| `TORCHVISION_LIBRARY` | `$HOME/tv-deps/lib` | libjpeg-turbo/libpng/libwebp 离线自建库 |
| `BUILD_VERSION` | `<上游版本>+mars<SDK>torch<torch>` | wheel 版本后缀（mars 版本标识口径见 AGENTS.md §1） |
| `CUCC_TARGETS` | `htcore1000` | cu-bridge 编译目标架构 |
| `FFMPEG_ROOT` | `$HPCC_PATH/ffmpeg/` | ffmpeg 库根（视频扩展路径自动推导的兜底） |

## SDK 头文件链结论（构建期事实）

- cu-bridge 提供 `include/nvjpeg.h` + `libnvjpeg.so`（CUDA 兼容外观）；
  `nvjpeg.h` → `hcjpeg.h` → `hc_g2d_api.h`/`hc_vpu_api.h` 包含链要求
  `TORCHVISION_INCLUDE` 显式含 `include/hcjpeg`、`include/hcimage`、`include/hcr`
  三个目录（缺任一则编译失败或运行链接缺失）。
- 取证勘误：早期「SDK 缺 hcjpeg 媒体头」结论系 `find` 未加 `-L` 跟符号链接的
  误判——SDK 实际含全部三头目录（2026-12 真机核实）。
- 图像后端 CPU 库（libjpeg-turbo 3.1.0 / libpng 1.6.45 / libwebp 1.5.0，zlib 1.3.1）
  系统无 dev 头时离线自建到 `$HOME/tv-deps`（cmake 口径见 AGENTS.md）。
- 视频扩展 ffmpeg 库路径由 PATH 中 `ffmpeg` 二进制位置自动推导
  （`<root>/include`、`<root>/lib` 含 multiarch）——SDK `ffmpeg/`（bin/lib/
  thirdparty/lib）或系统 ffmpeg 均可。

## 三扩展产物

| 产物 | 来源 | 链接面 |
|---|---|---|
| `torchvision/_C.so` | csrc 算子（nms/roi_*/ps_roi_*/deform_conv 等，cu-bridge→htcc） | libtorch*、libhcruntime、libhcToolsExt 等 |
| `torchvision/image.so` | csrc/io 编解码（nvjpeg GPU + libjpeg/libpng/libwebp/gif CPU） | `libhcjpeg.so.1`、`libjpeg.so.62`、`libpng16.so.16`、libwebp、libgif |
| `torchvision/video_reader.so` | csrc/io/video_reader（libav* 绑定，g++ 直编无设备代码） | SDK `libavcodec.so.58` 等五件套 |

## 仓内文件差异（相对上游 tag 树）

- 移除：`.github/`（CI/workflows/模板）、`.pre-commit-config.yaml`（零 CI 规范）；
- 替换：`README.md`（十节规范版；上游原版备份于 `mars/README.orig.md`）；
- 新增：`AGENTS.md`、`test_torchvision_mars.py`（历史冒烟脚本，保留）、
  `hpcc_tools/build_and_run.sh`（历史构建脚本，保留）、`mars/` 全目录。

## 运行时差异（非源码）

- `libhtomp.so` 运行解析：mars 扩展 wheel RUNPATH 指向构建机路径，需
  `LD_LIBRARY_PATH` 含 `$HPCC_PATH/htgpu_llvm/lib`（见 KNOWN-ISSUES KI-TV-02）。
- ffmpeg 二进制 X11 xcb 库依赖：wrapper 注入（KI-TV-03；仅影响 ffmpeg 二进制，
  不影响 video_reader.so）。