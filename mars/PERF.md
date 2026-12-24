# PERF — 性能基准与优化台账

## 基线口径说明（§6A.15）

- **GPU JPEG 解码**（`decode_jpeg(device="cuda")`）经 cu-bridge 直接调用 **SDK
  hcjpeg**——SDK 自带媒体库即同口径基线本身（无独立第三方对照；hcjpeg 为 SDK
  组件，见 `mars-hpcc-dev-libraries` hcJPEG 条目）。
- **CPU JPEG 解码**为离线自建 **libjpeg-turbo 3.1.0**（tv-deps）——第三方库
  口径，作参照系（非 SDK 库）。
- **视频解码**（VideoReader）链接 **SDK 自带 ffmpeg**（libav* n4.4.3 系）——
  SDK 同口径即其本身；无独立 SDK 对照库可比。
- **算子面**（_C 扩展 nms/roi_*/deform_conv）：SDK 无同口径独立算子库对照项
  （htcc 内核即执行体），不强制相对基线——记录功能对拍结论（精度/一致性），
  吞吐基准留待后续专项（如实标注，不造假）。
- 测量条件：钉 GPU1（`CUDA_VISIBLE_DEVICES=1`，测前 ht-smi 确认空闲）、
  reps=5 取中位、平滑合成测试图（quality=95）、共享机低负载时段。
  原始数据：`benchmarks/results-bench-decode.json`。

## JPEG 解码吞吐（2026-12-24 实测，绝对值）

| 尺寸 | CPU libjpeg (ms / Mpx/s) | GPU hcjpeg (ms / Mpx/s) | GPU/CPU |
|---|---|---|---|
| 224x224 | 0.217 / 231.7 | 1.919 / 26.1 | 0.11×（小图固定开销主导） |
| 512x512 | 1.261 / 208.0 | 1.841 / 142.4 | 0.68× |
| 1024x1024 | 4.285 / 244.7 | 2.710 / 387.0 | **1.58×** |
| 1920x1080 | 8.298 / 249.9 | 3.637 / 570.2 | **2.28×** |

**结论**：hcjpeg GPU 路径在 ≥1024x1024 段反超 CPU（1.6–2.3×），且随分辨率
扩大优势增长；小图（≤512²）受 GPU 固定开销（kernel launch + 主机传输）支配，
CPU libjpeg 更快。使用建议：大批量高分辨率解码走 GPU 路径，小图/单图走 CPU。
（GPU 计时的 host→device 传输含在同步计时内。）

## 视频解码吞吐（VideoReader，SDK libav*，CPU 软解）

| 源 | 总时长 | 吞吐 |
|---|---|---|
| 1280x720 mpeg4 5s@30fps（150 帧） | 0.13 s | **1152.5 fps**（~0.87 ms/帧） |

mpeg4 软解为轻量编码；h264/hevc 等重编码吞吐待专项（如实标注）。

## 优化台账

| 优化项 | 依托平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 对应技能/提交 |
|---|---|---|---|---|---|---|
| （本轮无源码级优化——零源码改动口径；构建开关即全部适配面） | — | — | — | — | — | — |

**基线不是上限评估**：GPU JPEG 小图段（≤512²）落后 CPU 属固定开销性质——
优化空间在批处理/流水线（多图解码并行、传输与解码重叠），属使用层编排而非
内核优化；hcjpeg 内核本身为 SDK 组件，应用侧无改动面。视频解码为 SDK libav*
直链，无应用侧优化面。结论：本轮无平台特性优化项可落地（依据如实记录）。

## 复现

```bash
CUDA_VISIBLE_DEVICES=1 python mars/benchmarks/bench_decode.py --reps 5 \
    --json mars/benchmarks/results-bench-decode.json
```