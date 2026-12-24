# 算子覆盖清单（四态）— torchvision-mars

> 类别：算子（三扩展面：`_C` 视觉算子 / `image` 编解码 / `video_reader` 视频解码）。
> 覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持）；「初判不支持」不计入分母。
> 验证环境：Mars GPU 真卡，2026-12-24；复现：`bash mars/tests/run_all.sh`
> （8 文件 73 项，见 `../tests/`）。判过口径详见 AGENTS.md §6。

## 总览

| 面 | 支持 ✅ | 不支持 ❌ | 初判不支持 ⏳ | 转支持 ⬆️ | 覆盖率 |
|---|---|---|---|---|---|
| _C 视觉算子 | 9 | 0 | 0 | 0 | 9/9 = 100% |
| image 编解码 | 13 | 2 | 0 | 0 | 13/15 = 86.7% |
| video_reader | 4 | 1 | 0 | 0 | 4/5 = 80% |
| **合计** | **26** | **3** | **0** | **0** | **26/29 = 89.7%** |

## _C 视觉算子（支持 ✅，GPU vs CPU 对拍实测）

| 算子 | 验证方式 | 实测 |
|---|---|---|
| nms | CUDA vs CPU 完全一致 | keep=[0,2,4] 一致 |
| batched_nms | CUDA vs CPU 完全一致 | keep=[0,2,3,4] 一致 |
| roi_align（前向） | CUDA vs CPU max\|diff\|<1e-4 | 8.9e-8 |
| roi_align（反向） | 梯度有限且 <1e-3 | 1.5e-8 |
| roi_pool（前向） | CUDA vs CPU <1e-4 | 0 |
| ps_roi_align（前向） | CUDA vs CPU <1e-4 | 0 |
| ps_roi_pool（前向） | CUDA vs CPU <1e-4 | 0 |
| deform_conv2d（前向） | 相对差 <1e-3 | rel=1.7e-7 |
| deform_conv2d（反向） | 梯度有限 | PASS |

（DeformConv2d/DropBlock/FPN 等 Python 包装类基于上述算子面，归 API 族统计。）

## image 编解码（支持 ✅ / 不支持 ❌）

支持（vs PIL 参考像素一致性）：

| 项 | 验证方式 | 实测 |
|---|---|---|
| decode_jpeg CPU(libjpeg) | vs PIL max≤8 | max=0 |
| decode_jpeg GPU(hcjpeg) | vs PIL mean≤3 且 p99≤16（判过口径见 AGENTS.md） | mean=2.26 p99=9 max=11 |
| decode_jpeg GRAY 模式 | 形状 (1,H,W) | PASS |
| decode_png | 无损逐位一致 | max=0 |
| decode_webp（lossless） | vs PIL | mean=0 |
| decode_gif | vs PIL（RGB 展开） | mean=0 |
| encode_png 回环 | 无损逐位 | max=0 |
| encode_jpeg 回环 | mean≤3 | mean=1.0 max=10 |
| decode_image（扩展名分派） | vs 直接解码 | PASS |
| read_file / read_image | 字节/张量正确 | PASS |
| write_jpeg / write_png 落盘回读 | PNG 无损逐位 | max=0 |
| ImageReadMode（GRAY 等） | 模式转换 | PASS |
| **hcjpeg 最小尺寸边界表征** | 32x32：GPU 降级 + CPU 精确（KI-TV-01 行为锁定） | PASS |

不支持：

| 项 | 原因（具体） |
|---|---|
| decode_avif | 上游设计：需外部包 `torchvision-extra-decoders`（LGPL，wheel 不内置）；离线环境无该包——非移植缺口 |
| decode_heic | 同上 |

**限制项（支持面内注记）**：decode_jpeg GPU 路径要求两维 ≥48px（KI-TV-01，
hcjpeg 最小尺寸边界；<44px 区间 GPU 返回垃圾、CPU 路径不受影响）。

## video_reader（支持 ✅ / 不支持 ❌）

| 项 | 状态 | 验证方式 | 实测 |
|---|---|---|---|
| VideoReader 解码 | ✅ | 帧形状/有限/帧数（150 帧 720p） | PASS |
| VideoReader 帧一致性 | ✅ | vs ffmpeg rawvideo 参考（同 SDK libav*）mean≤1 | mean=0.40 max=3 |
| read_video（弃用路径） | ✅ | (T,H,W,C) 形状 + 有限 | PASS（上游已弃用，推荐 TorchCodec） |
| read_video_timestamps / write_video（弃用路径） | ✅ | 帧数/fps、落盘字节 | PASS |
| GPU 视频解码（nvCodec 类） | ❌ | — | 不在本栈范围（视频解码为 CPU libavcodec 软解；硬件视频编解码走 VPU/hcVpue 应用面，非 torchvision 扩展面） |

## 初判不支持（待深挖）

（无——本轮全部定论。）

## 转支持记录

（暂无——见 `../docs/PORT-HISTORY.md`「转支持记录」表。）