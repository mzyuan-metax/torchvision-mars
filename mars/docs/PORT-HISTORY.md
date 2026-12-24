# PORT-HISTORY — 版本移植记录

## 移植记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-16 | pytorch/vision 0.25.0 | 3.10.2.6 | 零源码改动；构建层适配（TORCHVISION_USE_NVJPEG=1 / USE_FFMPEG=1 / INCLUDE 含 hcjpeg·hcimage·hcr 头链 / LIBRARY=tv-deps 离线自建图像库 / BUILD_VERSION 后缀） | 无专项（解码吞吐基线见 PERF.md） | 三扩展产物齐备；功能测试 71/71 PASS（2026-12-24 复跑） | main / 0.25.0 / tag v0.25.0 |
| 2026-12-24 | （同基线功能测试闭环） | 3.10.2.6 | 无源码改动；新增 mars/tests/ 八套件 + reports/ 四态清单 + PERF 基准 | — | run_all.sh 8/8 文件 PASS（71 项）；KI-TV-01 hcjpeg 最小尺寸边界定界 | main / 0.25.0 |

## 转支持记录

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| （暂无） | — | — | — | — | — | — |

## 反哺去向

| 日期 | 类别 | 目标技能 | 经验摘要 |
|---|---|---|---|
| 2026-12-24 | ① 项目技能 | `mars-hpcc-torchvision` | KI-TV-01 hcjpeg GPU 解码最小尺寸边界（两维 ≥48 安全）；三扩展产物完整性门禁（USE_FFMPEG 默认 0 陷阱）；nvjpeg 判过口径实证（mean≤3/p99≤16，实测 mean=2.26 p99=9）；VideoReader vs ffmpeg rawvideo 同库参考口径 |
| 2026-12-24 | ② 平台技能 | `mars-hpcc-dev-libraries`（hcJPEG 条目候选）/ `mars-hpcc-offline-build` | hcjpeg 尺寸约束 + 错误码不透传（ret=4096 返回垃圾）；libhtomp 运行解析复现（跨项目计数 +1） |
| 2026-12-24 | ③ 项目规范 | —（无新规范建议；沿用 §5A/§6A 既有规范） | — |