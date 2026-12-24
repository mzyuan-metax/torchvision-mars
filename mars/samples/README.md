# samples/ — Demo 案例总述

一案例一文件夹：可运行入口 + 输入数据（脚本内合成，无外部下载）+ 运行结果
（记录一次真机运行的真实输出）+ 案例 README。

| 案例 | 说明 | 运行 |
|---|---|---|
| [mars-cv-pipeline/](mars-cv-pipeline/) | GPU 图像解码（hcjpeg）→ transforms → resnet18 前向 + nms 后处理 端到端管线 | `CUDA_VISIBLE_DEVICES=1 python mars-cv-pipeline/run.py` |

运行前提：torchvision-mars wheel 已装入 venv；`HPCC_PATH` 等环境见 `../ENV.md`
（或 source 真机 env 脚本）。GPU 用例遵守排队锁纪律（见 `../tests/run_all.sh`）。