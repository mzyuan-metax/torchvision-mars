# mars-cv-pipeline — 端到端 Demo

GPU 图像解码（hcjpeg）→ transforms 预处理 → resnet18 GPU 前向 + nms/roi_align
后处理，一条管线串起三扩展面（image / _C）与模型库。

## 运行

```bash
source <env.sh>                       # HPCC_PATH 等，见 ../../ENV.md
CUDA_VISIBLE_DEVICES=1 python run.py  # 打印并写 result.txt（同目录）
```

前提：torchvision-mars wheel 已装入 venv；Mars GPU 空闲（排队锁纪律见
`../../tests/run_all.sh`）。输入图由脚本合成（平滑低频图案 JPEG，无外部下载）。

## 预期输出（result.txt 为一次真机运行的真实记录）

```
torch=<mars 版 torch> torchvision=0.25.0+mars<...>
device=cuda
[1] decode_jpeg(cuda/hcjpeg): shape=(3, 224, 224) dtype=torch.uint8
[2] transforms resize+normalize: shape=(1, 3, 224, 224)
[3] resnet18 fwd: shape=(1, 1000) finite=True
[4] nms keep=[0, 2] roi_align out=(1, 3, 7, 7) finite=True
DEMO OK
```

末行 `DEMO OK` 即通过。resnet18 为随机权重冒烟（无预训练下载）。