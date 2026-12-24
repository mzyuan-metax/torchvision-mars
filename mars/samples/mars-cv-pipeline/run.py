#!/usr/bin/env python3
"""mars-cv-pipeline — torchvision-mars 端到端 Demo：
GPU JPEG 解码（hcjpeg）→ transforms 预处理 → resnet18 GPU 前向 + nms 后处理。

运行（真机）：
    source <env.sh>                      # HPCC_PATH 等，见 ../../ENV.md
    CUDA_VISIBLE_DEVICES=1 python run.py # 结果打印并写 result.txt（同目录）
"""
import os
import sys

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")  # 先于 import torch

import io  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402


def make_test_jpeg(path):
    """合成平滑低频图案 JPEG（判过口径同源图）。"""
    yy, xx = np.mgrid[0:224, 0:224]
    u, v = xx / 223.0, yy / 223.0
    r = (127 + 120 * np.sin(2 * np.pi * u)).astype(np.uint8)
    g = (127 + 120 * np.sin(2 * np.pi * v)).astype(np.uint8)
    b = ((r.astype(int) + g.astype(int)) // 2).astype(np.uint8)
    Image.fromarray(np.stack([r, g, b], -1)).save(path, format="JPEG", quality=95)


def main():
    import torchvision
    from torchvision import ops as tops
    from torchvision.io import decode_jpeg
    from torchvision.models import resnet18
    from torchvision.transforms import functional as F

    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    log(f"torch={torch.__version__} torchvision={torchvision.__version__}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device={dev}")

    # 1) GPU JPEG 解码（hcjpeg 链）
    tmp = "/tmp/mars-cv-demo.jpg"
    make_test_jpeg(tmp)
    with open(tmp, "rb") as f:
        data = torch.frombuffer(bytearray(f.read()), dtype=torch.uint8)
    img = decode_jpeg(data, device=dev)
    log(f"[1] decode_jpeg(cuda/hcjpeg): shape={tuple(img.shape)} dtype={img.dtype}")

    # 2) transforms 预处理（GPU 路径）
    x = F.resize(img.float(), [224, 224], antialias=True)
    x = F.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).unsqueeze(0)
    log(f"[2] transforms resize+normalize: shape={tuple(x.shape)}")

    # 3) resnet18 GPU 前向（随机权重冒烟）
    torch.manual_seed(0)
    model = resnet18(weights=None).to(dev).eval()
    with torch.no_grad():
        logits = model(x)
    log(f"[3] resnet18 fwd: shape={tuple(logits.shape)} finite={torch.isfinite(logits).all().item()}")

    # 4) 检测后处理：nms + roi_align（GPU 内核路径）
    boxes = torch.tensor([[10., 10., 100., 100.], [12., 12., 98., 96.],
                          [200., 200., 260., 260.]], device=dev)
    scores = torch.tensor([0.9, 0.85, 0.7], device=dev)
    keep = tops.nms(boxes, scores, 0.5)
    feats = torch.randn(1, 3, 64, 64, device=dev)
    rois = torch.tensor([[0., 0., 0., 30., 30.]], device=dev)
    pooled = tops.roi_align(feats, rois, output_size=7, spatial_scale=1.0)
    log(f"[4] nms keep={keep.tolist()} roi_align out={tuple(pooled.shape)} "
        f"finite={torch.isfinite(pooled).all().item()}")

    log("DEMO OK")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result.txt")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())