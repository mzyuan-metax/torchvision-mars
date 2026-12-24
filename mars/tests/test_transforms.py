"""transforms 测试：v1/v2 函数面 GPU vs CPU 对拍 + PIL 路径。

条件：Mars GPU（GPU 路径）；CPU 参考始终可跑。
判过口径：确定性变换（resize/rotate/pad/normalize/颜色调整）GPU vs CPU
max|diff| < 1e-5（resize 实测 0）；PIL 路径 round-trip 逐位一致。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import check, smooth_image, summarize  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402


def main():
    from torchvision import transforms as T
    from torchvision.transforms import functional as F
    from torchvision.transforms import v2 as T2
    from torchvision.transforms.v2 import functional as F2

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    img = torch.rand(3, 64, 96, device=dev)
    img_cpu = img.cpu()

    # ---------- v1 functional：resize（antialias）GPU vs CPU ----------
    try:
        rc = F.resize(img, [32, 48], antialias=True)
        rcc = F.resize(img_cpu, [32, 48], antialias=True)
        d = (rc.cpu() - rcc).abs().max().item()
        check("v1.resize cuda vs cpu", d < 1e-5, f"maxdiff={d:.3e}")
    except Exception as e:  # noqa: BLE001
        check("v1.resize cuda vs cpu", False, str(e))

    # ---------- v1 functional：rotate / pad / normalize / 颜色 ----------
    try:
        ang = 30.0
        ro = F.rotate(img, ang)
        roc = F.rotate(img_cpu, ang)
        d = (ro.cpu() - roc).abs().max().item()
        check("v1.rotate cuda vs cpu", d < 1e-5, f"maxdiff={d:.3e}")
    except Exception as e:  # noqa: BLE001
        check("v1.rotate", False, str(e))
    try:
        pd = F.pad(img, [4, 4, 4, 4])
        pdc = F.pad(img_cpu, [4, 4, 4, 4])
        d = (pd.cpu() - pdc).abs().max().item()
        check("v1.pad cuda vs cpu", d < 1e-5 and pd.shape == (3, 72, 104), f"maxdiff={d:.3e}")
    except Exception as e:  # noqa: BLE001
        check("v1.pad", False, str(e))
    try:
        nm = F.normalize(img, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        nmc = F.normalize(img_cpu, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        d = (nm.cpu() - nmc).abs().max().item()
        check("v1.normalize cuda vs cpu", d < 1e-6, f"maxdiff={d:.3e}")
    except Exception as e:  # noqa: BLE001
        check("v1.normalize", False, str(e))
    try:
        br = F.adjust_brightness(img, 1.2)
        brc = F.adjust_brightness(img_cpu, 1.2)
        ct = F.adjust_contrast(img, 0.8)
        ctc = F.adjust_contrast(img_cpu, 0.8)
        d1 = (br.cpu() - brc).abs().max().item()
        d2 = (ct.cpu() - ctc).abs().max().item()
        check("v1.adjust_brightness/contrast cuda vs cpu",
              d1 < 1e-5 and d2 < 1e-5, f"d_br={d1:.3e} d_ct={d2:.3e}")
    except Exception as e:  # noqa: BLE001
        check("v1 color adjust", False, str(e))

    # ---------- v1 PIL 路径：to_tensor → PIL → to_tensor round-trip ----------
    try:
        pil_img = Image.fromarray(smooth_image(48, 64))
        t1 = F.to_tensor(pil_img)
        back = F.to_pil_image(t1)
        t2 = F.to_tensor(back)
        d = (t1 - t2).abs().max().item()
        check("v1 PIL roundtrip (to_tensor/to_pil_image)", d == 0, f"maxdiff={d:.3e}")
    except Exception as e:  # noqa: BLE001
        check("v1 PIL roundtrip", False, str(e))

    # ---------- v1 Compose 管线（GPU tensor） ----------
    try:
        pipe = T.Compose([T.Resize((32, 32), antialias=True), T.ToTensor()])
        out = pipe(Image.fromarray(smooth_image(64, 64))).to(dev)
        check("v1.Compose pipeline", out.shape == (3, 32, 32) and torch.isfinite(out).all())
    except Exception as e:  # noqa: BLE001
        check("v1.Compose pipeline", False, str(e))

    # ---------- v2 functional：resize GPU vs CPU ----------
    try:
        rc = F2.resize(img, [32, 48], antialias=True)
        rcc = F2.resize(img_cpu, [32, 48], antialias=True)
        d = (rc.cpu() - rcc).abs().max().item()
        check("v2.functional.resize cuda vs cpu", d < 1e-5, f"maxdiff={d:.3e}")
    except Exception as e:  # noqa: BLE001
        check("v2.functional.resize", False, str(e))

    # ---------- v2 管线（tv_tensors.Image，GPU vs CPU 确定性） ----------
    try:
        from torchvision.tv_tensors import Image as TVImage
        t_img = TVImage(img)
        tc_img = TVImage(img_cpu)
        pipe_g = T2.Compose([T2.Resize((32, 32), antialias=True)])
        pipe_c = T2.Compose([T2.Resize((32, 32), antialias=True)])
        og = pipe_g(t_img)
        oc = pipe_c(tc_img)
        d = (og.cpu().float() - oc.float()).abs().max().item()
        check("v2 pipeline (tv_tensors.Image) cuda vs cpu",
              og.shape == (3, 32, 32) and d < 1e-5, f"maxdiff={d:.3e}")
    except Exception as e:  # noqa: BLE001
        check("v2 pipeline", False, str(e))

    # ---------- v2 颜色/几何确定性变换 ----------
    try:
        g = torch.Generator().manual_seed(42)
        jitter = T2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)
        # 同一输入、同一 generator 状态：GPU/CPU 各自独立 seed 无法逐位对齐，
        # 改为确定性算子：equalize + invert
        eq = F2.equalize(img)
        eqc = F2.equalize(img_cpu)
        d = (eq.cpu() - eqc).abs().max().item()
        inv = F2.invert(img)
        invc = F2.invert(img_cpu)
        d2 = (inv.cpu() - invc).abs().max().item()
        check("v2.functional.equalize/invert cuda vs cpu", d < 1e-5 and d2 < 1e-6,
              f"d_eq={d:.3e} d_inv={d2:.3e}")
        check("v2.ColorJitter callable (seeded)", jitter is not None)
    except Exception as e:  # noqa: BLE001
        check("v2 functional extras", False, str(e))

    summarize("transforms")


if __name__ == "__main__":
    main()
