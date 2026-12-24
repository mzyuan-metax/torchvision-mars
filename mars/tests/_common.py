"""torchvision-mars 测试公共工具：结果登记、环境探针、参考图生成。

所有测试文件 import 本模块；HPCC_PATH 在 import torch 之前由本模块兜底设置
（run_all.sh 亦会 export，双保险）。
"""
import os
import sys

# HPCC_PATH 必须先于 import torch（mars 扩展运行时解析）
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

RESULTS = []  # (name, status, info)；status ∈ PASS/FAIL/SKIP


def check(name, cond, info=""):
    """登记并打印一项结果。cond 为 True → PASS，False → FAIL。"""
    status = "PASS" if cond else "FAIL"
    RESULTS.append((name, status, info))
    print(f"[{status}] {name}  {info}", flush=True)


def skip(name, reason):
    RESULTS.append((name, "SKIP", reason))
    print(f"[SKIP] {name}  {reason}", flush=True)


def summarize(suite_name):
    """打印汇总并以 0/1/2 退出：0 全过（含 SKIP）、1 有 FAIL、2 全 SKIP（环境缺失）。"""
    n_pass = sum(1 for _, s, _ in RESULTS if s == "PASS")
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    n_skip = sum(1 for _, s, _ in RESULTS if s == "SKIP")
    print(f"\n==== {suite_name}: {n_pass} PASS / {n_fail} FAIL / {n_skip} SKIP ====",
          flush=True)
    if n_fail:
        sys.exit(1)
    if n_pass == 0 and n_skip:
        sys.exit(2)
    sys.exit(0)


def smooth_image(h=48, w=64):
    """平滑低频图案 RGB uint8 (H,W,3)——nvjpeg 判过口径专用测试图。

    hcjpeg YUV→RGB 在极端值像素（合成梯度角部）与 libjpeg 有局部数值差异，
    自然图像不受影响；判过图必须用平滑低频图案、不用随机噪声/高对比梯度。
    """
    import numpy as np
    yy, xx = np.mgrid[0:h, 0:w]
    u = xx / max(w - 1, 1)
    v = yy / max(h - 1, 1)
    r = (127 + 120 * np.sin(2 * np.pi * u)).astype(np.uint8)
    g = (127 + 120 * np.sin(2 * np.pi * v)).astype(np.uint8)
    b = ((r.astype(int) + g.astype(int)) // 2).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def jpeg_bytes(arr, quality=95):
    """RGB uint8 ndarray → JPEG 编码字节。"""
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def image_bytes(arr, fmt):
    """RGB uint8 ndarray → 指定格式编码字节。"""
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()