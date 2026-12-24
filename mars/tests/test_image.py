"""image 扩展编解码测试：vs PIL 参考像素一致性。

条件：Mars GPU（GPU JPEG 路径）；CPU 路径无 GPU 也可跑。
判过口径（与 AGENTS.md / 技能一致）：
  - decode_jpeg CPU(libjpeg) vs PIL：max|diff| ≤ 8（实测 0）
  - decode_jpeg GPU(nvjpeg/hcjpeg) vs PIL：mean ≤ 3 且 p99 ≤ 16——hcjpeg YUV→RGB
    在极端值像素与 libjpeg 有局部差异，测试图用平滑低频图案、不用 max 判过
  - decode_png：无损，要求逐位一致（max|diff| == 0）
  - decode_webp（lossless）/decode_gif：mean ≤ 1 / mean ≤ 2（跨解码器舍入）
  - encode_png 回环：无损逐位一致；encode_jpeg 回环：mean ≤ 3（有损）
  - hcjpeg 最小尺寸边界（已知限制 KI-TV-01）：两维均 ≥48 安全；<44 区间 GPU
    解码降级（hcjpeg 报错 ret=4096 返回垃圾），CPU libjpeg 路径不受影响——
    本套以 32x32 表征该边界行为（GPU 降级 + CPU 精确 = 与记录一致）。
"""
import io
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import check, image_bytes, jpeg_bytes, smooth_image, summarize  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402


def _pil_ref(raw):
    # convert("RGB")：GIF 等为调色板模式（np.array 得 2D 索引图），统一转 RGB
    return torch.from_numpy(np.array(Image.open(io.BytesIO(raw)).convert("RGB"))).permute(2, 0, 1)


def main():
    from torchvision.io import (ImageReadMode, decode_gif, decode_image, decode_jpeg,
                                decode_png, decode_webp, encode_jpeg, encode_png,
                                read_file, read_image, write_jpeg, write_png)

    arr = smooth_image(48, 64)  # HWC RGB 平滑低频图案

    # ---------- decode_jpeg CPU vs PIL ----------
    try:
        raw = jpeg_bytes(arr, quality=95)
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        pil = _pil_ref(raw)
        out = decode_jpeg(data, device="cpu")
        md = (out.int() - pil.int()).abs().max().item()
        check("decode_jpeg cpu(libjpeg) vs PIL",
              out.shape == (3, 48, 64) and out.dtype == torch.uint8 and md <= 8,
              f"shape={tuple(out.shape)} maxdiff={md}")
    except Exception as e:  # noqa: BLE001
        check("decode_jpeg cpu(libjpeg)", False, str(e))

    # ---------- decode_jpeg GPU(nvjpeg/hcjpeg) vs PIL：mean/p99 判过 ----------
    try:
        raw = jpeg_bytes(arr, quality=95)
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        pil = _pil_ref(raw)
        out = decode_jpeg(data, device="cuda")
        gd = (out.cpu().int() - pil.int()).abs()
        mean_d = gd.float().mean().item()
        p99_d = torch.quantile(gd.float().flatten(), 0.99).item()
        check("decode_jpeg cuda(nvjpeg/hcjpeg) vs PIL",
              mean_d <= 3 and p99_d <= 16,
              f"mean={mean_d:.2f} p99={p99_d:.0f} max={gd.max().item()}")
    except Exception as e:  # noqa: BLE001
        check("decode_jpeg cuda(nvjpeg/hcjpeg)", False, str(e))

    # ---------- decode_jpeg 灰度模式 ----------
    try:
        raw = jpeg_bytes(arr, quality=95)
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        out = decode_jpeg(data, device="cpu", mode=ImageReadMode.GRAY)
        check("decode_jpeg GRAY mode", out.shape == (1, 48, 64))
    except Exception as e:  # noqa: BLE001
        check("decode_jpeg GRAY mode", False, str(e))

    # ---------- hcjpeg 最小尺寸边界表征（KI-TV-01） ----------
    try:
        small = smooth_image(32, 32)
        raw_s = jpeg_bytes(small, quality=95)
        data_s = torch.frombuffer(bytearray(raw_s), dtype=torch.uint8)
        pil_s = _pil_ref(raw_s)
        cpu_s = decode_jpeg(data_s, device="cpu")
        md_cpu = (cpu_s.int() - pil_s.int()).abs().max().item()
        gpu_degraded = False
        try:
            gpu_s = decode_jpeg(data_s, device="cuda")
            gd_s = (gpu_s.cpu().int() - pil_s.int()).abs().float().mean().item()
            gpu_degraded = gd_s > 10  # 降级 = 与 PIL 差异巨大
        except Exception:
            gpu_degraded = True  # 直接报错亦属降级面
        check("hcjpeg min-size boundary (32x32: GPU degrades, CPU exact) [KI-TV-01]",
              md_cpu == 0 and gpu_degraded,
              f"cpu_max={md_cpu} gpu_degraded={gpu_degraded}")
    except Exception as e:  # noqa: BLE001
        check("hcjpeg min-size boundary", False, str(e))

    # ---------- decode_png：无损逐位一致 ----------
    try:
        raw = image_bytes(arr, "PNG")
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        pil = _pil_ref(raw)
        out = decode_png(data)
        md = (out.int() - pil.int()).abs().max().item()
        check("decode_png vs PIL (lossless exact)", out.shape == (3, 48, 64) and md == 0,
              f"maxdiff={md}")
    except Exception as e:  # noqa: BLE001
        check("decode_png", False, str(e))

    # ---------- decode_webp（lossless）----------
    try:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="WEBP", lossless=True)
        raw = buf.getvalue()
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        pil = _pil_ref(raw)
        out = decode_webp(data)
        gd = (out.cpu().int() - pil.int()).abs().float()
        check("decode_webp(lossless) vs PIL",
              out.shape == (3, 48, 64) and gd.mean().item() <= 1,
              f"mean={gd.mean().item():.3f} max={gd.max().item()}")
    except Exception as e:  # noqa: BLE001
        check("decode_webp", False, str(e))

    # ---------- decode_gif ----------
    try:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="GIF")
        raw = buf.getvalue()
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        pil = _pil_ref(raw)
        out = decode_gif(data)
        gd = (out.cpu().int() - pil.int()).abs().float()
        check("decode_gif vs PIL", out.shape[:2] == (3, 48) and gd.mean().item() <= 2,
              f"shape={tuple(out.shape)} mean={gd.mean().item():.3f}")
    except Exception as e:  # noqa: BLE001
        check("decode_gif", False, str(e))

    # ---------- encode_png 回环（无损逐位） ----------
    try:
        src = torch.from_numpy(arr).permute(2, 0, 1)  # CHW uint8
        enc = encode_png(src)
        out = decode_png(enc)
        md = (out.int() - src.int()).abs().max().item()
        check("encode_png roundtrip (lossless exact)", md == 0, f"maxdiff={md}")
    except Exception as e:  # noqa: BLE001
        check("encode_png roundtrip", False, str(e))

    # ---------- encode_jpeg 回环（有损 mean 判过） ----------
    try:
        src = torch.from_numpy(arr).permute(2, 0, 1)
        enc = encode_jpeg(src, quality=95)
        out = decode_jpeg(enc, device="cpu")
        gd = (out.int() - src.int()).abs().float()
        check("encode_jpeg roundtrip vs src", gd.mean().item() <= 3,
              f"mean={gd.mean().item():.2f} max={gd.max().item()}")
    except Exception as e:  # noqa: BLE001
        check("encode_jpeg roundtrip", False, str(e))

    # ---------- decode_image / read_image / read_file / write_jpeg / write_png ----------
    try:
        with tempfile.TemporaryDirectory() as td:
            p_jpg = os.path.join(td, "a.jpg")
            p_png = os.path.join(td, "a.png")
            Image.fromarray(arr).save(p_jpg, quality=95)
            Image.fromarray(arr).save(p_png)
            raw = read_file(p_jpg)
            check("io.read_file", raw.numel() > 0)
            img = read_image(p_jpg)
            check("io.read_image (jpg)", img.shape == (3, 48, 64) and img.dtype == torch.uint8)
            di = decode_image(raw)
            check("io.decode_image (dispatch jpg)", di.shape == (3, 48, 64))
            # write_jpeg / write_png 落盘再读回
            wp_jpg = os.path.join(td, "w.jpg")
            wp_png = os.path.join(td, "w.png")
            write_jpeg(torch.from_numpy(arr).permute(2, 0, 1), wp_jpg)
            write_png(torch.from_numpy(arr).permute(2, 0, 1), wp_png)
            r1 = read_image(wp_jpg)
            r2 = read_image(wp_png)
            check("io.write_jpeg + read back", r1.shape == (3, 48, 64))
            md = (r2.int() - torch.from_numpy(arr).permute(2, 0, 1).int()).abs().max().item()
            check("io.write_png + read back (lossless)", md == 0, f"maxdiff={md}")
    except Exception as e:  # noqa: BLE001
        check("io file APIs (read_file/read_image/decode_image/write_*)", False, str(e))

    summarize("image")


if __name__ == "__main__":
    main()
