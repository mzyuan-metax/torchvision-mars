"""bench_decode.py — 图像/视频解码吞吐基准（绝对值 + 测试条件）。

口径说明（PERF.md 引用）：
- GPU JPEG 解码（decode_jpeg device="cuda"）经 cu-bridge 直接调用 SDK hcjpeg——
  SDK 同口径基线即其本身（无独立第三方对照；hcjpeg 为 SDK 媒体库）。
- CPU JPEG 为离线自建 libjpeg-turbo（tv-deps）——第三方库口径，非 SDK 库。
- 视频解码（VideoReader）链接 SDK 自带 ffmpeg libav*——SDK 同口径即其本身。
- 测试图：平滑低频合成图案（判过口径同源图；吞吐与内容无关性由多尺寸覆盖）。
- 钉卡：CUDA_VISIBLE_DEVICES 指定；测前 ht-smi 确认空闲；每档复跑取中位。

用法：
    CUDA_VISIBLE_DEVICES=1 python bench_decode.py [--reps 5] [--json out.json]
"""
import argparse
import io
import json
import os
import statistics
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import numpy as np  # noqa: E402
import torch  # noqa: E402


def smooth_jpeg(h, w, quality=95):
    from PIL import Image
    yy, xx = np.mgrid[0:h, 0:w]
    u, v = xx / max(w - 1, 1), yy / max(h - 1, 1)
    r = (127 + 120 * np.sin(2 * np.pi * u)).astype(np.uint8)
    g = (127 + 120 * np.sin(2 * np.pi * v)).astype(np.uint8)
    b = ((r.astype(int) + g.astype(int)) // 2).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(np.stack([r, g, b], -1)).save(buf, format="JPEG", quality=quality)
    return torch.frombuffer(bytearray(buf.getvalue()), dtype=torch.uint8)


def bench(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    from torchvision.io import VideoReader, decode_jpeg

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {
        "device": "Mars GPU" if dev == "cuda" else "cpu",  # 泛称（红线：型号不入库）
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "reps": args.reps,
        "jpeg_decode": [],
        "video_decode": [],
    }
    print(f"device={out['device']} reps={args.reps}", flush=True)

    # ---- JPEG 解码：多尺寸 × {cpu(libjpeg), cuda(hcjpeg)} ----
    sizes = [(224, 224), (512, 512), (1024, 1024), (1920, 1080)]
    for (h, w) in sizes:
        data = smooth_jpeg(h, w)
        n = 20 if h * w < 512 * 512 else 5
        t_cpu = bench(lambda: decode_jpeg(data, device="cpu"), max(3, n // 2))
        row = {"size": f"{w}x{h}", "cpu_libjpeg_ms": round(t_cpu * 1e3, 3),
               "cpu_mps": round(w * h / t_cpu / 1e6, 1)}
        if dev == "cuda":
            # 预热 + 同步计时
            decode_jpeg(data, device="cuda")
            torch.cuda.synchronize()
            t_gpu = bench(lambda: (decode_jpeg(data, device="cuda"),
                                   torch.cuda.synchronize()), max(3, n // 2))
            row["cuda_hcjpeg_ms"] = round(t_gpu * 1e3, 3)
            row["cuda_mps"] = round(w * h / t_gpu / 1e6, 1)
        out["jpeg_decode"].append(row)
        print(f"jpeg {row}", flush=True)

    # ---- 视频解码：VideoReader（SDK libav*，CPU 软解）----
    try:
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            vp = os.path.join(td, "b.mp4")
            r = subprocess.run(
                ["ffmpeg", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30",
                 "-t", "5", "-c:v", "mpeg4", "-y", vp],
                capture_output=True)
            if r.returncode == 0:
                def _run():
                    rd = VideoReader(vp)
                    nfr = 0
                    for _ in rd:
                        nfr += 1
                    return nfr
                t = bench(_run, 3)
                out["video_decode"].append({
                    "source": "1280x720 mpeg4 5s@30fps (150 frames)",
                    "total_s": round(t, 3),
                    "fps": round(150 / t, 1),
                })
                print(f"video {out['video_decode'][-1]}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"video bench skipped: {e}", flush=True)

    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"saved {args.json}", flush=True)
    else:
        print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()