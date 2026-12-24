"""环境探针：torchvision-mars 构建开关实证与三扩展产物核验。

条件：Mars GPU + 已安装 torchvision-mars wheel。
判定：
  - 三扩展 .so（_C / image / video_reader）存在且可被 torch.ops.load_library 加载
    （_C 经 extension.py 自动加载；image/video_reader 为惰性加载）；
  - TORCHVISION_USE_NVJPEG=1 实证：decode_jpeg(device="cuda") 成功（hcjpeg 链）；
  - TORCHVISION_USE_FFMPEG=1 实证：video_reader 扩展可加载、VideoReader 可用；
  - 头文件链（hcjpeg/hcimage/hcr）为构建期事实，本探针仅记录（见 PORT-DIFF.md）。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import check, skip, summarize  # noqa: E402

import torch  # noqa: E402  （HPCC_PATH 已由 _common 兜底，先于本 import 生效）


def main():
    import torchvision
    from torchvision import extension

    print(f"torch={torch.__version__} torchvision={torchvision.__version__}", flush=True)
    print(f"cuda_available={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"device={torch.cuda.get_device_name(0)}", flush=True)

    # 1. 三扩展产物存在
    import torchvision as tv
    pkg_dir = os.path.dirname(tv.__file__)
    for so in ("_C.so", "image.so", "video_reader.so"):
        path = os.path.join(pkg_dir, so)
        check(f"artifact {so} exists", os.path.exists(path), path)

    # 2. _C 已加载（torch.ops.torchvision 命名空间存在）
    check("_HAS_OPS (_C loaded via torch.ops.load_library)", extension._HAS_OPS)
    try:
        has_nms = hasattr(torch.ops.torchvision, "nms")
        check("torch.ops.torchvision.nms registered", has_nms)
    except Exception as e:  # noqa: BLE001
        check("torch.ops.torchvision.nms registered", False, str(e))

    # 3. image 扩展加载（nvjpeg GPU 路径实证 = USE_NVJPEG 开关生效）
    try:
        from torchvision.io import decode_jpeg
        # 功能实证：合法图（平滑低频图案，≥48x48——hcjpeg 最小尺寸边界见 KNOWN-ISSUES）
        # GPU 解码 vs PIL
        from _common import smooth_image, jpeg_bytes
        import numpy as np
        from PIL import Image
        import io
        arr = smooth_image(64, 64)
        raw = jpeg_bytes(arr, quality=95)
        t = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        out = decode_jpeg(t, device="cuda")
        pil = torch.from_numpy(np.array(Image.open(io.BytesIO(raw)))).permute(2, 0, 1)
        d = (out.cpu().int() - pil.int()).abs().float()
        check("USE_NVJPEG: decode_jpeg cuda (hcjpeg) vs PIL",
              out.shape == (3, 64, 64) and d.mean().item() <= 3,
              f"mean={d.mean().item():.2f}")
    except Exception as e:  # noqa: BLE001
        check("USE_NVJPEG: decode_jpeg cuda (hcjpeg)", False, f"exception: {e}")

    # 4. video_reader 扩展（USE_FFMPEG 开关实证）
    try:
        from torchvision.io._video_opt import _HAS_CPU_VIDEO_DECODER
        check("USE_FFMPEG: video_reader extension loadable", _HAS_CPU_VIDEO_DECODER)
    except Exception as e:  # noqa: BLE001
        check("USE_FFMPEG: video_reader extension loadable", False, str(e))
    try:
        from torchvision.io import VideoReader
        check("VideoReader class importable", VideoReader is not None)
    except Exception as e:  # noqa: BLE001
        check("VideoReader class importable", False, str(e))

    # 5. pyav（VideoReader 容器解封装运行依赖，可选）
    try:
        import av
        check("pyav (av) available [VideoReader runtime dep]", True, f"av={av.__version__}")
    except ImportError:
        skip("pyav (av) available", "未安装——VideoReader 用例将跳过")

    # 6. 图像后端库链接实证（libjpeg/libpng/libwebp CPU 路径）
    try:
        from torchvision.io import decode_png
        from _common import image_bytes
        raw = image_bytes(smooth_image(16, 16), "PNG")
        t = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        out = decode_png(t)
        check("CPU image backends: decode_png works", out.shape == (3, 16, 16))
    except Exception as e:  # noqa: BLE001
        check("CPU image backends: decode_png works", False, str(e))

    summarize("env_probe")


if __name__ == "__main__":
    main()
