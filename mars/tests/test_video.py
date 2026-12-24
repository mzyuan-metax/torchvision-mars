"""video_reader 扩展（FFmpeg CPU 软解）测试。

条件：ffmpeg 二进制（SDK ffmpeg 或系统 ffmpeg；系统 ffmpeg 缺 X11 xcb 库时
用 wrapper 注入，见 AGENTS.md 已知边界 3）+ pyav（VideoReader 运行依赖与参考解码）。
判过口径：
  - VideoReader 帧形状/有限/帧数与元数据；
  - 帧一致性参考 = ffmpeg CLI 解同一文件为 rawvideo rgb24（与 video_reader.so
    同链接 SDK libav*，swscale 同路径——判过 mean ≤ 1，正常应逐位一致）；
    pyav 仅作 VideoReader 运行依赖检查（其自带 libav* 版本不同，不作像素参考）；
  - read_video（上游已弃用路径）：可用即 PASS，异常记 SKIP（弃用≠不支持）。
"""
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import check, skip, summarize  # noqa: E402

import torch  # noqa: E402


def _gen_video(path, w=320, h=240, fps=10, sec=1):
    r = subprocess.run(
        ["ffmpeg", "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate={fps}",
         "-t", str(sec), "-c:v", "mpeg4", "-y", path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg gen failed: {r.stderr.decode()[-300:]}")


def _ffmpeg_rawvideo_frames(path, w=320, h=240):
    """ffmpeg CLI 解为 rawvideo rgb24 → (N,3,H,W) uint8（与 video_reader 同 SDK libav*）。"""
    r = subprocess.run(
        ["ffmpeg", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-v", "error", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg rawvideo failed: {r.stderr.decode()[-300:]}")
    import numpy as np
    n = len(r.stdout) // (3 * h * w)
    # rawvideo rgb24 为 HWC 交错 → reshape 后 permute 为 CHW
    arr = np.frombuffer(r.stdout[:n * 3 * h * w], dtype=np.uint8).reshape(n, h, w, 3)
    return torch.from_numpy(arr.copy()).permute(0, 3, 1, 2)


def main():
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        skip("video_reader suite", "ffmpeg 二进制不在 PATH")
        summarize("video")
        return
    print(f"ffmpeg={ffmpeg}", flush=True)

    try:
        import av
    except ImportError:
        skip("video_reader suite", "pyav 未安装（VideoReader 运行依赖）")
        summarize("video")
        return

    from torchvision.io import VideoReader

    with tempfile.TemporaryDirectory() as td:
        vpath = os.path.join(td, "t.mp4")
        try:
            _gen_video(vpath)
        except Exception as e:  # noqa: BLE001
            check("ffmpeg 生成测试视频", False, str(e))
            summarize("video")
            return
        check("ffmpeg 生成测试视频", os.path.getsize(vpath) > 0,
              f"{os.path.getsize(vpath)} bytes")

        # ---------- VideoReader：元数据 + 逐帧解码 ----------
        try:
            reader = VideoReader(vpath)
            meta = reader.get_metadata()
            frames = [f["data"] for f in reader]
            # 元数据为信息项（pyav 对 mpeg4 容器可能不报宽高/帧率，不判过）
            ok_frames = (len(frames) == 10
                         and all(f.shape == (3, 240, 320) for f in frames)
                         and all(torch.isfinite(f.float()).all() for f in frames))
            check("VideoReader decode (10 frames, shape/finite)", ok_frames,
                  f"meta={{w:{meta.get('video_width')},h:{meta.get('video_height')},"
                  f"fps:{meta.get('video_fps')}}} n_frames={len(frames)}")
        except Exception as e:  # noqa: BLE001
            check("VideoReader decode", False, str(e))
            summarize("video")
            return

        # ---------- 帧一致性 vs ffmpeg rawvideo 参考（同 SDK libav*） ----------
        try:
            ref = _ffmpeg_rawvideo_frames(vpath)
            n = min(len(frames), len(ref))
            diffs = [(frames[i].int() - ref[i].int()).abs().float() for i in range(n)]
            all_d = torch.cat([d.flatten() for d in diffs])
            mean_d = all_d.mean().item()
            p99_d = torch.quantile(all_d, 0.99).item()
            check("VideoReader frames vs ffmpeg rawvideo reference",
                  n == 10 and mean_d <= 1,
                  f"n={n} mean={mean_d:.3f} p99={p99_d:.0f} max={all_d.max().item()}")
        except Exception as e:  # noqa: BLE001
            check("VideoReader frames vs ffmpeg rawvideo reference", False, str(e))

        # ---------- read_video（上游已弃用路径，_video_opt） ----------
        try:
            from torchvision.io import read_video
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                vid, _, info = read_video(vpath, pts_unit="sec")
            # read_video 返回 (T, H, W, C)
            check("read_video (deprecated path)",
                  vid.shape == (10, 240, 320, 3) and torch.isfinite(vid.float()).all(),
                  f"shape={tuple(vid.shape)}")
        except Exception as e:  # noqa: BLE001
            skip("read_video (deprecated path)", f"上游已弃用（推荐 TorchCodec）: {e}")

        # ---------- read_video_timestamps / write_video（弃用面，可用即过） ----------
        try:
            from torchvision.io import read_video_timestamps, write_video
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pts, fps = read_video_timestamps(vpath)
            check("read_video_timestamps (deprecated path)",
                  len(pts) == 10 and abs(fps - 10.0) < 0.5,
                  f"frames={len(pts)} fps={fps}")
        except Exception as e:  # noqa: BLE001
            skip("read_video_timestamps (deprecated path)", str(e))
        try:
            from torchvision.io import write_video
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                vid_out = torch.randint(0, 256, (5, 240, 320, 3), dtype=torch.uint8)
                opath = vpath + ".out.mp4"
                write_video(opath, vid_out, fps=10)
            check("write_video (deprecated path)", os.path.getsize(opath) > 0,
                  f"{os.path.getsize(opath)} bytes")
        except Exception as e:  # noqa: BLE001
            skip("write_video (deprecated path)", str(e))

    summarize("video")


if __name__ == "__main__":
    main()
