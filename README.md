# torchvision-mars

[中文版](README_CN.md)

## 1. Overview

**torchvision** is the computer-vision library of PyTorch: popular datasets,
model architectures, and common image transformations. This repository is the
**Mars HTHPCC (hpcc) port** of torchvision: the upstream algorithms and
interfaces are preserved as-is, adapted to the hpcc toolchain (`htcc` compiler
+ `cu-bridge` CUDA compatibility layer) through build-time environment
configuration only — **zero source-code changes** — and verified on real Mars
GPUs.

> Upstream source: [pytorch/vision](https://github.com/pytorch/vision)
> (BSD-3-Clause).

### Versions

| Upstream version | Branch | Status | Notes |
|---|---|---|---|
| 0.25.0 | `main` / `0.25.0` | ✅ Verified on real Mars GPU | Zero source changes; three extensions (`_C` / `image` / `video_reader`); functional tests 73/73 |

## 2. Features

**Supported**:

1. Upstream code as-is, zero source changes — all adaptation done through
   build-time environment variables (backend switches and search paths);
2. Core operators: nms / batched_nms / roi_align / roi_pool / ps_roi_align /
   ps_roi_pool / deform_conv2d (GPU kernel paths consistent with the CPU
   reference);
3. Image codecs: GPU JPEG (SDK hcjpeg chain) + libjpeg/libpng/libwebp/gif CPU
   backends + JPEG/PNG encoding;
4. Video decode extension: libavcodec CPU software decode (`video_reader`,
   including VideoReader and the deprecated read_video/write_video paths);
5. Model zoo forward passes (85 public constructors across
   resnet/mobilenet/vgg/efficientnet/densenet etc., 5 representative models
   GPU-verified), transforms v1/v2, datasets (local construction), utils.

**Unsupported / known limitations**:

1. `decode_avif` / `decode_heic`: by upstream design these need the external
   package `torchvision-extra-decoders` (not bundled in the wheel; unavailable
   in offline environments);
2. GPU video decode is out of scope for this stack (video decode is CPU
   libavcodec software decode);
3. `read_video`/`write_video` are deprecated upstream (TorchCodec is
   recommended); `VideoReader` requires pyav;
4. GPU JPEG decode requires both image dimensions ≥48px (hcjpeg minimum-size
   boundary; small images go through the CPU path);
5. nvjpeg YUV→RGB conversion and chroma upsampling differ numerically from
   libjpeg on synthetic extreme-value pixels (natural images unaffected; pass
   criteria in AGENTS.md).

## 3. Functionality

Core capabilities: GPU operators for detection/segmentation (NMS family, ROI
pooling family, deformable convolution), image codecs (GPU JPEG acceleration +
multi-format CPU backends), video frame decode, model zoo and data transform
pipelines.

**Test coverage** (lists in [mars/reports/](mars/reports/); one-click repro
`bash mars/tests/run_all.sh`):

1. Operators: 26/29 supported across the three extension surfaces (89.7%) —
   `_C` vision operators 9/9, image codecs 13/15, video_reader 4/5;
   unsupported items are decode_avif/heic (upstream external package) and GPU
   video decode (out of stack scope);
2. Function API: 441/443 interfaces across 7 module families (99.5%) — 61
   items functionally verified in tests + 380 items indirectly covered via the
   pure Python/torch orchestration surface; 2 unsupported (same avif/heic as
   above).

## 4. Prompt

```text
Port pytorch/vision (the version shown in version.txt) to Mars HTHPCC: zero
source changes; all adaptation via build-time environment variables
(TORCHVISION_USE_NVJPEG=1, TORCHVISION_USE_FFMPEG=1, TORCHVISION_INCLUDE
covering the SDK hcjpeg/hcimage/hcr header chain, TORCHVISION_LIBRARY pointing
to offline-built image libraries); toolchain nvcc/gnu → cu-bridge → htcc;
three extension artifacts _C/image/video_reader; run the full functional test
suite mars/tests/run_all.sh on a real Mars GPU machine (GPU queue lock).
```

Full version with constraints: [mars/PROMPT.md](mars/PROMPT.md).

## 5. Build

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge
export TORCHVISION_USE_NVJPEG=1
export TORCHVISION_USE_FFMPEG=1
export TORCHVISION_INCLUDE=$HPCC_PATH/include/hcjpeg:$HPCC_PATH/include/hcimage:$HPCC_PATH/include/hcr:$HOME/tv-deps/include
export TORCHVISION_LIBRARY=$HOME/tv-deps/lib
python setup.py bdist_wheel
```

For the full environment, offline third-party image library builds, and
caveats, see [mars/QUICK_START.md](mars/QUICK_START.md) and
[AGENTS.md](AGENTS.md).

## 6. Verification

```bash
pip install --no-index --find-links <wheels-dir> dist/torchvision-*.whl
pip install --no-index --find-links <wheels-dir> av   # optional: required by VideoReader
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
```

Per-item criteria and measured data: [AGENTS.md](AGENTS.md); detailed
verification usage: [mars/QUICK_START.md](mars/QUICK_START.md).

## 7. Run (Demo)

```python
import torch
from torchvision.io import decode_jpeg
from torchvision import ops

img = decode_jpeg(torch.frombuffer(open("a.jpg", "rb").read(), dtype=torch.uint8),
                  device="cuda")
keep = ops.nms(boxes, scores, iou_threshold=0.5)
```

Demo case (GPU decode → transforms → resnet18 forward → nms post-processing
end-to-end pipeline): [mars/samples/README.md](mars/samples/README.md).

## 8. Requirements

- **Hardware**: Mars GPU
- **Software baseline**: HTHPCC SDK ≥ 3.10.2.6; driver and `/opt/hpcc`
  toolchain ready
- **Key dependencies**:

| Dependency | Version / notes |
|---|---|
| PyTorch (Mars build) | 2.13 line (version details in AGENTS.md) |
| Python | 3.12 (tested) |
| pillow / numpy | 11.3.0 / 2.2.6 |
| av (pyav, optional) | 15.1.0 (VideoReader runtime dependency) |
| Image backend libs | libjpeg-turbo / libpng / libwebp / zlib (offline-built when system dev headers are missing) |

Dependency file [mars/requirements.txt](mars/requirements.txt); installer
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh) (offline-aware).

## 9. Release

Releases are tagged (currently `v0.25.0`) with prebuilt wheel attachments —
see the [Releases](../../releases) page. License: BSD-3-Clause (upstream
LICENSE; upstream citation bibtex in [CITATION.cff](CITATION.cff)).

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.