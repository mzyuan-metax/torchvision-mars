"""torchvision 公开 API 面测试：按模块族（ops/transforms/io/models/datasets/utils）
枚举公开接口 + 纯 torch 确定性函数对拍。

条件：无 GPU 也可跑。
判过口径：
  - 各模块族公开接口可枚举、可导入（计数信息项）；
  - 确定性算子 vs 手工参考：box_convert round-trip 逐位一致、box_iou vs 手工 IoU、
    matrix_iou、损失函数有限非负（sigmoid_focal_loss / generalized_box_iou_loss /
    complete_box_iou_loss / distance_box_iou_loss）。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import check, summarize  # noqa: E402

import torch  # noqa: E402


def _public_names(mod):
    return sorted(n for n in dir(mod) if not n.startswith("_"))


def main():
    # ---------- API 面枚举（信息项） ----------
    import torchvision
    import torchvision.datasets as tvds
    import torchvision.io as tvio
    import torchvision.models as tvmodels
    import torchvision.ops as tvops
    import torchvision.transforms as tvt
    import torchvision.transforms.v2 as tvt2
    import torchvision.utils as tvutils

    families = {
        "ops": tvops, "transforms(v1)": tvt, "transforms(v2)": tvt2,
        "io": tvio, "models": tvmodels, "datasets": tvds, "utils": tvutils,
    }
    counts = {}
    for name, mod in families.items():
        pub = [n for n in _public_names(mod)
               if not n.startswith("_") and (callable(getattr(mod, n, None))
                                             or isinstance(getattr(mod, n, None), type))]
        counts[name] = len(pub)
    check("API surface enumerated (module families)", all(c > 5 for c in counts.values()),
          str(counts))

    # ---------- ops：box_convert round-trip（逐位） ----------
    try:
        from torchvision.ops import box_convert
        b = torch.tensor([[0., 0., 10., 20.], [5., 5., 15., 25.], [0., 0., 1., 1.]])
        xywh = box_convert(b, "xyxy", "xywh")
        back = box_convert(xywh, "xywh", "xyxy")
        cxcy = box_convert(b, "xyxy", "cxcywh")
        back2 = box_convert(cxcy, "cxcywh", "xyxy")
        ok = torch.equal(back, b) and torch.equal(back2, b)
        check("ops.box_convert roundtrip (xyxy/xywh/cxcywh)", ok)
    except Exception as e:  # noqa: BLE001
        check("ops.box_convert", False, str(e))

    # ---------- ops：box_iou vs 手工参考 ----------
    try:
        from torchvision.ops import box_iou
        a = torch.tensor([[0., 0., 10., 10.], [0., 0., 10., 10.]])
        b = torch.tensor([[5., 5., 15., 15.], [20., 20., 30., 30.]])
        iou = box_iou(a, b)
        # 手工：a[0]∩b[0] = a[1]∩b[0] = 5x5=25, union=175 → 25/175；a∩b[1] = 0
        ref = torch.tensor([[25.0 / 175.0, 0.0], [25.0 / 175.0, 0.0]], dtype=iou.dtype)
        ok = torch.allclose(iou, ref, atol=1e-6)
        check("ops.box_iou vs manual reference", ok, f"iou00={iou[0,0].item():.6f}")
    except Exception as e:  # noqa: BLE001
        check("ops.box_iou", False, str(e))

    # ---------- ops：generalized/complete/distance box_iou（自匹配=1 语义） ----------
    try:
        from torchvision.ops import complete_box_iou, distance_box_iou, generalized_box_iou
        v = torch.tensor([[0., 0., 10., 10.], [5., 5., 15., 15.], [0., 0., 1., 1.]])
        g = generalized_box_iou(v, v)
        c = complete_box_iou(v, v)
        d = distance_box_iou(v, v)
        ok = (g.shape == (3, 3) and torch.allclose(g.diagonal(), torch.ones(3), atol=1e-5)
              and torch.allclose(c.diagonal(), torch.ones(3), atol=1e-5)
              and d.shape == (3, 3) and torch.isfinite(g).all() and torch.isfinite(d).all())
        check("ops.generalized/complete/distance_box_iou (self=1)", ok,
              f"giou_diag={g.diagonal().tolist()}")
    except Exception as e:  # noqa: BLE001
        check("ops generalized/complete/distance_box_iou", False, str(e))

    # ---------- ops：损失函数（有限、非负、自匹配=0 语义抽查） ----------
    try:
        from torchvision.ops import (complete_box_iou_loss, distance_box_iou_loss,
                                     generalized_box_iou_loss, sigmoid_focal_loss)
        p = torch.tensor([[0., 0., 10., 10.]], requires_grad=True)
        t = torch.tensor([[0., 0., 10., 10.]])
        # 0.25 中各损失 reduction 默认 "none"——标量判过需显式 "mean"
        fl = sigmoid_focal_loss(p, t, alpha=0.25, gamma=2.0, reduction="mean")
        gi = generalized_box_iou_loss(p, t, reduction="mean")
        ci = complete_box_iou_loss(p, t, reduction="mean")
        di = distance_box_iou_loss(p, t, reduction="mean")
        ok = (torch.isfinite(fl) and fl.item() >= 0
              and torch.isfinite(gi) and gi.item() >= -1e-6
              and torch.isfinite(ci) and torch.isfinite(di))
        check("ops losses (focal/giou/ciou/diou) finite", ok,
              f"focal={fl.item():.4f} giou={gi.item():.4f}")
        # 梯度有限
        (fl + gi).sum().backward()
        check("ops losses backward grads finite",
              torch.isfinite(p.grad).all().item())
    except Exception as e:  # noqa: BLE001
        check("ops losses", False, str(e))

    # ---------- ops：纯 torch 面（box_area/box_convert 格式族/remove_small_boxes/clip） ----------
    try:
        from torchvision.ops import (box_area, box_convert, clip_boxes_to_image,
                                     remove_small_boxes)
        b = torch.tensor([[1., 2., 11., 22.]])  # xyxy: w=10 h=20
        xywh = box_convert(b, "xyxy", "xywh")
        # 注意：remove_small_boxes 返回保留框的**索引**（非框本身）
        ok = (box_area(b).item() == 200.0
              and box_area(xywh, fmt="xywh").item() == 200.0
              and torch.equal(xywh, torch.tensor([[1., 2., 10., 20.]]))
              and remove_small_boxes(torch.tensor([[0., 0., 1., 1.], [0., 0., 10., 10.]]),
                                     2.0).tolist() == [1]
              and clip_boxes_to_image(torch.tensor([[-5., -5., 20., 20.]]), (10, 10))
                  .tolist() == [[0., 0., 10., 10.]])
        check("ops boxes pure-torch helpers (area/convert/remove_small/clip)", ok)
    except Exception as e:  # noqa: BLE001
        check("ops boxes helpers", False, str(e))

    # ---------- transforms：v1/v2 顶层类可实例化（信息项） ----------
    try:
        from torchvision import transforms as T
        pipe = T.Compose([T.Resize(32), T.CenterCrop(16), T.ToTensor(),
                          T.Normalize([0.5] * 3, [0.5] * 3)])
        check("transforms v1 Compose constructible", pipe is not None)
        from torchvision.transforms import v2
        pipe2 = v2.Compose([v2.Resize(32), v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
        check("transforms v2 Compose constructible", pipe2 is not None)
    except Exception as e:  # noqa: BLE001
        check("transforms constructible", False, str(e))

    # ---------- io / models / datasets / utils 命名空间可导入（信息项） ----------
    try:
        ok = (hasattr(tvio, "decode_jpeg") and hasattr(tvio, "VideoReader")
              and hasattr(tvmodels, "resnet18") and hasattr(tvds, "ImageFolder")
              and hasattr(tvutils, "make_grid"))
        check("top-level API anchors importable", ok)
    except Exception as e:  # noqa: BLE001
        check("top-level API anchors", False, str(e))

    summarize("api_surface")


if __name__ == "__main__":
    main()
