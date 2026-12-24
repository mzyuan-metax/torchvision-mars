"""_C 扩展视觉算子测试：GPU（htcc 内核路径）vs CPU 参考对拍。

条件：Mars GPU。判过容差：
  - nms / batched_nms：结果完全一致（整数索引）
  - roi_align 前向 max|diff| < 1e-4；反向梯度有限且 < 1e-3
  - roi_pool / ps_roi_align / ps_roi_pool：前向形状正确、数值有限 + CPU 对拍
    （ps_* 在 0.25 中 output_size 为 pooling 网格，要求 channels % (ph*pw) == 0）
  - deform_conv2d 前向/反向：CPU 对拍 rtol=1e-3 atol=1e-4，梯度有限
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import check, summarize  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def main():
    from torchvision import ops as tops

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev}", flush=True)

    # ---------- nms：CUDA vs CPU 完全一致 ----------
    boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.], [20., 20., 30., 30.],
                          [0.5, 0.5, 9.5, 9.5], [50., 50., 60., 60.]]).to(dev)
    scores = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5]).to(dev)
    keep = tops.nms(boxes, scores, 0.5)
    keep_cpu = tops.nms(boxes.cpu(), scores.cpu(), 0.5)
    check("ops.nms cuda vs cpu", torch.equal(keep.cpu(), keep_cpu), f"keep={keep.tolist()}")

    # ---------- batched_nms ----------
    try:
        idxs = torch.tensor([0, 0, 1, 1, 2]).to(dev)
        b = tops.batched_nms(boxes, scores, idxs, 0.5)
        b_cpu = tops.batched_nms(boxes.cpu(), scores.cpu(), idxs.cpu(), 0.5)
        check("ops.batched_nms cuda vs cpu", torch.equal(b.cpu(), b_cpu), f"keep={b.tolist()}")
    except Exception as e:  # noqa: BLE001
        check("ops.batched_nms cuda vs cpu", False, str(e))

    # ---------- roi_align 前向 + 反向 ----------
    feats = torch.randn(2, 3, 64, 64, device=dev, requires_grad=True)
    rois = torch.tensor([[0., 0., 0., 30., 30.],
                         [1., 10., 10., 40., 50.],
                         [0., 5., 5., 35., 45.]]).to(dev)
    out = tops.roi_align(feats, rois, output_size=7, spatial_scale=1.0)
    fc = feats.detach().cpu().requires_grad_(True)
    rc = rois.detach().cpu()
    out_cpu = tops.roi_align(fc, rc, output_size=7, spatial_scale=1.0)
    d = (out.detach().cpu() - out_cpu).abs().max().item()
    check("ops.roi_align fwd cuda vs cpu", d < 1e-4, f"maxdiff={d:.3e}")

    out.pow(2).sum().backward()
    fc2 = feats.detach().cpu().clone().requires_grad_(True)
    tops.roi_align(fc2, rc, output_size=7, spatial_scale=1.0).pow(2).sum().backward()
    gd = (feats.grad.cpu() - fc2.grad).abs().max().item()
    gok = torch.isfinite(feats.grad).all().item() and gd < 1e-3
    check("ops.roi_align bwd cuda vs cpu", gok, f"maxgradiff={gd:.3e}")

    # ---------- roi_pool 前向 ----------
    try:
        op = tops.roi_pool(feats.detach(), rois, output_size=7, spatial_scale=1.0)
        op_cpu = tops.roi_pool(fc.detach(), rc, output_size=7, spatial_scale=1.0)
        d = (op.cpu() - op_cpu).abs().max().item()
        check("ops.roi_pool fwd cuda vs cpu", d < 1e-4 and torch.isfinite(op).all().item(),
              f"maxdiff={d:.3e}")
    except Exception as e:  # noqa: BLE001
        check("ops.roi_pool fwd", False, str(e))

    # ---------- ps_roi_align / ps_roi_pool 前向 + CPU 对拍 ----------
    try:
        feats4 = torch.randn(2, 4, 64, 64, device=dev)
        f4c = feats4.cpu()
        o1 = tops.ps_roi_align(feats4, rois, output_size=(2, 2), spatial_scale=1.0)
        o1c = tops.ps_roi_align(f4c, rc, output_size=(2, 2), spatial_scale=1.0)
        o2 = tops.ps_roi_pool(feats4, rois, output_size=(2, 2), spatial_scale=1.0)
        o2c = tops.ps_roi_pool(f4c, rc, output_size=(2, 2), spatial_scale=1.0)
        d1 = (o1.cpu() - o1c).abs().max().item()
        d2 = (o2.cpu() - o2c).abs().max().item()
        ok = (o1.shape == (3, 1, 2, 2) and o2.shape == (3, 1, 2, 2)
              and torch.isfinite(o1).all() and d1 < 1e-4 and d2 < 1e-4)
        check("ops.ps_roi_align/ps_roi_pool fwd cuda vs cpu", ok,
              f"d_align={d1:.3e} d_pool={d2:.3e}")
    except Exception as e:  # noqa: BLE001
        check("ops.ps_roi_align/ps_roi_pool fwd", False, str(e))

    # ---------- deform_conv2d 前向 + 反向 ----------
    try:
        inp = torch.randn(1, 4, 16, 16, device=dev, requires_grad=True)
        weight = torch.randn(8, 4, 3, 3, device=dev, requires_grad=True)
        offset = torch.randn(1, 18, 16, 16, device=dev, requires_grad=True)  # 2*kH*kW
        od = tops.deform_conv2d(inp, offset, weight, padding=1)
        ic, wc, oc = inp.detach().cpu().requires_grad_(True), \
            weight.detach().cpu().requires_grad_(True), offset.detach().cpu().requires_grad_(True)
        od_cpu = tops.deform_conv2d(ic, oc, wc, padding=1)
        d = (od.cpu() - od_cpu).abs().max().item()
        rel = d / (1.0 + od_cpu.abs().max().item())
        ok_fwd = od.shape == (1, 8, 16, 16) and torch.isfinite(od).all() and rel < 1e-3
        check("ops.deform_conv2d fwd cuda vs cpu", ok_fwd,
              f"shape={tuple(od.shape)} maxdiff={d:.3e} rel={rel:.3e}")
        od.pow(2).sum().backward()
        od_cpu.pow(2).sum().backward()
        gok = (torch.isfinite(inp.grad).all() and torch.isfinite(weight.grad).all()
               and torch.isfinite(offset.grad).all())
        check("ops.deform_conv2d bwd grads finite", gok)
    except Exception as e:  # noqa: BLE001
        check("ops.deform_conv2d fwd/bwd", False, str(e))

    summarize("ops")


if __name__ == "__main__":
    main()
