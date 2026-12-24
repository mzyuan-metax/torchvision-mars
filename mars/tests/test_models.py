"""模型库测试：代表性模型 GPU 前向（随机权重，无需下载）+ GPU vs CPU 对拍。

条件：Mars GPU。判过口径：
  - 输出形状正确、数值有限；
  - resnet18 GPU vs CPU 输出 allclose(rtol=1e-2, atol=1e-2)（随机权重、fp32；
    GPU/CPU 卷积归约顺序不同，fp32 深层网络实测 maxdiff ~2.5e-3，容差取 1e-2）；
  - resnet18 训练步（loss.backward）梯度有限；
  - feature_extraction 图节点提取冒烟。
覆盖模型族：resnet / mobilenet / vgg / efficientnet / densenet（分类主干）。
检测/分割头（fasterrcnn 等）依赖相同主干算子面，不在本套重复（如实记录于报告）。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import check, summarize  # noqa: E402

import torch  # noqa: E402


def main():
    import torchvision.models as tmodels

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev}", flush=True)

    # ---------- 代表性模型前向（weights=None 随机权重） ----------
    cases = [
        ("resnet18", tmodels.resnet18(weights=None), (2, 3, 224, 224), 1000),
        ("mobilenet_v2", tmodels.mobilenet_v2(weights=None), (2, 3, 224, 224), 1000),
        ("vgg11", tmodels.vgg11(weights=None), (1, 3, 224, 224), 1000),
        ("efficientnet_b0", tmodels.efficientnet_b0(weights=None), (1, 3, 224, 224), 1000),
        ("densenet121", tmodels.densenet121(weights=None), (1, 3, 224, 224), 1000),
    ]
    for name, model, shape, n_cls in cases:
        try:
            m = model.to(dev).eval()
            x = torch.randn(*shape, device=dev)
            with torch.no_grad():
                y = m(x)
            ok = y.shape == (shape[0], n_cls) and torch.isfinite(y).all().item()
            check(f"models.{name} fwd gpu", ok, f"shape={tuple(y.shape)}")
        except Exception as e:  # noqa: BLE001
            check(f"models.{name} fwd gpu", False, str(e))

    # ---------- resnet18 GPU vs CPU 输出对拍 ----------
    try:
        torch.manual_seed(1)
        m_g = tmodels.resnet18(weights=None).to(dev).eval()
        torch.manual_seed(1)
        m_c = tmodels.resnet18(weights=None).eval()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            yg = m_g(x.to(dev))
            yc = m_c(x)
        ok = torch.allclose(yg.cpu(), yc, rtol=1e-2, atol=1e-2)
        d = (yg.cpu() - yc).abs().max().item()
        check("resnet18 fwd gpu vs cpu (rtol/atol=1e-2)", ok, f"maxdiff={d:.3e}")
    except Exception as e:  # noqa: BLE001
        check("resnet18 fwd gpu vs cpu", False, str(e))

    # ---------- resnet18 训练步（前向+反向梯度有限） ----------
    try:
        m = tmodels.resnet18(weights=None).to(dev)
        x = torch.randn(2, 3, 224, 224, device=dev)
        y = m(x)
        loss = y.pow(2).mean()
        loss.backward()
        grads_ok = all(p.grad is not None and torch.isfinite(p.grad).all().item()
                       for p in m.parameters() if p.grad is not None)
        check("resnet18 train step (backward) grads finite", grads_ok, f"loss={loss.item():.3f}")
    except Exception as e:  # noqa: BLE001
        check("resnet18 train step", False, str(e))

    # ---------- feature_extraction 冒烟 ----------
    try:
        from torchvision.models import feature_extraction as fx
        m = tmodels.resnet18(weights=None).to(dev).eval()
        names, _ = fx.get_graph_node_names(m)
        check("feature_extraction.get_graph_node_names", len(names) > 0,
              f"nodes={len(names)}")
    except Exception as e:  # noqa: BLE001
        check("feature_extraction", False, str(e))

    # ---------- 模型库规模（信息项） ----------
    try:
        pub = [n for n in dir(tmodels) if not n.startswith("_")
               and callable(getattr(tmodels, n)) and n[0].islower()]
        check("models public constructors enumerated", len(pub) > 30, f"count={len(pub)}")
    except Exception as e:  # noqa: BLE001
        check("models public constructors", False, str(e))

    summarize("models")


if __name__ == "__main__":
    main()
