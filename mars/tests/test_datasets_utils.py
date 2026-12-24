"""datasets（本地构造，无下载）+ utils 数据工具测试。

条件：无 GPU 也可跑（纯 CPU 数据面）。
判过口径：合成目录结构上 ImageFolder / DatasetFolder / FakeData 的 len/getitem/
类映射正确；folder 工具函数（find_classes/has_file_allowed_extension/is_image_file/
make_dataset）与 utils（make_grid/save_image/draw_bounding_boxes/flow_to_image）
行为正确。（crop/resize 属 transforms.functional 面，见 test_transforms.py。）
说明：需联网下载的数据集（CIFAR10/COCO/ImageNet 等）离线环境不可用——如实记录，
属环境约束而非移植缺口，不计入支持面缺口。
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import check, smooth_image, summarize  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402


def _make_tree(root):
    """2 类 × 3 图 合成目录树。"""
    for cls in ("cat", "dog"):
        d = os.path.join(root, cls)
        os.makedirs(d, exist_ok=True)
        for i in range(3):
            arr = np.full((32, 32, 3), 10 * i + (0 if cls == "cat" else 100),
                          dtype=np.uint8)
            Image.fromarray(arr).save(os.path.join(d, f"img{i}.png"))


def main():
    from torchvision import transforms as T
    from torchvision import utils as tu
    from torchvision.datasets import DatasetFolder, FakeData, ImageFolder
    from torchvision.datasets.folder import (find_classes, has_file_allowed_extension,
                                              is_image_file, make_dataset)

    with tempfile.TemporaryDirectory() as td:
        root = os.path.join(td, "data")
        _make_tree(root)

        # ---------- ImageFolder（ToTensor transform → tensor 样本） ----------
        try:
            ds = ImageFolder(root, transform=T.ToTensor())
            sample, label = ds[0]
            ok = (len(ds) == 6 and ds.classes == ["cat", "dog"]
                  and tuple(sample.shape) == (3, 32, 32) and label in (0, 1))
            check("datasets.ImageFolder (synthetic tree)", ok,
                  f"len={len(ds)} classes={ds.classes} sample={tuple(sample.shape)}")
        except Exception as e:  # noqa: BLE001
            check("datasets.ImageFolder", False, str(e))

        # ---------- DatasetFolder（通用 loader） ----------
        try:
            ds = DatasetFolder(root, loader=lambda p: np.array(Image.open(p)),
                               extensions=(".png",))
            # DatasetFolder.__getitem__ 返回 (sample, target)
            s, target = ds[0]
            ok = (len(ds) == 6 and isinstance(s, np.ndarray) and s.shape[:2] == (32, 32)
                  and target in (0, 1))
            check("datasets.DatasetFolder", ok,
                  f"len={len(ds)} type={type(s).__name__} target={target}")
        except Exception as e:  # noqa: BLE001
            check("datasets.DatasetFolder", False, str(e))

        # ---------- folder 工具函数 ----------
        try:
            classes = find_classes(root)
            n_files = len(make_dataset(root, extensions=".png"))
            ok = (classes[0] == ["cat", "dog"] and n_files == 6
                  and has_file_allowed_extension("a.png", (".png",))
                  and not has_file_allowed_extension("a.txt", (".png",))
                  and is_image_file(os.path.join(root, "cat", "img0.png")))
            check("datasets.folder utils (find_classes/make_dataset/...)", ok,
                  f"classes={classes[0]} files={n_files}")
        except Exception as e:  # noqa: BLE001
            check("datasets.folder utils", False, str(e))

    # ---------- FakeData ----------
    try:
        ds = FakeData(size=10, image_size=(3, 32, 32), num_classes=5, transform=None)
        s, l = ds[3]
        # transform=None 时样本可能为 PIL Image 或 Tensor——np.asarray 统一取形状
        shp = tuple(np.asarray(s).shape)
        check("datasets.FakeData",
              len(ds) == 10 and shp in ((3, 32, 32), (32, 32, 3)) and l < 5,
              f"len={len(ds)} sample={shp} label={l}")
    except Exception as e:  # noqa: BLE001
        check("datasets.FakeData", False, str(e))

    # ---------- utils 数据工具（make_grid/draw_bounding_boxes/flow_to_image/save_image） ----------
    try:
        t = torch.rand(3, 48, 64)
        grid = tu.make_grid([t, t], nrow=2, padding=0)
        boxes = torch.tensor([[10.0, 10.0, 40.0, 30.0]])
        drawn = tu.draw_bounding_boxes(t, boxes, colors="red")
        flow = torch.rand(2, 48, 64)
        flow_img = tu.flow_to_image(flow)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "g.png")
            tu.save_image(grid, p)
            back = Image.open(p)
        ok = (grid.shape[0] == 3 and grid.shape[-1] == 64 * 2
              and drawn.shape == t.shape and flow_img.shape[0] == 3
              and back.size == (64 * 2, 48))
        check("utils make_grid/draw_bounding_boxes/flow_to_image/save_image", ok,
              f"grid={tuple(grid.shape)} drawn={tuple(drawn.shape)} "
              f"flow={tuple(flow_img.shape)}")
    except Exception as e:  # noqa: BLE001
        check("utils make_grid/draw_bounding_boxes/flow_to_image/save_image", False, str(e))

    summarize("datasets_utils")


if __name__ == "__main__":
    main()
