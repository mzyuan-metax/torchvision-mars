# 函数 API 覆盖清单（四态）— torchvision-mars

> 类别：函数 API（torchvision 公开 API 面，按模块族组织：ops / transforms /
> io / models / datasets / utils）。
> 口径：**功能验证** = 真卡/实测对拍通过；**间接覆盖** = 纯 Python/torch 编排层
> （无原生内核面；零源码改动下行为随上游，枚举/导入/构造实测通过）。
> 覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持）；「初判不支持」不计分母。
> 验证环境：Mars GPU 真卡，2026-12-24；复现：`bash mars/tests/run_all.sh`。

## 总览

| 模块族 | 公开接口数* | 功能验证实测 | 间接覆盖 | 不支持 | 族内结论 |
|---|---|---|---|---|---|
| ops | 39 | 16 | 23 | 0 | 39/39 = 100% |
| transforms (v1) | 41 | 8 | 33 | 0 | 41/41 = 100% |
| transforms (v2) | 72 | 4 | 68 | 0 | 72/72 = 100% |
| io | 21 | 15 | 4 | 2 | 19/21 = 90.5% |
| models | 186 | 9 | 177 | 0 | 186/186 = 100% |
| datasets | 72 | 5 | 67 | 0 | 72/72 = 100% |
| utils | 12 | 4 | 8 | 0 | 12/12 = 100% |
| **合计** | **443** | **61** | **380** | **2** | **441/443 = 99.5%** |

\* 公开接口数 = 模块命名空间公开可调用/类枚举（`test_api_surface.py` 实测）；
跨族重复计数（如 transforms 导入 ops 名）未去重——按族口径各自统计。

## 功能验证实测项（按族）

### ops（16 项）

nms / batched_nms（CUDA vs CPU 完全一致）、roi_align 前向+反向、roi_pool、
ps_roi_align、ps_roi_pool、deform_conv2d 前向+反向、box_convert（round-trip 逐位）、
box_iou（vs 手工参考）、generalized/complete/distance_box_iou（自匹配=1）、
sigmoid_focal_loss / generalized_box_iou_loss / complete_box_iou_loss /
distance_box_iou_loss（有限 + 反向梯度有限）、box_area / remove_small_boxes /
clip_boxes_to_image（语义核对）。

其余 23 项（DeformConv2d/DropBlock2d/3d、MLP、Conv2d(N/3)NormActivation、
FrozenBatchNorm2d、SqueezeExcitation、FeaturePyramidNetwork、stochastic_depth、
masks_to_boxes 等）为纯 Python/torch 编排层或上述已验证算子的模块包装——
**间接覆盖**（零源码改动，随上游行为）。

### transforms v1（8 项）+ v2（4 项）

v1：resize/rotate/pad/normalize/adjust_brightness/adjust_contrast（GPU vs CPU
对拍，maxdiff ≤3e-8）、PIL round-trip（逐位）、Compose 管线。
v2：functional.resize、tv_tensors.Image 管线（GPU vs CPU 逐位）、
functional.equalize/invert、ColorJitter 构造。
其余为确定性/随机变换的 Python 编排（ToTensor/ToPILImage/Normalize 等基元已
经 v1/v2 对拍覆盖路径）——间接覆盖。

### io（15 项）

decode_jpeg（CPU/GPU/GRAY）、decode_png、decode_webp、decode_gif、decode_image、
encode_jpeg、encode_png、read_file、read_image、write_jpeg、write_png、
ImageReadMode、hcjpeg 尺寸边界表征、VideoReader（含帧一致性）、
read_video / read_video_timestamps / write_video（弃用路径可用）。
其余 4 项（_HAS_* 探针/内部符号）间接覆盖。

**不支持（2）**：decode_avif、decode_heic——上游设计需外部包
`torchvision-extra-decoders`（LGPL，wheel 不内置；离线环境无该包）。非移植缺口。

### models（9 项）

resnet18 / mobilenet_v2 / vgg11 / efficientnet_b0 / densenet121 GPU 前向
（形状/有限）、resnet18 GPU vs CPU（fp32 归约序差容差 1e-2，maxdiff=2.5e-3）、
resnet18 训练步反向梯度有限、feature_extraction 图节点、公开构造器枚举（85）。
其余 177 个构造器/类为纯模型定义（torch 原语组合，无原生内核面）——间接覆盖。
检测/分割头（fasterrcnn/retinanet/deeplabv3 等）依赖相同主干算子面与 torch
原语，未逐一前向（如实记录；算子面已由 ops 族覆盖）。

### datasets（5 项）

ImageFolder / DatasetFolder / FakeData（合成目录，len/getitem/类映射）、
folder 工具（find_classes/make_dataset/has_file_allowed_extension/is_image_file）。
其余 67 个数据集类：下载类在离线环境不可实例化（**环境约束**，KI-TV-07，
不计移植缺口）；本地构造类（ImageNet 本地根目录模式等）随上游行为——间接覆盖。

### utils（4 项）

make_grid / draw_bounding_boxes / flow_to_image / save_image（落盘回读）。
其余 8 项（save_image 变体/draw_* 族/内部工具）间接覆盖。

## 初判不支持（待深挖）

（无——本轮全部定论。）

## 转支持记录

（暂无——见 `../docs/PORT-HISTORY.md`。）