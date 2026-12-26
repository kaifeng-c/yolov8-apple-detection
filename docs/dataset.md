# Data format / 数据说明

Use separate directories for each task. Split by orchard or capture session where possible to avoid near-duplicate photos across splits.

```text
data/orchard/
  images/train/a.jpg
  images/val/b.jpg
  labels/train/a.txt
  labels/val/b.txt
```

Use flat folders and unique file stems. Each image needs a matching UTF-8 text file. Leave it empty for background images. Each split needs at least one positive example. Each row represents one bounding box in normalized YOLO coordinates, measured from the upper left.

每张图片对应一个同名文本文件。每行依次填写类别编号、中心横坐标、中心纵坐标、宽、高，坐标与尺寸按图像宽高归一化。训练集和验证集应独立。示例为居中、宽占 20%、高占 30% 的目标。

```text
0 0.50 0.50 0.20 0.30
```

| ID | detection | ripeness | Visual range / 外观分档 |
|---|---|---|---|
| 0 | Apple | 100% | 80–100% |
| 1 | — | 80% | 60–80% |
| 2 | — | 60% | 40–60% |
| 3 | — | 40% | 20–40% |
| 4 | — | 20% | 0–20% |

The percentage labels denote bin upper limits. Preserve the exact strings and order in the checkpoint. For detection, map every apple to ID 0. The check command validates label structure and writes a local dataset YAML under the output directory. It does not verify annotation quality or image uniqueness.

历史统计来自 2023 APMCM A 题提供的图像。[背景说明](https://blog.csdn.net/weixin_43292788/article/details/134638163)仅供了解来源。仓库只收录衍生统计，未附原始数据。

Historical results were derived from images supplied for 2023 APMCM Problem A. No upstream dataset identity or redistribution rights for original images are assumed.
