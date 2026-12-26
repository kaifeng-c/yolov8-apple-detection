# Experiment notes / 实验记录

The original report describes manual ripeness annotations for 33 images. The archived training script selects YOLOv8s, 100 epochs and Ultralytics 8.0.216. Both dataset configurations pointed validation at training images. The archived predictions therefore support descriptive analysis only. No independent detection mAP or ripeness accuracy is reported here.

| Historical output | Value |
|---|---:|
| Images | 200 |
| Detections | 2,853 |
| Mean per image | 14.265 |
| Maximum per image | 100 |
| 0–20% / 20–40% / 40–60% / 60–80% / 80–100% | 74 / 41 / 256 / 212 / 2,270 |

Run `python report.py` to regenerate the figure from the two archived tables in `results/`. The object table has no image identifiers. Matching totals do not establish a row-level mapping. The old script cast coordinates to unsigned 8-bit integers, so positions and areas may be distorted. The plot shows recorded values without correction.

The refactored code targets Ultralytics 8.3.228. It keeps floating-point coordinates and uses class-agnostic NMS once (confidence 0.25, IoU 0.4). New object rows include the file name, class and confidence. For an image of height H, centers are measured from the bottom left as ((x1+x2)/2, H−(y1+y2)/2). Ellipse area is π × width × height / 4 in square pixels. Camera distance and perspective affect apparent size.

原报告记载人工标注了 33 张图的成熟度。历史配置中训练和验证共用图片，不能证明泛化性能。旧脚本的坐标可能溢出，历史明细也缺少图片编号，因此只展示原始分布。新版坐标以左下角为原点，椭圆面积仅表示图像中的相对大小，无法直接推算重量。新版未重新训练或复测历史模型。
