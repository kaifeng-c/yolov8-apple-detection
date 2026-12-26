# 基于 YOLOv8 的苹果检测与成熟度估计

[English](README.md) · [标注规范](docs/dataset.md) · [实验记录](docs/experiments.md)

输入果园照片，输出每张图的苹果数量、每个检测框的中心位置和椭圆面积。单类模型适合计数，五类模型还能按外观估计成熟度区间。

![历史结果统计](assets/summary.png)

历史记录覆盖 200 张图，共检出 2,853 个目标，其中 2,270 个位于最高成熟度档。统计描述的是模型输出，不能据此计算准确率。

## 无需权重即可体验

建议使用 Python 3.11 至 3.13。以下命令在项目根目录的 PowerShell 中执行。Linux 和 macOS 用户请将激活命令换成 `source .venv/bin/activate`。

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python report.py
python -m unittest -v
```

报告脚本校验两份历史表并重新生成上图。测试使用合成图片、真实的数据加载器和预设检测框，模拟训练和预测调用。

## 使用自己的数据

仓库未附原图、标注或训练权重。按[数据说明](docs/dataset.md)准备数据后执行以下命令。只做苹果检测时，三条命令均改用 `--task detection`，同时换成单类标注。

```sh
python apple.py check --task ripeness --data data/orchard
python apple.py train --task ripeness --data data/orchard --epochs 100
python apple.py predict --task ripeness --weights outputs/ripeness/weights/best.pt --source data/orchard/images/val
```

训练默认使用 CPU，首次可能下载 YOLOv8s 预训练权重。可用 `--weights` 指定可信的本地权重，支持 CUDA 的环境可加 `--device 0`。重复训练时以实际输出的权重路径为准。

预测支持单张图片或图片目录。标注图、逐图计数表和逐目标明细保存在 `outputs/` 下。再次预测会覆盖同名 CSV，可用 `--out` 指定新目录。代码采用 [AGPL-3.0](LICENSE)。
