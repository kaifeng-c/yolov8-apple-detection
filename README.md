# Apple detection and ripeness estimation with YOLOv8

[中文说明](README_CN.md) · [Data format](docs/dataset.md) · [Experiment notes](docs/experiments.md)

Count apples in orchard photos, locate their centers and estimate their apparent size. Choose a single-class detector or a five-class model that assigns each detected apple a visual ripeness range.

![Historical distributions of counts, ripeness and center positions](assets/summary.png)

The archived run produced **2,853 detections across 200 images**. Of these, 2,270 fell in the highest ripeness bin. These are predictions. No ground-truth comparison is available for this run.

## Try it without weights

Use Python 3.11–3.13 in a virtual environment. Run commands from the repository root. Tested on Windows with Python 3.13.2.

```sh
python -m venv .venv
# PowerShell
.venv/Scripts/Activate.ps1
# On Linux or macOS use: source .venv/bin/activate
python -m pip install -r requirements.txt
python report.py
python -m unittest -v
```

The report verifies the archived CSV totals and rebuilds the figure. Tests use generated images, the Ultralytics dataset loader and synthetic detection results. They mock the training and inference calls.

## Use your own images

Prepare a [YOLO dataset](docs/dataset.md). Images, annotations and trained weights are not included. The following example uses five classes. For apple-only detection use `--task detection` throughout with single-class labels.

```sh
python apple.py check --task ripeness --data data/orchard
python apple.py train --task ripeness --data data/orchard --epochs 100
python apple.py predict --task ripeness --weights outputs/ripeness/weights/best.pt --source data/orchard/images/val
```

Training starts from YOLOv8s and may download pretrained weights. Supply a trusted local checkpoint with `--weights` to override it. CPU is the default. Use `--device 0` with a CUDA-enabled PyTorch installation. Repeated runs may increment the run directory. Use the checkpoint path printed by training.

Prediction writes annotated images, per-image `counts.csv` and per-detection `objects.csv` under `outputs/`. Use a fresh `--out` directory to preserve previous CSVs. The two tasks require separate checkpoints with matching names and class order.

## License

[AGPL-3.0](LICENSE) for code. See [data provenance](docs/dataset.md) for the archived results.
