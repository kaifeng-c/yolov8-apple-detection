"""Train and run YOLOv8 apple detectors."""
import argparse
import csv
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
TASKS = ("detection", "ripeness")


def config(task):
    return yaml.safe_load((ROOT / "configs" / f"{task}.yaml").read_text())


def prepare(task, data, out):
    spec = config(task)
    data = data.resolve()
    for split in ("train", "val"):
        folder = data / spec[split]
        labels = data / "labels" / split
        images = [p for p in folder.iterdir() if p.suffix.lower() in
                  {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
        if not images:
            raise ValueError(f"No images in {folder}")
        positives = 0
        for image in images:
            label = labels / (image.stem + ".txt")
            for line in label.read_text().splitlines():
                if not line.strip():
                    continue
                cls, x, y, w, h = map(float, line.split())
                if not (cls in range(len(spec["names"])) and
                        0 <= x <= 1 and 0 <= y <= 1 and
                        0 < w <= 1 and 0 < h <= 1):
                    raise ValueError(f"Invalid annotation in {label}: {line}")
                positives += 1
        if not positives:
            raise ValueError(f"No positive labels in {split}")
    if (data / spec["train"]).samefile(data / spec["val"]):
        raise ValueError("Use separate train and validation folders")
    spec["path"] = data.as_posix()
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{task}.yaml"
    target.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return target


def export(results, task, out):
    names = config(task)["names"]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "counts.csv").open("w", newline="", encoding="utf-8") as a, (
        out / "objects.csv"
    ).open("w", newline="", encoding="utf-8") as b:
        counts, objects = csv.writer(a), csv.writer(b)
        counts.writerow(["image", *names, "total"])
        objects.writerow(["image", "class", "confidence", "x_px", "y_px", "area_px2"])
        for result in results:
            image = Path(result.path).name
            hist = [0] * len(names)
            boxes = result.boxes.cpu()
            for box, score, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(),
                                       boxes.cls.tolist(), strict=True):
                x1, y1, x2, y2 = box
                if x2 <= x1 or y2 <= y1:
                    continue
                idx = int(cls)
                hist[idx] += 1
                objects.writerow([image, names[idx], round(score, 5), (x1+x2)/2,
                                  result.orig_shape[0] - (y1+y2)/2,
                                  round(math.pi*(x2-x1)*(y2-y1)/4, 3)])
            counts.writerow([image, *hist, sum(hist)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train", "predict"))
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.action != "predict":
        if not args.data:
            parser.error("--data is required")
        spec = prepare(args.task, args.data, args.out)
        print(f"Checked dataset: {spec}")
        if args.action == "check":
            return
        from ultralytics import YOLO
        YOLO(str(args.weights or "yolov8s.pt")).train(
            data=str(spec.resolve()), epochs=args.epochs, device=args.device,
            project=str(args.out.resolve()), name=args.task)
        return

    if not args.weights or not args.weights.is_file() or not args.source or not args.source.exists():
        parser.error("Provide existing --weights and --source paths")
    from ultralytics import YOLO
    model = YOLO(str(args.weights), task="detect")
    if list(model.names.values()) != config(args.task)["names"]:
        parser.error("Checkpoint class names/order do not match the selected task")
    results = model.predict(source=str(args.source), stream=True, device=args.device,
                            conf=0.25, iou=0.4, agnostic_nms=True, save=True,
                            project=str(args.out.resolve()), name="predictions")
    export(results, args.task, args.out)


if __name__ == "__main__":
    main()
