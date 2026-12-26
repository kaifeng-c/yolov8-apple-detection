import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from ultralytics.engine.results import Results
from ultralytics.data.dataset import YOLODataset

import apple


class TestApple(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for split in ("train", "val"):
            for folder in ("images", "labels"):
                (self.root / folder / split).mkdir(parents=True)
            Image.new("RGB", (640, 480), "green" if split == "train" else "red").save(
                self.root / "images" / split / "a.jpg")
            (self.root / "labels" / split / "a.txt").write_text("0 .5 .5 .2 .3")

    def test_dataset(self):
        for task in apple.TASKS:
            path = apple.prepare(task, self.root, self.root)
            spec = apple.yaml.safe_load(path.read_text(encoding="utf-8"))
            for split in ("train", "val"):
                ds = YOLODataset(img_path=str(Path(spec["path"]) / spec[split]),
                                 data=spec, augment=False)
                self.assertEqual(len(ds[0]["bboxes"]), 1)

    def test_wrong_class(self):
        (self.root / "labels/train/a.txt").write_text("4 .5 .5 .2 .3")
        with self.assertRaises(ValueError):
            apple.prepare("detection", self.root, self.root)

    def test_predict_cli(self):
        weights = self.root / "best.pt"
        weights.touch()
        names = dict(enumerate(apple.config("ripeness")["names"]))
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        boxes = np.array([[300, 100, 500, 200, .92, 4]], dtype=np.float32)
        results = [Results(img, "a.jpg", names, boxes=boxes),
                   Results(img, "b.jpg", names, boxes=boxes[:0])]
        with patch("ultralytics.YOLO") as factory, patch("sys.argv", [
            "apple.py", "predict", "--task", "ripeness", "--weights", str(weights),
            "--source", str(self.root / "images/train"), "--out", str(self.root)]):
            factory.return_value.names = names
            factory.return_value.predict.return_value = iter(results)
            apple.main()
        counts = list(csv.DictReader((self.root / "counts.csv").read_text().splitlines()))
        self.assertEqual([r["total"] for r in counts], ["1", "0"])
        self.assertEqual(counts[0]["20%"], "1")
        obj, = csv.DictReader((self.root / "objects.csv").read_text().splitlines())
        self.assertEqual((obj["x_px"], obj["y_px"]), ("400.0", "330.0"))
        self.assertAlmostEqual(float(obj["area_px2"]), 15707.963, places=3)

    def test_train_cli(self):
        with patch("ultralytics.YOLO") as factory, patch("sys.argv", [
            "apple.py", "train", "--task", "detection", "--data", str(self.root),
            "--out", str(self.root)]):
            apple.main()
            self.assertEqual(factory.return_value.train.call_args.kwargs["epochs"], 100)
