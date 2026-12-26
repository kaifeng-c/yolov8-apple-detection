"""Rebuild the historical summary without model weights."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / "results" / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    rows = read("counts.csv")
    points = read("objects.csv")
    bins = ["20%", "40%", "60%", "80%", "100%"]
    totals = [int(r["total"]) for r in rows]
    for row in rows:
        if sum(int(row[k]) for k in bins) != int(row["total"]):
            raise ValueError(row["image"])
    if sum(totals) != len(points):
        raise ValueError("Object and image totals differ")
    print(f"{len(rows)} images | {len(points)} boxes | mean {sum(totals)/len(rows):.3f}")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    a, b, c = axes
    a.hist(totals, bins=range(0, max(totals)+6, 5), color="#237667", rwidth=.86)
    a.set(xlabel="Detections per image", ylabel="Images")
    bars = b.barh(range(5), [sum(int(r[k]) for r in rows) for k in bins],
                  color=["#30765a", "#79a553", "#d5ac43", "#e28346", "#c34638"])
    b.set_yticks(range(5), [f"{i*20}–{i*20+20}%" for i in range(5)])
    b.bar_label(bars, padding=4)
    b.margins(x=.24)
    b.set_xlabel("Detections")
    c.scatter([float(p["x_px"]) for p in points], [float(p["y_px"]) for p in points],
              s=5, alpha=.25, color="#237667", edgecolors="none")
    c.set(xlabel="Horizontal position (px)", ylabel="Height from bottom (px)")
    for ax, title in zip(axes, ["Count distribution", "Visual ripeness", "Recorded centers"]):
        ax.set_title(title, loc="left", fontweight="bold", pad=14)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0, pad=6)
    fig.savefig(ROOT / "assets" / "summary.png", dpi=150)


if __name__ == "__main__":
    main()
