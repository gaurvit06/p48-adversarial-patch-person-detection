"""Plot person AP from a completed benchmark run."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing metrics.json")
    args = parser.parse_args()
    metrics = json.loads((args.run / "metrics.json").read_text(encoding="utf-8"))
    levels = [
        ("Clean", "clean", "jpeg"),
        ("Two rectangles", "occluded", "occluded_jpeg"),
        ("Four rectangles", "more_occluded", "more_occluded_jpeg"),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(10.5, 3.9), sharey=True, layout="constrained")
    for axis, (detector, conditions) in zip(axes, metrics.items(), strict=True):
        original = [100 * conditions[condition]["person_ap"] for _, condition, _ in levels]
        encoded = [100 * conditions[condition]["person_ap"] for _, _, condition in levels]
        axis.plot(range(len(levels)), original, color="#175676", marker="o", label="Original")
        axis.plot(range(len(levels)), encoded, color="#a63d24", marker="s", linestyle="--", label="JPEG")
        axis.set_title(detector)
        axis.set_xticks(range(len(levels)), [label for label, _, _ in levels])
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Person AP50–95 (points)")
    axes[0].legend(frameon=False)
    fig.savefig(args.run / "person_ap.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
