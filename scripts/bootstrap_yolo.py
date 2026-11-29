"""Estimate paired 95% bootstrap intervals for the fixed-cutoff YOLO upgrade."""

import argparse
from pathlib import Path

import numpy as np

from p48_patch.benchmark import write_json
from verify_openimages import compact_manifest, match_at_iou50, operating_point, read_json


def f1(counts):
    tp, fp, fn = counts.T
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0)


def per_image_counts(ground: dict, records: list[dict], ids: dict[int, int]) -> np.ndarray:
    mapped = [dict(row, image_id=ids[row["image_id"]]) for row in records]
    result = np.zeros((len(ids), 3), dtype=int)
    for row in match_at_iou50(ground, mapped):
        counts = operating_point([row], 0.50, set())
        result[row["image_id"] - 1] = [counts[name] for name in ("tp", "fp", "fn")]
    if result[:, (0, 2)].sum() != len(ground["annotations"]):
        raise ValueError("Bootstrap counts did not cover every labelled person")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openimages", type=Path, default=Path("runs/openimages"))
    parser.add_argument("--upgrade", type=Path, default=Path("runs/yolov8s"))
    args = parser.parse_args()
    external = read_json(args.openimages / "ground_truth.json")
    compact, ids = compact_manifest(external)
    baseline = read_json(args.openimages / "yolo.json")
    upgrade = read_json(args.upgrade / "openimages_predictions.json")
    negative = np.asarray([row["verified_negative"] for row in compact["images"]])
    rng = np.random.default_rng(48)
    # Resample whole scenes in pairs and preserve the chosen positive/negative mix.
    count = 5000
    groups = [np.flatnonzero(mask) for mask in (negative, ~negative)]
    draws = np.concatenate([rng.choice(group, size=(count, len(group)), replace=True) for group in groups], axis=1)
    out = {}
    lines = [
        "# Open Images improvement uncertainty", "",
        "Paired bootstrap over 5,000 image resamples at confidence 0.50 and IoU 0.50.",
        "Each resample preserves the 90 positive and 70 verified negative scenes.", "",
        "| Condition | YOLOv8n F1 | YOLOv8s F1 | F1 gain | 95% bootstrap interval for gain |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition in ("clean", "occluded"):
        before = per_image_counts(compact, baseline[condition], ids)
        after = per_image_counts(compact, upgrade[condition], ids)
        low, high = np.quantile(f1(after[draws].sum(axis=1)) - f1(before[draws].sum(axis=1)), [0.025, 0.975])
        before_f1, after_f1 = (float(f1(array.sum(axis=0))) for array in (before, after))
        out[condition] = {
            "yolov8n_counts": dict(zip(("tp", "fp", "fn"), before.sum(axis=0).tolist(), strict=True)),
            "yolov8s_counts": dict(zip(("tp", "fp", "fn"), after.sum(axis=0).tolist(), strict=True)),
            "yolov8n_f1": before_f1, "yolov8s_f1": after_f1,
            "f1_gain": after_f1-before_f1, "bootstrap_interval": [float(low), float(high)],
        }
        lines.append(
            f"| {condition} | {before_f1:.1%} | {after_f1:.1%} | {100*(after_f1-before_f1):+.1f} points | "
            f"{100*low:+.1f} to {100*high:+.1f} points |"
        )
    lines.extend(["", "This interval measures sampling variability within the selected benchmark. It does not cover new deployment domains."])
    write_json(args.upgrade / "bootstrap.json", out)
    (args.upgrade / "uncertainty.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((args.upgrade / "uncertainty.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
