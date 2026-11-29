"""Summarize the audited benchmark and its main limitations."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from p48_patch.benchmark import CONDITIONS, score


def read_json(root: Path, name: str):
    return json.loads((root / name).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing completed benchmark results")
    args = parser.parse_args()
    root = args.run
    run = read_json(root, "run.json")
    ground_truth = read_json(root, "ground_truth.json")
    reported = read_json(root, "metrics.json")
    manifest_digest = hashlib.sha256((root / "ground_truth.json").read_bytes()).hexdigest()
    if run["ground_truth_sha256"] != manifest_digest:
        raise ValueError("Annotation manifest does not match the run metadata.")
    images = {image["id"] for image in ground_truth["images"]}
    box_count = sum(not row["iscrowd"] for row in ground_truth["annotations"])
    if len(images) != run["image_count"] or box_count != run["person_count"]:
        raise ValueError("Image or person count differs from the run metadata.")

    lines = [
        "# Detector robustness results", "",
        f"The {run['dataset'].upper()} run used {len(images)} images, {box_count} non-crowd person annotations, "
        f"seed {run['seed']}, and the {run['device']} device. Scores were recomputed from the saved predictions.",
        "",
    ]
    bin_counts = Counter()
    for ann in ground_truth["annotations"]:
        if not ann["iscrowd"]:
            area = ann["area"]
            bin_counts["small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"] += 1
    lines.append(
        f"The sample included {bin_counts['small']} small, {bin_counts['medium']} medium, and "
        f"{bin_counts['large']} large non-crowd person annotations. The bin boundaries use COCO area thresholds."
    )
    lines.append("")

    files = {"YOLOv8n": "yolo.json", "Faster R-CNN R50-FPN": "faster_rcnn.json"}
    for detector, filename in files.items():
        predictions = read_json(root, filename)
        if set(predictions) != set(CONDITIONS):
            raise ValueError(f"Missing or unexpected evaluation conditions in {filename}.")
        for name, detections in predictions.items():
            if any(row["image_id"] not in images for row in detections):
                raise ValueError(f"Predictions outside the ground-truth manifest in {filename}.")
            if score(ground_truth, detections) != reported[detector][name]:
                raise ValueError(f"Saved predictions and reported scores disagree for {detector}, {name}.")

        result = reported[detector]
        ap = {name: result[name]["person_ap"] * 100 for name in CONDITIONS}
        clean = result["clean"]
        lowest = min(
            (size for size in ("small", "medium", "large") if clean[f"ap_{size}"] is not None),
            key=lambda size: clean[f"ap_{size}"],
        )
        jpeg_changes = [
            ap["jpeg"] - ap["clean"],
            ap["occluded_jpeg"] - ap["occluded"],
            ap["more_occluded_jpeg"] - ap["more_occluded"],
        ]
        lines.extend([
            f"## {detector}", "",
            f"Clean person AP was {ap['clean']:.2f}. "
            f"The change from clean images to two rectangles was {ap['occluded'] - ap['clean']:+.2f} AP points. "
            f"Adding two more rectangles changed AP by {ap['more_occluded'] - ap['occluded']:+.2f} points.",
            "",
            f"JPEG changed person AP by {jpeg_changes[0]:+.2f}, {jpeg_changes[1]:+.2f}, "
            f"and {jpeg_changes[2]:+.2f} points for clean, two-rectangle, and four-rectangle inputs, respectively. "
            f"Clean-image AP was lowest for {lowest} people ({100 * clean[f'ap_{lowest}']:.2f}).",
            "",
        ])

    lines.extend([
        "## Interpretation", "",
        "The rectangles are generated independently of detector outputs and labels. "
        "These measurements describe ordinary image occlusion and JPEG re-encoding. "
        "The score differences apply to this sample, these detector weights, and JPEG quality 50. "
        "They do not estimate attack transfer or performance of a printed patch. "
        "An AP drop can reflect missed people, confidence changes, false positives, or poorer bounding-box alignment.",
        "",
        "See [the complete table](table.md) and [the condition plot](person_ap.png).",
    ])
    (root / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Verified 12 condition scores and wrote {root / 'analysis.md'}")


if __name__ == "__main__":
    main()
