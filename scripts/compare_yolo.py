"""Evaluate the YOLOv8s upgrade on the same COCO and Open Images samples."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import torch
from ultralytics import YOLO

from p48_patch.benchmark import collect, digest, score, write_json
from verify_openimages import compact_manifest, match_at_iou50, operating_point, read_json

WEIGHT_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt"
SHA256 = "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a"


def cutoff_on_coco(ground: dict, predictions: list[dict]) -> float:
    matched = match_at_iou50(ground, predictions)
    grid = [operating_point(matched, step / 20, set()) for step in range(1, 20)]
    return max(grid, key=lambda row: (row["f1"], -abs(row["threshold"] - 0.5)))["threshold"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/yolov8s"))
    args = parser.parse_args()
    coco = Path("runs/coco")
    oi = Path("runs/openimages")
    base = read_json(coco / "ground_truth.json")
    external = read_json(oi / "ground_truth.json")
    compact, ids = compact_manifest(external)
    negatives = {image["id"] for image in compact["images"] if image["verified_negative"]}
    if len(negatives) != 70 or len(external["images"]) != 160:
        raise ValueError("External dataset differs from the primary cross-dataset run")

    weight = Path("weights/yolov8s.pt")
    weight.parent.mkdir(exist_ok=True)
    if not weight.exists():
        torch.hub.download_url_to_file(WEIGHT_URL, weight, hash_prefix=SHA256)
    if digest(weight) != SHA256:
        raise ValueError("YOLOv8s weights differ from the pinned release")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = YOLO(weight)
    print(f"YOLOv8s COCO calibration on {device}", flush=True)
    start = perf_counter()
    calibration = collect(model, base, Path("data/coco/val2017"), device, 48, True, ("clean",))
    cutoff = cutoff_on_coco(base, calibration["clean"])
    print(f"YOLOv8s Open Images evaluation with COCO cutoff {cutoff:.2f}", flush=True)
    external_new = collect(
        model, external, Path("data/openimages/validation"), device, 48, True, ("clean", "occluded"),
    )
    elapsed = perf_counter() - start
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "coco_predictions.json", calibration)
    write_json(args.out / "openimages_predictions.json", external_new)
    baseline_coco = read_json(coco / "yolo.json")["clean"]
    variants = (
        ("YOLOv8n", baseline_coco, read_json(oi / "yolo.json"), cutoff_on_coco(base, baseline_coco)),
        ("YOLOv8s", calibration["clean"], external_new, cutoff),
    )
    summary = {}
    lines = [
        "# YOLO checkpoint comparison", "",
        "| Detector | Dataset | Condition | AP50–95 | AP50 | F1 at 0.50 | COCO cutoff | Precision at cutoff | Recall at cutoff | F1 at cutoff | FP | FN | Negative scenes with alarms |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, coco_predictions, oi_predictions, conf in variants:
        outcomes = {"COCO": {}, "Open Images": {}}
        datasets = (
            ("COCO", base, {"clean": coco_predictions}, set()),
            ("Open Images", compact, {
                condition: [dict(row, image_id=ids[row["image_id"]]) for row in oi_predictions[condition]]
                for condition in ("clean", "occluded")
            }, negatives),
        )
        for dataset, ground, conditions, negative in datasets:
            for condition, records in conditions.items():
                metrics = score(ground, records)
                matches = match_at_iou50(ground, records)
                fixed = operating_point(matches, 0.50, negative)
                selected = operating_point(matches, conf, negative)
                if selected["tp"] + selected["fn"] != sum(not row["iscrowd"] for row in ground["annotations"]):
                    raise ValueError(f"Evaluation dropped person boxes for {name} on {dataset}")
                outcomes[dataset][condition] = {"ap": metrics, "fixed": fixed, "selected": selected}
                alarms = f"{selected['false_alarm_images']}/{len(negative)}" if negative else "—"
                lines.append(
                    f"| {name} | {dataset} | {condition} | {100*metrics['person_ap']:.2f} | {100*metrics['ap50']:.2f} | "
                    f"{fixed['f1']:.1%} | {conf:.2f} | {selected['precision']:.1%} | {selected['recall']:.1%} | "
                    f"{selected['f1']:.1%} | {selected['fp']} | {selected['fn']} | {alarms} |"
                )
        summary[name] = outcomes
    lines.extend([
        "", "This is an exploratory comparison of a larger checkpoint after inspecting the baseline.",
        "Both YOLO variants use 640-pixel inputs. Confidence cutoffs were selected using only the COCO sample.",
        "COCO cutoff scores are calibration results. The Open Images scores evaluate the frozen cutoff.",
    ])
    write_json(args.out / "metrics.json", summary)
    write_json(args.out / "run.json", {
        "weight_sha256": SHA256, "weight_url": WEIGHT_URL,
        "coco_ground_truth_sha256": digest(coco / "ground_truth.json"),
        "openimages_ground_truth_sha256": digest(oi / "ground_truth.json"),
        "device": device, "elapsed_seconds": elapsed,
    })
    (args.out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((args.out / "table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
