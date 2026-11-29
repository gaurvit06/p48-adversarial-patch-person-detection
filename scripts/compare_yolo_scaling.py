"""Run the YOLO input-size comparison first, then the model-size comparison."""

import argparse
import gc
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from p48_patch.benchmark import collect, digest, person_predictions, score, write_json
from p48_patch.data.openimages import prepare
from bootstrap_yolo import f1, per_image_counts
from verify_openimages import compact_manifest, match_at_iou50, operating_point, read_json

CONDITIONS = ("clean", "occluded")
CONFIGURATIONS = (
    ("YOLOv8s at 640", "yolov8s", 640),
    ("YOLOv8s at 960", "yolov8s", 960),
    ("YOLOv8m at 640", "yolov8m", 640),
)
SHA256 = {
    "yolov8s": "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a",
    "yolov8m": "5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5",
}
RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0"
SEED = 49
CUTOFF = 0.50


def weights(name: str) -> Path:
    path = Path("weights") / f"{name}.pt"
    path.parent.mkdir(exist_ok=True)
    if not path.is_file():
        torch.hub.download_url_to_file(f"{RELEASE}/{path.name}", path, hash_prefix=SHA256[name])
    if digest(path) != SHA256[name]:
        raise ValueError(f"Weights do not match the pinned release: {path}")
    return path


def report(path: Path, metrics: dict, record: dict) -> None:
    lines = [
        "# YOLO resolution and model-size ablation", "",
        f"New Open Images holdout of {record['image_count']} images and {record['person_count']} labelled people.",
        f"Inference used {record['device']} with batch size 1. Error counts use confidence 0.50 and box IoU 0.50.",
        "Latency includes preprocessing, forward inference, and postprocessing after warmup. It excludes file decoding.", "",
        "| Configuration | Condition | AP50–95 | Small-person AP | F1 | Precision | Recall | FP | FN | Negative scenes with alarms | Median ms | P95 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, conditions in metrics.items():
        for condition, row in conditions.items():
            result = row["fixed"]
            counts = f"{result['false_alarm_images']}/{result['negative_images']}"
            lines.append(
                f"| {name} | {condition} | {100*row['person_ap']:.2f} | {100*row['ap_small']:.2f} | "
                f"{result['f1']:.1%} | {result['precision']:.1%} | {result['recall']:.1%} | {result['fp']} | "
                f"{result['fn']} | {counts} | {row['median_ms']:.1f} | {row['p95_ms']:.1f} |"
            )
    lines.extend([
        "", "| Compared with YOLOv8s at 640 | Condition | AP gain | F1 gain | 95% paired F1 interval |",
        "|---|---|---:|---:|---:|",
    ])
    baseline = metrics[CONFIGURATIONS[0][0]]
    for name, _, _ in CONFIGURATIONS[1:]:
        for condition in CONDITIONS:
            row = metrics[name][condition]
            low, high = row["f1_gain_bootstrap_95"]
            lines.append(
                f"| {name} | {condition} | {100*(row['person_ap']-baseline[condition]['person_ap']):+.2f} | "
                f"{100*(row['fixed']['f1']-baseline[condition]['fixed']['f1']):+.1f} | "
                f"{100*low:+.1f} to {100*high:+.1f} points |"
            )
    lines.extend([
        "", "F1 intervals use 5,000 paired image resamples, preserving the positive and negative sample sizes.",
        "The holdout is disjoint from the earlier Open Images evaluation and screened for exact file and Flickr matches "
        "against both previous benchmark samples. Training-data overlap and near duplicates were not checked.",
    ])
    if record["device"] == "cpu":
        lines.append("No CUDA inference was run, so the measured timings do not establish GPU latency or VRAM use.")
    else:
        lines.extend(["", "Peak PyTorch CUDA allocations are recorded per configuration in run.json."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/yolo_scaling"))
    args = parser.parse_args()
    root = Path("data/openimages")
    images = root / "validation"
    cached = root / "scaling_evaluation.json"
    prior_path = Path("runs/openimages/ground_truth.json")
    if cached.is_file():
        truth = read_json(cached)
    else:
        truth, images = prepare(
            root, Path("runs/coco/ground_truth.json"), Path("data/coco/val2017"),
            seed=SEED, previous_openimages=prior_path,
        )
        write_json(cached, truth)
    prior = {item["openimages_id"] for item in read_json(prior_path)["images"]}
    current = {item["openimages_id"] for item in truth["images"]}
    if prior & current or len(current) != 160 or truth["info"]["seed"] != SEED:
        raise ValueError("Expected the new, disjoint 160-image sample with seed 49")
    evaluation, ids = compact_manifest(truth)
    negatives = {row["id"] for row in evaluation["images"] if row["verified_negative"]}
    if len(negatives) != 70:
        raise ValueError("Expected 70 verified negative scenes")
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "ground_truth.json", truth)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    record = {
        "seed": SEED, "device": device, "torch": torch.__version__, "threads": torch.get_num_threads(),
        "image_count": len(current), "person_count": len(truth["annotations"]),
        "ground_truth_sha256": digest(args.out / "ground_truth.json"), "configurations": {},
    }
    metrics, baseline_counts = {}, {}
    rng = np.random.default_rng(SEED)
    indicator = np.asarray([row["id"] in negatives for row in evaluation["images"]])
    groups = [np.flatnonzero(mask) for mask in (indicator, ~indicator)]
    draws = np.concatenate([rng.choice(group, size=(5000, len(group)), replace=True) for group in groups], axis=1)
    with Image.open(images / truth["images"][0]["file_name"]) as source:
        warmup = source.convert("RGB")
    for index, (label, name, size) in enumerate(CONFIGURATIONS):
        if index == 2:
            print("Option 1 complete. Starting option 2.", flush=True)
        print(f"Evaluating {label} on {device}", flush=True)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        model = YOLO(weights(name))
        with torch.inference_mode():
            person_predictions(model, warmup, device, True, size)
            person_predictions(model, warmup, device, True, size)
        timings = {condition: [] for condition in CONDITIONS}
        predictions = collect(model, truth, images, device, SEED, True, CONDITIONS, size, timings)
        memory = torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else None
        del model
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        record["configurations"][label] = {
            "checkpoint": f"{name}.pt", "sha256": SHA256[name], "image_size": size,
            "peak_cuda_allocated_mib": memory,
        }
        write_json(args.out / f"{name}_{size}.json", predictions)
        metrics[label] = {}
        for condition, rows in predictions.items():
            mapped = [dict(row, image_id=ids[row["image_id"]]) for row in rows]
            operating = operating_point(match_at_iou50(evaluation, mapped), CUTOFF, negatives)
            if operating["tp"] + operating["fn"] != record["person_count"]:
                raise ValueError(f"Unscored annotations for {label}, {condition}")
            counts = per_image_counts(evaluation, rows, ids)
            if index == 0:
                baseline_counts[condition] = counts
            gain = f1(counts[draws].sum(axis=1)) - f1(baseline_counts[condition][draws].sum(axis=1))
            low, high = np.quantile(gain, [0.025, 0.975])
            metrics[label][condition] = {
                **score(evaluation, mapped), "fixed": operating,
                "median_ms": float(1000 * np.median(timings[condition])),
                "p95_ms": float(1000 * np.quantile(timings[condition], 0.95)),
                "f1_gain_bootstrap_95": [float(low), float(high)],
            }
            row = metrics[label][condition]
            print(f"  {condition}: AP {100*row['person_ap']:.2f}, F1 {operating['f1']:.1%}", flush=True)
        write_json(args.out / "metrics.json", metrics)
        write_json(args.out / "run.json", record)

    report(args.out / "table.md", metrics, record)
    print((args.out / "table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
