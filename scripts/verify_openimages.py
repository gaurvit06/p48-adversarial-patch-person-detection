"""Verify the COCO detector results on a separate Open Images MIAP sample."""

import argparse
import contextlib
import io
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from p48_patch.benchmark import collect, digest, load_detector, score, write_json
from p48_patch.data.openimages import prepare

CONDITIONS = ("clean", "jpeg", "occluded", "occluded_jpeg")
DETECTORS = {"YOLOv8n": "yolo.json", "Faster R-CNN R50-FPN": "faster_rcnn.json"}
BASELINE_THRESHOLD = 0.50
SEED = 48


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def compact_manifest(ground_truth: dict) -> tuple[dict, dict[int, int]]:
    # Open Images uses 64-bit hexadecimal identifiers. Keep exact source IDs in
    # the saved files, and use small integers inside COCOeval's NumPy operations.
    ids = {row["id"]: index for index, row in enumerate(ground_truth["images"], 1)}
    compact = {
        **ground_truth,
        "images": [dict(row, id=ids[row["id"]]) for row in ground_truth["images"]],
        "annotations": [dict(row, image_id=ids[row["image_id"]]) for row in ground_truth["annotations"]],
    }
    return compact, ids


def match_at_iou50(ground_truth: dict, predictions: list[dict]):
    ground = COCO()
    ground.dataset = ground_truth
    with contextlib.redirect_stdout(io.StringIO()):
        ground.createIndex()
        if predictions:
            detected = ground.loadRes([dict(row) for row in predictions])
        else:
            detected = COCO()
            detected.dataset = dict(ground_truth, annotations=[])
            detected.createIndex()
        evaluator = COCOeval(ground, detected, "bbox")
        evaluator.params.iouThrs = np.array([0.50])
        evaluator.params.areaRng = [[0, 1e10]]
        evaluator.params.areaRngLbl = ["all"]
        evaluator.params.maxDets = [100]
        evaluator.evaluate()
    return [row for row in evaluator.evalImgs if row is not None]


def wilson_interval(successes: int, n: int) -> list[float]:
    p = successes / n
    z = 1.95996398454
    scale = 1 + z * z / n
    center = (p + z * z / (2 * n)) / scale
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return [max(0.0, center - radius), min(1.0, center + radius)]


def operating_point(matched: list[dict], threshold: float, negative_ids: set[int]) -> dict:
    tp = fp = n = 0
    false_alarm_images = set()
    for row in matched:
        n += int(np.count_nonzero(~row["gtIgnore"].astype(bool)))
        included = (np.asarray(row["dtScores"]) >= threshold) & ~row["dtIgnore"][0]
        is_match = row["dtMatches"][0] > 0
        tp += int(np.count_nonzero(included & is_match))
        image_fp = int(np.count_nonzero(included & ~is_match))
        fp += image_fp
        if image_fp and row["image_id"] in negative_ids:
            false_alarm_images.add(row["image_id"])
    fn = n - tp
    return {
        "threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / n if n else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "negative_images": len(negative_ids), "false_alarm_images": len(false_alarm_images),
        "false_alarm_interval_95_wilson": (
            wilson_interval(len(false_alarm_images), len(negative_ids)) if negative_ids else None
        ),
    }


def report(path: Path, results: dict) -> None:
    lines = [
        "# Cross-dataset check", "",
        "160 Open Images validation scenes, including 90 with individually boxed people and 70 verified negatives.",
        "Boxes match one to one at IoU 0.50. Person AP averages over IoU 0.50–0.95.", "",
        "| Detector | Condition | Person AP | AP50 | TP | FP | FN | Precision | Recall | FP scenes of 70 negatives |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for detector, data in results.items():
        for condition, metrics in data["conditions"].items():
            op = metrics["fixed"]
            lines.append(
                f"| {detector} | {condition} | {100*metrics['person_ap']:.2f} | {100*metrics['ap50']:.2f} | "
                f"{op['tp']} | {op['fp']} | {op['fn']} | {op['precision']:.1%} | {op['recall']:.1%} | "
                f"{op['false_alarm_images']}/{op['negative_images']} |"
            )
    lines.extend([
        "", "Detection counts above use a confidence cutoff of 0.50 for both models.",
        "All scores are specific to this deliberately sampled mix of positive and negative images.", "",
        "| Detector | Condition | COCO-selected cutoff | Fixed F1 | With COCO cutoff F1 | TP | FP | FN |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for detector, data in results.items():
        for condition, metrics in data["conditions"].items():
            fixed, tuned = metrics["fixed"], metrics["coco_cutoff"]
            lines.append(
                f"| {detector} | {condition} | {data['cutoff']:.2f} | {fixed['f1']:.1%} | {tuned['f1']:.1%} | "
                f"{tuned['tp']} | {tuned['fp']} | {tuned['fn']} |"
            )
    lines.extend([
        "", "The cutoff was selected on clean COCO predictions by maximizing detection F1 over 0.05 to 0.95 in steps of 0.05.",
        "The Open Images labels did not select the cutoff. A cutoff changes false alarms and misses at that operating point.",
        "The reported AP uses the whole saved score range.", "",
        "The comparison measures ordinary occlusion and JPEG re-encoding. The same weights and inference settings "
        "were used on both datasets. Known image matches against the 300-image COCO benchmark were screened out. "
        "Near duplicates and overlap with the models' full pretraining data were not checked. "
        "Group and depiction boxes are excluded from the positive sample.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/openimages"))
    parser.add_argument("--coco", type=Path, default=Path("runs/coco"))
    parser.add_argument("--out", type=Path, default=Path("runs/openimages"))
    parser.add_argument("--rescore", action="store_true", help="Verify scores using saved detector predictions")
    args = parser.parse_args()
    original_path = args.coco / "ground_truth.json"
    original = read_json(original_path)
    original_run = read_json(args.coco / "run.json")
    if original_run["ground_truth_sha256"] != digest(original_path):
        raise ValueError("The COCO ground truth does not match the original run")
    prepared = args.data / "evaluation.json"
    if args.rescore:
        external = read_json(args.out / "ground_truth.json")
    elif prepared.is_file():
        external = read_json(prepared)
        images = args.data / "validation"
    else:
        external, images = prepare(args.data, original_path, Path("data/coco/val2017"), seed=SEED)
        write_json(prepared, external)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.rescore:
        write_json(args.out / "ground_truth.json", external)
    evaluation, id_map = compact_manifest(external)
    negative_ids = {row["id"] for row in evaluation["images"] if row["verified_negative"]}
    if len(negative_ids) != 70 or len(external["images"]) != 160:
        raise ValueError("Open Images sample differs from the declared 90/70 split")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    results = {}
    metadata = {
        "external_ground_truth_sha256": digest(args.out / "ground_truth.json"),
        "coco_ground_truth_sha256": digest(original_path), "seed": SEED, "device": device,
        "person_count": len(external["annotations"]), "negative_images": len(negative_ids),
        "confidence": BASELINE_THRESHOLD, "jpeg_quality": 50, "weights": {},
    }
    if args.rescore:
        metadata = read_json(args.out / "run.json")
        if metadata["external_ground_truth_sha256"] != digest(args.out / "ground_truth.json"):
            raise ValueError("Open Images ground truth differs from the saved run")
    for index, (name, filename) in enumerate(DETECTORS.items()):
        coco_path = args.coco / filename
        coco_clean = read_json(coco_path)["clean"]
        calibration = match_at_iou50(original, coco_clean)
        grid = [operating_point(calibration, step / 20, set()) for step in range(1, 20)]
        cutoff = max(grid, key=lambda point: (point["f1"], -abs(point["threshold"] - BASELINE_THRESHOLD)))["threshold"]
        if args.rescore:
            predictions = read_json(args.out / filename)
            weight_hash = metadata["weights"][name]["sha256"]
        else:
            print(f"{name}: selected confidence {cutoff:.2f} on COCO. Evaluating Open Images on {device}.", flush=True)
            model, weights = load_detector(index == 0, device)
            weight_hash = digest(weights)
            predictions = collect(model, external, images, device, SEED, index == 0, CONDITIONS)
            del model
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            write_json(args.out / filename, predictions)
        if weight_hash != original_run[name]["sha256"]:
            raise ValueError(f"{name} weights differ from the COCO run")
        metadata["weights"][name] = {"sha256": weight_hash, "coco_predictions_sha256": digest(coco_path)}
        if set(predictions) != set(CONDITIONS):
            raise ValueError(f"{name} predictions have missing or unexpected conditions")
        conditions = {}
        for condition, records in predictions.items():
            mapped = [dict(row, image_id=id_map[row["image_id"]]) for row in records]
            matched = match_at_iou50(evaluation, mapped)
            fixed = operating_point(matched, BASELINE_THRESHOLD, negative_ids)
            if fixed["tp"] + fixed["fn"] != len(evaluation["annotations"]):
                raise ValueError(f"Evaluation skipped ground-truth boxes for {name}, {condition}")
            conditions[condition] = {
                **score(evaluation, mapped),
                "fixed": fixed,
                "coco_cutoff": operating_point(matched, cutoff, negative_ids),
            }
        results[name] = {"cutoff": cutoff, "conditions": conditions, "coco_calibration": grid}
        write_json(args.out / "metrics.json", results)
    write_json(args.out / "run.json", metadata)
    report(args.out / "table.md", results)
    print((args.out / "table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
