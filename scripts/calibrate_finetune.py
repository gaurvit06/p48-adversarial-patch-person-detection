"""Choose confidence cutoffs on INRIA validation and check them on fresh official test scenes."""

import argparse
import os
from pathlib import Path, PurePosixPath

import torch
from PIL import Image
from ultralytics import YOLO

from p48_patch.benchmark import collect, digest, load_detector, score, write_json
from p48_patch.data.scenes import inria_scenes
from reproduce_inria import stage_sample
from verify_openimages import match_at_iou50, operating_point, read_json

CONDITIONS = ("clean", "occluded")
CUTOFFS = [0.02, *[step / 20 for step in range(1, 19)]]


def validation(source: list[dict], root: Path) -> dict:
    images, annotations = [], []
    for idx, record in enumerate(source, start=1):
        raw = PurePosixPath(record["source"])
        name = raw.parent.name + "_" + raw.name
        path = root / "images/val" / name
        if digest(path) != record["sha256"]:
            raise ValueError(f"Validation image differs from the training manifest: {name}")
        with Image.open(path) as image:
            width, height = image.size
        images.append({"id": idx, "file_name": name, "width": width, "height": height, "negative": not record["positive"]})
        text = (root / "labels/val" / f"{path.stem}.txt").read_text(encoding="ascii")
        for line in text.splitlines():
            cls, xc, yc, w, h = map(float, line.split())
            if cls != 0:
                raise ValueError("Expected a person-only validation label")
            bbox = [(xc-w/2)*width, (yc-h/2)*height, w*width, h*height]
            annotations.append({
                "id": len(annotations)+1, "image_id": idx, "category_id": 1,
                "area": bbox[2]*bbox[3], "bbox": bbox, "iscrowd": 0,
            })
    return {"info": {"description": "INRIA training-partition validation"}, "images": images,
            "annotations": annotations, "categories": [{"id": 1, "name": "person"}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--run", default=Path("runs/inria_finetune"), type=Path)
    args = parser.parse_args()
    output = args.run / "calibrated"
    output.mkdir(parents=True, exist_ok=True)
    fit = read_json(args.run / "run.json")
    split = read_json(args.run / "training_manifest.json")
    val_root = Path("data/inria_finetune")
    val = validation(split["val"], val_root)
    earlier = read_json(Path("runs/inria_local/ground_truth.json"))
    excluded = frozenset(row["file_name"] for row in earlier["images"])
    held_root = Path("data/inria_finetune_holdout")
    stage_sample(args.archive, held_root, seed=51, excluded=excluded)
    holdout, _ = inria_scenes(held_root)
    excluded_hashes = {row["sha256"] for population in split.values() for row in population}
    excluded_hashes |= {digest(Path("data/inria_test_sample")/name) for name in excluded}
    if any(digest(held_root/row["file_name"]) in excluded_hashes for row in holdout["images"]):
        raise ValueError("Fresh test sample overlaps an earlier train, validation or test image by exact hash.")
    write_json(output / "ground_truth.json", holdout)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    baseline, path = load_detector(True, device)
    trained = Path(fit["trained_checkpoint"])
    if digest(path) != fit["base_sha256"] or digest(trained) != fit["trained_sha256"]:
        raise ValueError("Checkpoint hash differs from the original comparison")
    models = {"Pretrained YOLOv8n": baseline, "Fine-tuned person head": YOLO(trained)}
    validation_negative = {row["id"] for row in val["images"] if row["negative"]}
    working_points = {}
    for name, model in models.items():
        print(f"Selecting {name} confidence on validation", flush=True)
        pred = collect(model, val, val_root / "images/val", device, 48, True, CONDITIONS)
        matched = [match_at_iou50(val, rows) for rows in pred.values()]
        def target(value):
            return sum(operating_point(rows, value, validation_negative)["f1"] for rows in matched)/len(CONDITIONS)
        cutoff = max(CUTOFFS, key=lambda value: (target(value), -abs(value-0.5)))
        working_points[name] = {"cutoff": cutoff, "validation_mean_f1": target(cutoff)}
    write_json(output / "locked_cutoffs.json", working_points)
    print(f"Locked cutoffs: {working_points}", flush=True)

    negative = {row["id"] for row in holdout["images"] if row["file_name"].startswith("Test/neg/")}
    rows = [
        "# Final INRIA calibration check", "",
        f"160 previously unused official test scenes, including 70 negatives and {len(holdout['annotations'])} person boxes.",
        "Cutoffs maximize mean clean and occluded F1 on 204 validation images. Test matching uses IoU 0.50.",
        "",
        "| Model | Condition | AP50-95 | Cutoff | F1 | TP | FP | FN | Negative alarm scenes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    outcomes = {}
    for index, (name, model) in enumerate(models.items()):
        print(f"Evaluating {name} on the fresh test sample", flush=True)
        predictions = collect(model, holdout, held_root, device, 48, True, CONDITIONS)
        write_json(output / ("pretrained.json" if index == 0 else "finetuned.json"), predictions)
        outcomes[name] = {}
        for condition, detections in predictions.items():
            ap = score(holdout, detections)
            matched = match_at_iou50(holdout, detections)
            result = {**ap, "fixed": operating_point(matched, 0.5, negative),
                      "calibrated": operating_point(matched, working_points[name]["cutoff"], negative)}
            point = result["calibrated"]
            if point["tp"] + point["fn"] != len(holdout["annotations"]):
                raise ValueError("The cutoff evaluation failed to cover the test labels")
            rows.append(
                f"| {name} | {condition} | {100*ap['person_ap']:.2f} | {point['threshold']:.2f} | {point['f1']:.1%} | "
                f"{point['tp']} | {point['fp']} | {point['fn']} | {point['false_alarm_images']}/70 |"
            )
            outcomes[name][condition] = result
    write_json(output / "metrics.json", outcomes)
    (output / "table.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print((output / "table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
