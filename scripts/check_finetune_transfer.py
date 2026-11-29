"""Check whether INRIA fine-tuning carries to the existing Open Images sample."""

import argparse
import os
from pathlib import Path

import torch
from ultralytics import YOLO

from p48_patch.benchmark import collect, digest, score, write_json
from verify_openimages import compact_manifest, match_at_iou50, operating_point, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/inria_finetune"))
    args = parser.parse_args()
    original = Path("runs/openimages")
    image_root = Path("data/openimages/validation")
    baseline_manifest = original / "ground_truth.json"
    truth = read_json(baseline_manifest)
    baseline_run = read_json(original / "run.json")
    if digest(baseline_manifest) != baseline_run["external_ground_truth_sha256"]:
        raise ValueError("Open Images baseline manifest differs from the recorded run")
    fitted = read_json(args.run / "run.json")
    if fitted["base_sha256"] != baseline_run["weights"]["YOLOv8n"]["sha256"]:
        raise ValueError("Expected the Open Images baseline to use the same pretrained checkpoint")
    source = read_json(args.run / "training_manifest.json")
    training_hashes = {row["sha256"] for split in source.values() for row in split}
    if training_hashes & {digest(image_root/row["file_name"]) for row in truth["images"]}:
        raise ValueError("The evaluation sample overlaps the INRIA training/validation files by exact hash.")
    model_path = Path(fitted["trained_checkpoint"])
    if digest(model_path) != fitted["trained_sha256"]:
        raise ValueError("Trained checkpoint differs from the INRIA run")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    conditions = ("clean", "occluded")
    model = YOLO(model_path)
    predictions = collect(model, truth, image_root, device, 48, True, conditions)
    write_json(args.run / "external_predictions.json", predictions)
    ground, ids = compact_manifest(truth)
    negatives = {row["id"] for row in ground["images"] if row["verified_negative"]}
    original_preds = read_json(original / "yolo.json")
    output = {}
    lines = [
        "# Open Images generalization check", "",
        "Confusion counts use confidence 0.50 and IoU 0.50. The fine-tuned model never selected weights using Open Images.", "",
        "| Model | Condition | AP50-95 | F1 | False detections | Misses | Negative scenes with alarms |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, results in (("Pretrained YOLOv8n", original_preds), ("Fine-tuned person head", predictions)):
        output[name] = {}
        for condition in conditions:
            rows = [dict(row, image_id=ids[row["image_id"]]) for row in results[condition]]
            conf = operating_point(match_at_iou50(ground, rows), 0.5, negatives)
            if conf["tp"] + conf["fn"] != len(ground["annotations"]):
                raise ValueError("The prediction and annotation counts disagree.")
            metrics = score(ground, rows)
            output[name][condition] = {**metrics, "fixed": conf}
            lines.append(
                f"| {name} | {condition} | {100*metrics['person_ap']:.2f} | {conf['f1']:.1%} | "
                f"{conf['fp']} | {conf['fn']} | {conf['false_alarm_images']}/{len(negatives)} |"
            )
    write_json(args.run / "external_metrics.json", output)
    (args.run / "external_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((args.run / "external_table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
