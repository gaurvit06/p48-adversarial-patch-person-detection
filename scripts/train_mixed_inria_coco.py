"""Train the mixed-data model on CUDA and compare it with both earlier checkpoints."""

import argparse
import gc
from pathlib import Path

import torch
from ultralytics import YOLO

from finetune_inria import PersonHeadTrainer
from p48_patch.benchmark import YOLO_WEIGHTS_SHA256, collect, digest, score, write_json
from prepare_mixed_inria_coco import ROOT
from verify_openimages import compact_manifest, match_at_iou50, operating_point, read_json

SEED = 48
CONDITIONS = ("clean", "occluded")


def check_dataset(root: Path):
    manifest = read_json(root / "manifest.json")
    splits = manifest["splits"]
    if [len(splits[role]) for role in ("train", "val")] != [810, 204]:
        raise ValueError("Expected the same training and validation counts as the INRIA-only run")
    image_hashes = set()
    for role, records in splits.items():
        if {row["domain"] for row in records} != {"COCO", "INRIA"}:
            raise ValueError("Each split must include COCO and INRIA.")
        for row in records:
            source = root / "images" / role / row["name"]
            label = root / "labels" / role / (Path(row["name"]).stem + ".txt")
            if row["sha256"] in image_hashes or digest(source) != row["sha256"] or not label.is_file():
                raise ValueError(f"Duplicate image or inconsistent staged sample: {source}")
            image_hashes.add(row["sha256"])
    return image_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=Path("runs/inria_coco_mixed"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Run this script with the CUDA Python environment.")
    if not (args.data / "manifest.json").is_file():
        parser.error("Run scripts/prepare_mixed_inria_coco.py first.")
    if (args.out / "table.md").is_file():
        parser.error("This run already has results. Supply a fresh --out folder for a new run.")
    hashes = check_dataset(args.data)
    original = Path("weights/yolov8n.pt")
    if digest(original) != YOLO_WEIGHTS_SHA256:
        raise ValueError("Expected the original pinned YOLOv8n checkpoint.")
    previous = read_json(Path("runs/inria_finetune/run.json"))
    specialist = Path(previous["trained_checkpoint"])
    if digest(specialist) != previous["trained_sha256"]:
        raise ValueError("The INRIA-only checkpoint differs from its recorded hash.")
    evaluation_set = (
        ("INRIA", Path("runs/inria_finetune/calibrated/ground_truth.json"), Path("data/inria_finetune_holdout")),
        ("Open Images", Path("runs/openimages/ground_truth.json"), Path("data/openimages/validation")),
    )
    for dataset, labels, image_root in evaluation_set:
        fitted = read_json(labels)
        if hashes & {digest(image_root / row["file_name"]) for row in fitted["images"]}:
            raise ValueError(f"Exact duplicate detected between the mixed data and {dataset} evaluation.")
    device = "cuda:0"
    print(f"Training on {torch.cuda.get_device_name(0)} with 810 train and 204 validation scenes.", flush=True)
    network = YOLO(original)
    network.train(
        trainer=PersonHeadTrainer, data=str((args.data/"dataset.yaml").resolve()),
        epochs=6, imgsz=512, batch=4, device=0, freeze=22, workers=0,
        seed=SEED, deterministic=True, optimizer="AdamW", lr0=0.0008, lrf=0.15,
        warmup_epochs=0.4, patience=0, mosaic=0.0, scale=0.25, mixup=0.0,
        plots=False, amp=False, cache=False, project=str(args.out.resolve()), name="head", verbose=False,
    )
    best = Path(network.trainer.best)
    if not best.is_file():
        raise FileNotFoundError("The validation-selected checkpoint was not written")
    del network
    gc.collect()
    torch.cuda.empty_cache()
    checkpoints = (
        ("Pretrained YOLOv8n", "pretrained", original),
        ("INRIA-only head", "inria-only", specialist),
        ("Mixed INRIA + COCO head", "mixed", best),
    )
    metrics = {}
    lines = [
        "# Mixed training benchmark", "",
        "The mixed and INRIA-only recipes use the same model, scene count, number of epochs, optimizer, and frozen layers.",
        "The INRIA-only run used CPU, while the mixed run uses CUDA. All comparisons below use CUDA inference.",
        "The mixed checkpoint was selected on the combined validation split before checking the two evaluation datasets.",
        "F1 and error counts use confidence 0.50 and IoU 0.50. AP50-95 uses the full score range.", "",
        "| Dataset | Model | Condition | AP50-95 | Small-person AP | F1 | False detections | Misses | Negative scenes with alarms |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, labels, image_root in evaluation_set:
        truth = read_json(labels)
        compact, ids = compact_manifest(truth)
        negatives = {row["id"] for row in compact["images"]
                     if row.get("verified_negative") or row["file_name"].startswith("Test/neg/")}
        metrics[dataset] = {}
        dataset_slug = "inria" if dataset == "INRIA" else "openimages"
        for title, name, path in checkpoints:
            print(f"Evaluating {title} on {dataset}", flush=True)
            detector = YOLO(path)
            predictions = collect(detector, truth, image_root, device, SEED, True, CONDITIONS)
            del detector
            torch.cuda.empty_cache()
            write_json(args.out / f"{dataset_slug}_{name}.json", predictions)
            conditions = {}
            for condition, records in predictions.items():
                mapped = [dict(row, image_id=ids[row["image_id"]]) for row in records]
                matched = operating_point(match_at_iou50(compact, mapped), 0.50, negatives)
                if matched["tp"] + matched["fn"] != len(compact["annotations"]):
                    raise ValueError("Evaluation did not score every annotated person")
                ap = score(compact, mapped)
                conditions[condition] = {**ap, "fixed": matched}
                small = "—" if ap["ap_small"] is None else f"{100 * ap['ap_small']:.2f}"
                lines.append(
                    f"| {dataset} | {title} | {condition} | {100*ap['person_ap']:.2f} | {small} | "
                    f"{matched['f1']:.1%} | {matched['fp']} | {matched['fn']} | "
                    f"{matched['false_alarm_images']}/{len(negatives)} |"
                )
            metrics[dataset][title] = conditions
    write_json(args.out / "metrics.json", metrics)
    write_json(args.out / "run.json", {
        "mixed_manifest_sha256": digest(args.data / "manifest.json"), "device": device,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "epochs": 6, "seed": SEED,
        "models": {title: {"checkpoint": str(path), "sha256": digest(path)} for title, _, path in checkpoints},
        "evaluation": {name: digest(labels) for name, labels, _ in evaluation_set},
    })
    (args.out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((args.out / "table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
