"""Train the YOLOv8n person head on the INRIA training split and compare on the existing test sample."""

import argparse
import copy
import hashlib
import io
import os
import random
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import torch
import yaml
from PIL import Image
from torch import nn
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer

from p48_patch.benchmark import YOLO_WEIGHTS_SHA256, collect, digest, load_detector, person_predictions, score, write_json
from p48_patch.data.audit import BOX_RE, IMAGE_SUFFIXES
from reproduce_inria import ARCHIVE_HASH
from verify_openimages import match_at_iou50, operating_point, read_json

SEED = 48
CONDITIONS = ("clean", "jpeg", "occluded", "occluded_jpeg")


def build_training_set(archive: Path, root: Path, heldout_files: set[str]) -> dict:
    if digest(archive) != ARCHIVE_HASH:
        raise ValueError("Use the recorded INRIA Person ZIP.")
    rng = random.Random(SEED)
    hashes = set(heldout_files)
    summary = {}
    with ZipFile(archive) as zip_file:
        paths = [PurePosixPath(item) for item in zip_file.namelist() if not item.endswith("/")]
        pools = {
            section: sorted(path for path in paths
                            if len(path.parts) == 4 and path.parts[:3] == ("INRIAPerson", "Train", section)
                            and path.suffix.lower() in IMAGE_SUFFIXES)
            for section in ("pos", "neg")
        }
        if tuple(map(len, pools.values())) != (614, 1218):
            raise ValueError("Official training files do not match the audited archive.")
        for pool in pools.values():
            rng.shuffle(pool)
        split = {
            "train": pools["pos"][:510] + pools["neg"][:300],
            "val": pools["pos"][510:] + pools["neg"][300:400],
        }
        for role, paths in split.items():
            output = root / "images" / role
            labels = root / "labels" / role
            output.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            records = []
            role_names = set()
            for path in paths:
                payload = zip_file.read(path.as_posix())
                sha = hashlib.sha256(payload).hexdigest()
                if sha in hashes:
                    continue
                hashes.add(sha)
                with Image.open(io.BytesIO(payload)) as photo:
                    w, h = photo.size
                positive = path.parts[2] == "pos"
                boxes = []
                if positive:
                    annotation = zip_file.read(f"INRIAPerson/Train/annotations/{path.stem}.txt").decode("latin1")
                    for line in annotation.splitlines():
                        if match := BOX_RE.search(line):
                            x1, y1, x2, y2 = map(int, match.groups())
                            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                                raise ValueError(f"Invalid box in {path}")
                            boxes.append(((x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h))
                    if not boxes:
                        raise ValueError(f"No train labels for {path}")
                name = f"{path.parts[2]}_{path.name}"
                role_names.add(name)
                (output / name).write_bytes(payload)
                (labels / f"{Path(name).stem}.txt").write_text(
                    "".join("0 " + " ".join(f"{value:.9f}" for value in box) + "\n" for box in boxes),
                    encoding="ascii",
                )
                records.append({"source": path.as_posix(), "sha256": sha, "boxes": len(boxes), "positive": positive})
            if {item.name for item in output.iterdir() if item.suffix.lower() in IMAGE_SUFFIXES} != role_names:
                raise ValueError(f"Unexpected images in existing {role} directory. Use a fresh output path.")
            summary[role] = records
    (root / "dataset.yaml").write_text(yaml.safe_dump({
        "path": root.resolve().as_posix(), "train": "images/train", "val": "images/val", "names": {0: "person"},
    }), encoding="utf-8")
    return summary


def person_only(original):
    """Retain all original regressors and copy the pretrained person filter at each scale."""
    model = copy.deepcopy(original).float()
    if model.names[0] != "person":
        raise ValueError("Expected the pretrained COCO person class at index zero.")
    head = model.model[-1]
    if head.nc != 80 or head.end2end:
        raise ValueError("Expected the pretrained YOLOv8 COCO head.")
    for branch in head.cv3:
        old = branch[-1]
        single = nn.Conv2d(old.in_channels, 1, old.kernel_size, stride=old.stride, padding=old.padding)
        with torch.no_grad():
            single.weight.copy_(old.weight[:1])
            single.bias.copy_(old.bias[:1])
        branch[-1] = single
    head.nc = 1
    head.no = 1 + 4 * head.reg_max
    model.yaml["nc"] = model.nc = 1
    model.names = {0: "person"}
    return model


class PersonHeadTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is None:
            raise ValueError("Fine-tuning requires the original pretrained model.")
        return person_only(weights)


def report(folder: Path, metrics: dict, run: dict) -> None:
    lines = [
        "# INRIA person detector fine-tuning comparison", "",
        f"Weights were selected on a validation split of official training scenes. "
        f"The fixed evaluation sample has {run['people']} labelled people and {run['negatives']} negative scenes.",
        "F1 and counts use confidence 0.50 and IoU 0.50. AP50-95 uses the full score range.", "",
        "| Model | Condition | AP50-95 | AP50 | F1 | False detections | Misses | Negative scenes with an alarm |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, conditions in metrics.items():
        for condition, row in conditions.items():
            fixed = row["fixed"]
            lines.append(
                f"| {model} | {condition} | {100*row['person_ap']:.2f} | {100*row['ap50']:.2f} | "
                f"{fixed['f1']:.1%} | {fixed['fp']} | {fixed['fn']} | "
                f"{fixed['false_alarm_images']}/{run['negatives']} |"
            )
    lines.extend([
        "", "The person-only control copies the pretrained person logits and regressors before optimization.",
        "Its predictions can differ from the standard COCO model because it no longer competes with the other classes during postprocessing.",
        "Training updates the detection head and freezes the backbone and neck. This is an INRIA domain adaptation experiment.",
    ])
    (folder / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("runs/inria_finetune"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    previous = Path("runs/inria_local")
    ground_path = previous / "ground_truth.json"
    truth = read_json(ground_path)
    previous_run = read_json(previous / "run.json")
    if digest(ground_path) != previous_run["manifest_sha256"]:
        raise ValueError("Original INRIA evaluation manifest differs from its recorded hash.")
    images = Path("data/inria_test_sample")
    negatives = {row["id"] for row in truth["images"] if row["file_name"].startswith("Test/neg/")}
    data = Path("data/inria_finetune")
    sample = build_training_set(args.archive, data, {digest(images/row["file_name"]) for row in truth["images"]})
    write_json(args.out / "training_manifest.json", sample)
    print(f"Prepared {len(sample['train'])} training scenes and {len(sample['val'])} validation scenes.", flush=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    torch.manual_seed(SEED)
    original, original_weights = load_detector(True, device)
    if digest(original_weights) != YOLO_WEIGHTS_SHA256 or digest(original_weights) != previous_run["weights"]["YOLOv8n"]["sha256"]:
        raise ValueError("Fine-tuning base must match the original benchmark checkpoint.")

    initial = YOLO(original_weights)
    initial.model = person_only(initial.model)
    initial_path = args.out / "person_head_before.pt"
    initial.save(initial_path)
    del initial, original
    network = YOLO(original_weights)
    network.train(
        trainer=PersonHeadTrainer, data=str((data/"dataset.yaml").resolve()),
        epochs=args.epochs, imgsz=512, batch=4, device=0 if device == "cuda:0" else "cpu",
        freeze=22, workers=0, seed=SEED, deterministic=True, optimizer="AdamW", lr0=0.0008,
        lrf=0.15, warmup_epochs=0.4, patience=0, mosaic=0.0, scale=0.25, mixup=0.0,
        plots=False, amp=False, cache=False, project=str(args.out.resolve()), name="head", verbose=False,
    )
    best = Path(network.trainer.best)
    if not best.is_file():
        raise FileNotFoundError("Validation-selected checkpoint was not written")
    del network
    print("Training complete. Evaluating the unchanged test sample.", flush=True)

    metrics = {}
    run = {
        "people": len(truth["annotations"]), "negatives": len(negatives), "device": device,
        "epochs": args.epochs, "seed": SEED, "test_manifest_sha256": digest(ground_path),
        "base_sha256": YOLO_WEIGHTS_SHA256, "initial_sha256": digest(initial_path),
        "trained_sha256": digest(best), "trained_checkpoint": best.relative_to(Path.cwd()).as_posix(),
    }
    for name, path in (("Pretrained YOLOv8n", None), ("Person head before training", initial_path),
                       ("Fine-tuned person head", best)):
        if path is None:
            predictions = read_json(previous / "yolo.json")
        else:
            detector = YOLO(path)
            predictions = collect(detector, truth, images, device, SEED, True, CONDITIONS)
            del detector
            output = "initial_predictions.json" if path == initial_path else "finetuned_predictions.json"
            write_json(args.out / output, predictions)
        metrics[name] = {}
        for condition, rows in predictions.items():
            area = score(truth, rows)
            fixed = operating_point(match_at_iou50(truth, rows), 0.50, negatives)
            if fixed["tp"] + fixed["fn"] != run["people"]:
                raise ValueError("The test predictions and labels disagree.")
            metrics[name][condition] = {**area, "fixed": fixed}
    write_json(args.out / "metrics.json", metrics)
    write_json(args.out / "run.json", run)
    report(args.out, metrics, run)
    print((args.out / "table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
