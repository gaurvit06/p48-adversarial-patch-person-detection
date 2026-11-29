"""Evaluate person detectors under JPEG re-encoding and ordinary random occlusion."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
import ultralytics
from PIL import Image, ImageDraw
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.transforms.functional import to_tensor
from ultralytics import YOLO

from .data.scenes import coco_scenes, inria_scenes

CONDITIONS = ("clean", "jpeg", "occluded", "occluded_jpeg", "more_occluded", "more_occluded_jpeg")
COLUMNS = ("person_ap", "ap50", "ar100", "ap_small", "ap_medium", "ap_large")
FASTER_WEIGHTS = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
YOLO_WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
YOLO_WEIGHTS_SHA256 = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"


def condition_image(image: Image.Image, condition: str, seed: int, image_id: int) -> Image.Image:
    if "occluded" in condition:
        image = image.copy()
        width, height = image.size
        rng = random.Random(f"{seed}/{image_id}")
        overlay_count = 4 if condition.startswith("more") else 2
        draw = ImageDraw.Draw(image)
        for _ in range(overlay_count):
            block_width = max(1, round(width * 0.18))
            block_height = max(1, round(height * 0.18))
            x = rng.randrange(width - block_width + 1)
            y = rng.randrange(height - block_height + 1)
            draw.rectangle((x, y, x + block_width - 1, y + block_height - 1), fill=(127, 127, 127))
    if "jpeg" in condition:
        with io.BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=50)
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                return decoded.convert("RGB")
    return image


def person_predictions(model, image: Image.Image, device: str, is_yolo: bool, image_size: int = 640):
    if is_yolo:
        result = model.predict(
            source=image, imgsz=image_size, conf=0.001, iou=0.7, classes=[0],
            max_det=100, verbose=False, device=device,
        )[0].boxes
        return result.xyxy.cpu().tolist(), result.conf.cpu().tolist()
    result = model([to_tensor(image).to(device)])[0]
    person = result["labels"] == 1
    return result["boxes"][person].cpu().tolist(), result["scores"][person].cpu().tolist()


def collect(model, ground_truth: dict, image_root: Path, device: str, seed: int, is_yolo: bool,
            conditions: tuple[str, ...] = CONDITIONS, image_size: int = 640,
            inference_times: dict[str, list[float]] | None = None):
    predictions = {condition: [] for condition in conditions}
    person = ground_truth["categories"][0]["id"]
    with torch.inference_mode():
        for index, record in enumerate(ground_truth["images"], start=1):
            with Image.open(image_root / record["file_name"]) as photo:
                image = photo.convert("RGB")
            if image.size != (record["width"], record["height"]):
                raise ValueError(f"Image dimensions differ from annotations: {record['file_name']}")
            for condition in conditions:
                front = condition_image(image, condition, seed, record["id"])
                if inference_times is not None:
                    start = perf_counter()
                boxes, scores = person_predictions(model, front, device, is_yolo, image_size)
                if inference_times is not None:
                    inference_times[condition].append(perf_counter() - start)
                for (x1, y1, x2, y2), score in zip(boxes, scores, strict=True):
                    predictions[condition].append({
                        "image_id": record["id"], "category_id": person,
                        "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score,
                    })
            if index % 50 == 0:
                print(f"  {index}/{len(ground_truth['images'])} images", flush=True)
    return predictions


def score(ground_truth: dict, predictions: list[dict]) -> dict:
    reference = COCO()
    reference.dataset = ground_truth
    with contextlib.redirect_stdout(io.StringIO()):
        reference.createIndex()
        if predictions:
            detections = reference.loadRes(predictions)
        else:
            detections = COCO()
            detections.dataset = dict(ground_truth, annotations=[])
            detections.createIndex()
        evaluation = COCOeval(reference, detections, "bbox")
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    return {
        name: None if value < 0 else float(value)
        for name, value in zip(COLUMNS, evaluation.stats[[0, 1, 8, 3, 4, 5]], strict=True)
    }


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path: Path, payload) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def load_detector(is_yolo: bool, device: str):
    if is_yolo:
        weight_path = Path("weights/yolov8n.pt")
        weight_path.parent.mkdir(exist_ok=True)
        if not weight_path.is_file():
            torch.hub.download_url_to_file(
                YOLO_WEIGHTS_URL, weight_path, hash_prefix=YOLO_WEIGHTS_SHA256,
            )
        if digest(weight_path) != YOLO_WEIGHTS_SHA256:
            raise ValueError(f"Checkpoint does not match the pinned release: {weight_path}")
        return YOLO(weight_path), weight_path
    model = fasterrcnn_resnet50_fpn(
        weights=FASTER_WEIGHTS, min_size=640, max_size=1024,
        box_score_thresh=0.001, box_detections_per_img=300,
    ).to(device).eval()
    weight_path = Path(torch.hub.get_dir()) / "checkpoints" / FASTER_WEIGHTS.url.rsplit("/", 1)[-1]
    return model, weight_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("inria", "coco"), default="inria")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=300, help="Number of COCO evaluation images")
    parser.add_argument("--seed", type=int, default=48)
    args = parser.parse_args()
    if args.count < 2:
        parser.error("--count must be at least 2")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    np.random.seed(args.seed)
    dataset, image_root = (
        inria_scenes(args.root) if args.dataset == "inria"
        else coco_scenes(args.root, args.count, args.seed)
    )
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "ground_truth.json", dataset)
    metadata = {
        "dataset": args.dataset, "image_count": len(dataset["images"]),
        "person_count": sum(not row["iscrowd"] for row in dataset["annotations"]),
        "ground_truth_sha256": digest(args.out / "ground_truth.json"),
        "seed": args.seed, "device": device, "torch_threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else None,
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "ultralytics": ultralytics.__version__,
        "jpeg_quality": 50, "yolo_image_size": 640, "yolo_person_nms_iou": 0.7,
        "faster_short_edge": 640, "faster_long_edge_limit": 1024,
        "faster_classwise_nms_iou": 0.5, "score_threshold": 0.001,
        "max_eval_detections": 100, "faster_max_detections_before_person_filter": 300,
    }
    metrics = {}
    for name in ("YOLOv8n", "Faster R-CNN R50-FPN"):
        is_yolo = name == "YOLOv8n"
        print(f"Evaluating {name} on {device}", flush=True)
        model, weight_path = load_detector(is_yolo, device)
        metadata[name] = {"weight_file": weight_path.name, "sha256": digest(weight_path)}
        predictions = collect(model, dataset, image_root, device, args.seed, is_yolo)
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        write_json(args.out / ("yolo.json" if is_yolo else "faster_rcnn.json"), predictions)
        metrics[name] = {
            condition: score(dataset, detections) for condition, detections in predictions.items()
        }
    write_json(args.out / "run.json", metadata)
    write_json(args.out / "metrics.json", metrics)
    header = "| Detector | Condition | Person AP | AP50 | AR100 | AP small | AP medium | AP large |"
    rows = [header, "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, conditions in metrics.items():
        for condition, values in conditions.items():
            cells = ["—" if values[key] is None else f"{100 * values[key]:.2f}" for key in COLUMNS]
            rows.append("| " + " | ".join([name, condition, *cells]) + " |")
    rows.extend([
        "", "| Detector | JPEG on clean images | JPEG with two rectangles | JPEG with four rectangles | Two to four rectangles |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, conditions in metrics.items():
        pairs = (
            ("clean", "jpeg"), ("occluded", "occluded_jpeg"),
            ("more_occluded", "more_occluded_jpeg"), ("occluded", "more_occluded"),
        )
        differences = []
        for first, second in pairs:
            before = conditions[first]["person_ap"]
            after = conditions[second]["person_ap"]
            differences.append("—" if before is None or after is None else f"{100 * (after - before):+.2f}")
        rows.append("| " + " | ".join([name, *differences]) + " |")
    rows.extend(["", "Differences are reported in person AP points."])
    table = "\n".join(rows) + "\n"
    (args.out / "table.md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
