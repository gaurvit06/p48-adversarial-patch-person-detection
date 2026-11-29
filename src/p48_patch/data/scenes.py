"""Load an audited INRIA test set or a fixed subset of COCO val2017."""

from __future__ import annotations

import json
import random
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from PIL import Image

from .audit import boxes_from_annotation, image_files, paired_annotation, positive_images

COCO_IMAGES = "https://s3.amazonaws.com/images.cocodataset.org/val2017"


def fetch_image(root: Path, record: dict, source: str = COCO_IMAGES) -> None:
    name = record["file_name"]
    if not re.fullmatch(r"\d{12}\.jpg", name):
        raise ValueError(f"Unexpected COCO filename: {name}")
    target = root / name
    if target.exists():
        return
    staging = target.with_suffix(".part")
    for attempt in range(3):
        try:
            with urlopen(f"{source}/{name}?p48=image", timeout=30) as response, staging.open("wb") as output:
                shutil.copyfileobj(response, output)
            with Image.open(staging) as photo:
                photo.load()
            staging.replace(target)
            return
        except (URLError, TimeoutError, OSError) as error:
            if attempt == 2:
                raise RuntimeError(f"Could not download COCO image {name}") from error
        finally:
            staging.unlink(missing_ok=True)


def coco_scenes(root: Path, count: int, seed: int) -> tuple[dict, Path]:
    source = json.loads((root / "instances_val2017.json").read_text(encoding="utf-8"))
    person = next(category for category in source["categories"] if category["name"] == "person")
    person_boxes = [box for box in source["annotations"] if box["category_id"] == person["id"]]
    with_person = {box["image_id"] for box in person_boxes if not box["iscrowd"]}
    with_any_label = {box["image_id"] for box in person_boxes}
    # These CC BY/CC BY-SA entries allow adaptations. Preserve attribution metadata.
    licenses = {
        row["id"]: row for row in source["licenses"]
        if row["url"].startswith((
            "http://creativecommons.org/licenses/by/",
            "http://creativecommons.org/licenses/by-sa/",
        ))
    }
    positives, negatives = [], []
    for record in sorted(source["images"], key=lambda image: image["id"]):
        if record["license"] not in licenses:
            continue
        if record["id"] in with_person:
            positives.append(record)
        elif record["id"] not in with_any_label:
            negatives.append(record)
    randomizer = random.Random(seed)
    negative_count = max(1, count // 5)
    images = sorted(
        randomizer.sample(positives, count - negative_count)
        + randomizer.sample(negatives, negative_count),
        key=lambda image: image["id"],
    )
    chosen = {image["id"] for image in images}
    image_root = root / "val2017"
    image_root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda record: fetch_image(image_root, record), images))
    dataset = {
        "info": {"description": "Deterministic person subset of official COCO val2017"},
        "images": images,
        "annotations": [box for box in person_boxes if box["image_id"] in chosen],
        "categories": [person],
        "licenses": list(licenses.values()),
    }
    return dataset, image_root


def inria_scenes(root: Path) -> tuple[dict, Path]:
    split = root / "Test"
    positives = positive_images(split)
    negatives = image_files(split / "neg")
    if not positives or not negatives:
        raise ValueError("Expected full-scene INRIA Test/pos (or Test/images) and Test/neg directories.")
    images, annotations = [], []
    for image_id, path in enumerate(positives + negatives, start=1):
        with Image.open(path) as photo:
            width, height = photo.size
        images.append({
            "id": image_id, "file_name": path.relative_to(root).as_posix(),
            "width": width, "height": height,
        })
        if path.is_relative_to(split / "neg"):
            continue
        annotation = paired_annotation(path)
        if annotation is None:
            raise ValueError(f"Missing INRIA label for {path}")
        boxes = boxes_from_annotation(annotation)
        if not boxes:
            raise ValueError(f"No person boxes in positive INRIA annotation {annotation}")
        for x1, y1, x2, y2 in boxes:
            if min(x1, y1) < 0 or not x1 < x2 <= width or not y1 < y2 <= height:
                raise ValueError(f"Invalid person box in {annotation}: {(x1, y1, x2, y2)}")
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id, "category_id": 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1),
                "iscrowd": 0,
            })
    return {
        "info": {"description": "Full-scene INRIA official test split"},
        "images": images, "annotations": annotations, "categories": [{"id": 1, "name": "person"}],
    }, root
