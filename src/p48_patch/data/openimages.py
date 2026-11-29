"""Build a deterministic Open Images MIAP validation sample."""

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from PIL import Image

BASE = "https://storage.googleapis.com/openimages"
SOURCES = {
    "miap.csv": f"{BASE}/open_images_extended_miap/open_images_extended_miap_boxes_val.csv",
    "labels.csv": f"{BASE}/v5/validation-annotations-human-imagelabels-boxable.csv",
    "images.csv": f"{BASE}/2018_04/validation/validation-images-with-rotation.csv",
    "hierarchy.json": f"{BASE}/2018_04/bbox_labels_600_hierarchy.json",
}
PERSON = "/m/01g317"
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/validation"


def fetch(url: str, path: Path, check_image: bool = False) -> None:
    if path.is_file():
        return
    temporary = path.with_suffix(".part")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=35) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
            if check_image:
                with Image.open(temporary) as photo:
                    photo.load()
            temporary.replace(path)
            return
        except (URLError, OSError) as exc:
            if attempt == 2:
                raise RuntimeError(f"Download failed for {url}") from exc
        finally:
            temporary.unlink(missing_ok=True)


def csv_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def family(node: dict, under_person: bool = False):
    label = node["LabelName"]
    under_person = under_person or label == PERSON
    if under_person:
        yield label
    for child in node.get("Subcategory", []):
        yield from family(child, under_person)


def flickr_id(url: str) -> str | None:
    match = re.search(r"/(\d+)_[0-9a-fA-F]+|/photos/[^/]+/(\d+)(?:/|$)", url)
    return (match[1] or match[2]) if match else None


def file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare(root: Path, original_gt: Path, original_images: Path, seed: int = 48,
            previous_openimages: Path | None = None,
            extra_openimages: tuple[Path, ...] = ()):
    root.mkdir(parents=True, exist_ok=True)
    image_root = root / "validation"
    image_root.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda name: fetch(SOURCES[name], root / name), SOURCES))
    hierarchy = json.loads((root / "hierarchy.json").read_text(encoding="utf-8"))
    person_labels = set(family(hierarchy))
    if PERSON not in person_labels:
        raise ValueError("Official Open Images hierarchy does not contain Person")

    miap = defaultdict(list)
    for row in csv_rows(root / "miap.csv"):
        if row["LabelName"] == PERSON:
            miap[row["ImageID"]].append(row)

    negatives, conflicting_positives = set(), set()
    for row in csv_rows(root / "labels.csv"):
        if row["Source"] not in {"verification", "crowdsource-verification"}:
            continue
        if row["LabelName"] == PERSON and row["Confidence"] == "0":
            negatives.add(row["ImageID"])
        elif row["LabelName"] in person_labels and row["Confidence"] == "1":
            conflicting_positives.add(row["ImageID"])
    negatives -= conflicting_positives | miap.keys()

    original_records = json.loads(original_gt.read_text(encoding="utf-8"))["images"]
    original_ids = {flickr_id(record.get("flickr_url", "")) for record in original_records} - {None}
    original_hashes = {file_hash(original_images / record["file_name"]) for record in original_records}
    previous_keys = set()
    history = ((previous_openimages,) if previous_openimages is not None else ()) + extra_openimages
    for previous_path in history:
        previous = json.loads(previous_path.read_text(encoding="utf-8"))["images"]
        previous_keys |= {row["openimages_id"] for row in previous}
        original_ids |= {flickr_id(row["source_page"]) for row in previous} - {None}
        original_hashes |= {file_hash(image_root / row["file_name"]) for row in previous}
    positive_pool, negative_pool = [], []
    for row in sorted(csv_rows(root / "images.csv"), key=lambda item: item["ImageID"]):
        key = row["ImageID"]
        if key in previous_keys or row["Subset"] != "validation" or row["Rotation"].strip() not in {"0", "0.0"}:
            continue
        if not re.fullmatch(r"[0-9a-f]{16}", key):
            raise ValueError(f"Unexpected Open Images ID: {key}")
        if row["License"] not in {"http://creativecommons.org/licenses/by/2.0/", "https://creativecommons.org/licenses/by/2.0/"}:
            continue
        if flickr_id(row["OriginalURL"]) in original_ids:
            continue
        if key in miap and all(
            annotation["IsGroupOf"] == "0" and annotation["IsDepictionOf"] == "0"
            for annotation in miap[key]
        ):
            positive_pool.append(row)
        elif key in negatives:
            negative_pool.append(row)

    rng = random.Random(seed)
    positives = rng.sample(positive_pool, 90)
    negatives = rng.sample(negative_pool, 70)
    selected = sorted(positives + negatives, key=lambda row: row["ImageID"])
    print(f"Open Images eligible pools: {len(positive_pool)} positive, {len(negative_pool)} negative", flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(
            lambda row: fetch(f"{IMAGE_URL}/{row['ImageID']}.jpg", image_root / f"{row['ImageID']}.jpg", True),
            selected,
        ))

    images, annotations = [], []
    negative_ids = {row["ImageID"] for row in negatives}
    for row in selected:
        key = row["ImageID"]
        path = image_root / f"{key}.jpg"
        if file_hash(path) in original_hashes:
            raise ValueError(f"Open Images file duplicates a previous benchmark image: {key}")
        with Image.open(path) as photo:
            photo.load()
            width, height = photo.size
        image_id = int(key, 16)
        images.append({
            "id": image_id, "file_name": path.name, "openimages_id": key,
            "width": width, "height": height, "verified_negative": key in negative_ids,
            "author": row["Author"], "license": row["License"],
            "source_page": row["OriginalLandingURL"],
        })
        for box in miap.get(key, ()):
            x1, x2, y1, y2 = (float(box[name]) for name in ("XMin", "XMax", "YMin", "YMax"))
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError(f"Invalid person box for {key}")
            w, h = (x2 - x1) * width, (y2 - y1) * height
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id, "category_id": 1,
                "bbox": [x1 * width, y1 * height, w, h], "area": w * h, "iscrowd": 0,
                "occluded": box["IsOccluded"] == "1", "truncated": box["IsTruncated"] == "1",
            })
    return {
        "info": {"description": "Open Images validation, MIAP positives and verified person negatives", "seed": seed},
        "images": images, "annotations": annotations, "categories": [{"id": 1, "name": "person"}],
    }, image_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/openimages"))
    parser.add_argument("--coco-ground-truth", type=Path, default=Path("runs/coco/ground_truth.json"))
    parser.add_argument("--coco-images", type=Path, default=Path("data/coco/val2017"))
    args = parser.parse_args()
    dataset, _ = prepare(args.root, args.coco_ground_truth, args.coco_images)
    output = args.root / "evaluation.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(dataset, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(f"Prepared {len(dataset['images'])} images and {len(dataset['annotations'])} person boxes")


if __name__ == "__main__":
    main()
