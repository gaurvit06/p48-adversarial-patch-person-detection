"""Prepare a fixed-size mixed INRIA and COCO training and validation set."""

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import yaml
from PIL import Image

from p48_patch.benchmark import digest, write_json
from p48_patch.data.openimages import flickr_id
from p48_patch.data.scenes import fetch_image
from reproduce import COCO_ARCHIVE_SHA256
from verify_openimages import read_json

ROOT = Path("data/mixed_inria_coco")
SEED = 52
COUNTS = {"train": (180, 180, 180, 170, 100), "val": (35, 35, 34, 70, 30)}


def coco_metadata():
    cache = Path("data/coco")
    archive = cache / "annotations.zip.part"
    if not archive.is_file():
        raise FileNotFoundError("COCO annotation archive is absent. Keep the original official ZIP at data/coco/annotations.zip.part.")
    if digest(archive) != COCO_ARCHIVE_SHA256:
        raise ValueError("COCO annotation archive checksum differs from the official snapshot")
    with ZipFile(archive) as source, source.open("annotations/instances_train2017.json") as stream:
        return json.load(stream)


def pool_coco(excluded_flickr: set[str]) -> tuple[dict, dict]:
    print("Reading the official COCO train2017 annotations.", flush=True)
    data = coco_metadata()
    person = next(category["id"] for category in data["categories"] if category["name"] == "person")
    boxes = defaultdict(list)
    crowd_images = set()
    for row in data["annotations"]:
        if row["category_id"] != person:
            continue
        if row["iscrowd"]:
            crowd_images.add(row["image_id"])
        boxes[row["image_id"]].append((row["bbox"], row["area"]))
    licences = {
        row["id"]: row["url"] for row in data["licenses"]
        if row["url"].startswith((
            "http://creativecommons.org/licenses/by/", "http://creativecommons.org/licenses/by-sa/",
            "https://creativecommons.org/licenses/by/", "https://creativecommons.org/licenses/by-sa/",
        ))
    }
    groups = {"small": [], "other": [], "negative": []}
    for row in sorted(data["images"], key=lambda x: x["id"]):
        identity = row["id"]
        if row["license"] not in licences or identity in crowd_images or flickr_id(row["flickr_url"]) in excluded_flickr:
            continue
        if identity not in boxes:
            kind = "negative"
        else:
            kind = "small" if any(area < 32**2 for _, area in boxes[identity]) else "other"
        groups[kind].append(dict(row, license_url=licences[row["license"]]))
    return groups, boxes


def normalized_labels(boxes: list, width: int, height: int) -> list[tuple]:
    normalized = []
    for x, y, w, h in boxes:
        x1, y1, x2, y2 = max(x, 0), max(y, 0), min(width, x+w), min(height, y+h)
        if x2 <= x1 or y2 <= y1:
            raise ValueError("A selected COCO person box is outside the image")
        normalized.append(((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height))
    return normalized


def copy_scene(root: Path, role: str, source: Path, filename: str, labels: str, expected: str) -> None:
    image = root / "images" / role / filename
    label = root / "labels" / role / (Path(filename).stem + ".txt")
    image.parent.mkdir(parents=True, exist_ok=True)
    label.parent.mkdir(parents=True, exist_ok=True)
    if not image.is_file() or digest(image) != expected:
        shutil.copyfile(source, image)
    label.write_text(labels, encoding="ascii")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT)
    args = cli.parse_args()
    root = args.data
    root.mkdir(parents=True, exist_ok=True)
    inria_root = Path("data/inria_finetune")
    inria = read_json(Path("runs/inria_finetune/training_manifest.json"))
    external = read_json(Path("runs/openimages/ground_truth.json"))
    original_coco = read_json(Path("runs/coco/ground_truth.json"))
    inria_test = read_json(Path("runs/inria_finetune/calibrated/ground_truth.json"))
    exclusions = {flickr_id(r["source_page"]) for r in external["images"]}
    exclusions |= {flickr_id(r["flickr_url"]) for r in original_coco["images"]}
    exclusions.discard(None)
    hashes = {digest(Path("data/openimages/validation") / r["file_name"]) for r in external["images"]}
    hashes |= {digest(Path("data/coco/val2017") / r["file_name"]) for r in original_coco["images"]}
    hashes |= {digest(Path("data/inria_finetune_holdout") / r["file_name"]) for r in inria_test["images"]}
    groups, boxes = pool_coco(exclusions)
    rng = random.Random(SEED)
    for group in groups.values():
        rng.shuffle(group)
    prepared = {}
    for role, counts in COUNTS.items():
        coco = []
        for kind, count in zip(("small", "other", "negative"), counts[:3], strict=True):
            group = groups[kind]
            coco.extend(group[:count])
            del group[:count]
        inria_positive = sorted([r for r in inria[role] if r["positive"]], key=lambda x: x["source"])
        inria_negative = sorted([r for r in inria[role] if not r["positive"]], key=lambda x: x["source"])
        source_inria = rng.sample(inria_positive, counts[3]) + rng.sample(inria_negative, counts[4])
        prepared[role] = (coco, source_inria)

    cache = Path("data/coco/train2017")
    cache.mkdir(parents=True, exist_ok=True)
    print("Fetching only the selected COCO train2017 scenes.", flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(lambda row: fetch_image(cache, row, "https://s3.amazonaws.com/images.cocodataset.org/train2017"),
                      [row for coco, _ in prepared.values() for row in coco]))
    manifest = {}
    for role, (coco, source_inria) in prepared.items():
        records = []
        for row in coco:
            name = row["file_name"]
            source = cache / name
            sha = digest(source)
            with Image.open(source) as image:
                if image.size != (row["width"], row["height"]):
                    raise ValueError(f"COCO file dimensions differ from annotations: {name}")
            xywh = [coords for coords, area in boxes.get(row["id"], [])]
            labels = normalized_labels(xywh, row["width"], row["height"])
            label_text = "".join("0 " + " ".join(f"{value:.9f}" for value in box) + "\n" for box in labels)
            filename = "coco_" + name
            if sha in hashes:
                raise ValueError(f"Duplicate selected image: {filename}")
            hashes.add(sha)
            copy_scene(root, role, source, filename, label_text, sha)
            records.append({"name": filename, "sha256": sha, "domain": "COCO", "boxes": len(labels),
                            "license": row["license_url"], "flickr_url": row["flickr_url"]})
        for row in source_inria:
            raw = PurePosixPath(row["source"])
            name = raw.parent.name + "_" + raw.name
            source = inria_root / "images" / role / name
            sha = digest(source)
            if sha != row["sha256"] or sha in hashes:
                raise ValueError(f"Invalid or duplicate INRIA image: {name}")
            hashes.add(sha)
            label_text = (inria_root / "labels" / role / (Path(name).stem + ".txt")).read_text(encoding="ascii")
            filename = "inria_" + name
            copy_scene(root, role, source, filename, label_text, sha)
            records.append({"name": filename, "sha256": sha, "domain": "INRIA", "boxes": row["boxes"],
                            "source": row["source"]})
        if {path.name for path in (root / "images" / role).iterdir()} != {row["name"] for row in records}:
            raise ValueError(f"Unexpected files in the mixed {role} image folder")
        manifest[role] = records
        print(role, dict(Counter(row["domain"] for row in records)), flush=True)
    (root / "dataset.yaml").write_text(yaml.safe_dump({
        "path": root.resolve().as_posix(), "train": "images/train", "val": "images/val", "names": {0: "person"},
    }), encoding="utf-8")
    write_json(root / "manifest.json", {"seed": SEED, "splits": manifest})
    print(f"Mixed dataset ready: {root / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
