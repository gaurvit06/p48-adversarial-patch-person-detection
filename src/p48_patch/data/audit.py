"""Audit INRIA Person directory layout and PASCAL annotation consistency."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
BOX_RE = re.compile(r"Bounding box .*?: \((\d+),\s*(\d+)\)\s*-\s*\((\d+),\s*(\d+)\)")


def image_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def positive_images(split: Path) -> list[Path]:
    # The Kaggle mirror moves the full-scene test positives from pos to images.
    originals = image_files(split / "pos")
    if originals or split.name != "Test":
        return originals
    return image_files(split / "images")


def paired_annotation(image: Path) -> Path | None:
    candidates = (
        image.with_suffix(".txt"),
        image.parent.parent / "annotations" / f"{image.stem}.txt",
        image.parent.parent / "Annotations" / f"{image.stem}.xml",
        image.parent.parent / "Annotations" / f"{image.stem}.txt",
        image.parent / "annotations" / f"{image.stem}.txt",
    )
    return next((p for p in candidates if p.is_file()), None)


def boxes_from_annotation(path: Path) -> list[tuple[int, int, int, int]]:
    if path.suffix.lower() == ".xml":
        tree = ElementTree.parse(path)
        boxes = []
        for obj in tree.findall("object"):
            if (obj.findtext("name") or "").lower() not in {"person", "pasperson"}:
                continue
            box = obj.find("bndbox")
            if box is not None:
                boxes.append(tuple(int(box.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax")))
        return boxes
    return [tuple(map(int, match.groups())) for line in path.read_text(errors="replace").splitlines() if (match := BOX_RE.search(line))]


def audit(root: Path) -> dict:
    positives = positive_images(root / "Train") + positive_images(root / "Test")
    negatives = image_files(root / "Train" / "neg") + image_files(root / "Test" / "neg")
    issues: list[dict[str, str]] = []
    annotated = 0
    total_boxes = 0
    dimensions = set()
    for image in positives:
        annotation = paired_annotation(image)
        if annotation is None:
            issues.append({"image": str(image.relative_to(root)), "issue": "missing annotation"})
            continue
        annotated += 1
        try:
            boxes = boxes_from_annotation(annotation)
            total_boxes += len(boxes)
            with Image.open(image) as photo:
                width, height = photo.size
            dimensions.add((width, height))
            if not boxes:
                issues.append({"image": str(image.relative_to(root)), "issue": "no person boxes"})
            for box in boxes:
                x1, y1, x2, y2 = box
                if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1:
                    issues.append({"image": str(image.relative_to(root)), "issue": f"invalid box {box} for {width}x{height}"})
        except Exception as exc:  # malformed third-party annotation/image
            issues.append({"image": str(image.relative_to(root)), "issue": f"could not parse pair: {exc}"})
    return {
        "root": str(root.resolve()),
        "image_count": len(positives) + len(negatives),
        "positive_images": len(positives),
        "negative_images": len(negatives),
        "annotated_image_count": annotated,
        "person_box_count": total_boxes,
        "image_sizes": [list(size) for size in sorted(dimensions)],
        "issue_count": len(issues),
        "issues": issues,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Root of the extracted INRIA dataset")
    parser.add_argument("--output", type=Path, help="Optional path to write the JSON report")
    args = parser.parse_args()
    report = audit(args.root)
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if report["positive_images"] == 0 or report["issue_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
