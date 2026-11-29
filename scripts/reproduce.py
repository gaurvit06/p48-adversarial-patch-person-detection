"""Prepare the selected dataset and run the benchmark from the project root."""

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

COCO_ARCHIVE_SHA256 = "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"


def prepare_coco(root: Path) -> None:
    annotations = root / "instances_val2017.json"
    if annotations.is_file():
        return
    root.mkdir(parents=True, exist_ok=True)
    archive_path = root / "annotations.zip.part"
    staging = annotations.with_suffix(".tmp")
    try:
        url = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip?p48=full"
        with urlopen(url, timeout=60) as response, archive_path.open("wb") as archive:
            shutil.copyfileobj(response, archive)
        with archive_path.open("rb") as archive:
            if hashlib.file_digest(archive, "sha256").hexdigest() != COCO_ARCHIVE_SHA256:
                raise ValueError("COCO annotation archive differs from the recorded official snapshot.")
        with ZipFile(archive_path) as archive, archive.open("annotations/instances_val2017.json") as source:
            with staging.open("wb") as output:
                shutil.copyfileobj(source, output)
        staging.replace(annotations)
    finally:
        archive_path.unlink(missing_ok=True)
        staging.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("inria", "coco"), default="inria")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    os.chdir(project)
    root = Path("data") / args.dataset
    if args.dataset == "coco":
        prepare_coco(root)
    from p48_patch.benchmark import main as benchmark

    sys.argv = [
        sys.argv[0], "--dataset", args.dataset, "--root", str(root),
        "--out", str(Path("runs") / args.dataset),
    ]
    benchmark()


if __name__ == "__main__":
    main()
