"""Reproduce the local INRIA comparison from the supplied Person archive."""

import argparse
import os
import random
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import torch

from p48_patch.benchmark import collect, digest, load_detector, score, write_json
from p48_patch.data.audit import IMAGE_SUFFIXES
from p48_patch.data.scenes import inria_scenes
from verify_openimages import match_at_iou50, operating_point

ARCHIVE_HASH = "b1410e741e6160f31c7957cff90681857c8a4156dea9847dbb9beb3e6f1d388b"
CONDITIONS = ("clean", "jpeg", "occluded", "occluded_jpeg")
SEED = 48
DETECTORS = ("YOLOv8n", "Faster R-CNN R50-FPN")


def stage_sample(path: Path, root: Path, seed: int = SEED,
                 excluded: frozenset[str] = frozenset()) -> None:
    if digest(path) != ARCHIVE_HASH:
        raise ValueError("Expected the recorded INRIA Person archive; ZIP checksum differs.")
    with ZipFile(path) as z:
        members = [PurePosixPath(name) for name in z.namelist() if not name.endswith("/")]
        positives, negatives = [
            sorted(member for member in members
                   if member.parts[:3] == ("INRIAPerson", "Test", section)
                   and len(member.parts) == 4 and member.suffix.lower() in IMAGE_SUFFIXES)
            for section in ("images", "neg")
        ]
        if len(positives) != 288 or len(negatives) != 453:
            raise ValueError("The archive is missing the official test scenes.")
        rng = random.Random(seed)
        available = lambda items: [item for item in items if "/".join(item.parts[1:]) not in excluded]
        chosen = rng.sample(available(positives), 90)
        annotation_paths = [
            PurePosixPath("INRIAPerson", "Test", "annotations", f"{member.stem}.txt") for member in chosen
        ]
        ids = chosen + rng.sample(available(negatives), 70) + annotation_paths
        if len(set(ids)) != 250:
            raise ValueError("The test sample contains a duplicate archive path")
        for member in ids:
            destination = root.joinpath(*member.parts[1:])
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".part")
            try:
                with z.open(member.as_posix()) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
    truth, _ = inria_scenes(root)
    expected = {"/".join(member.parts[1:]) for member in ids if member.suffix.lower() in IMAGE_SUFFIXES}
    if {image["file_name"] for image in truth["images"]} != expected:
        raise ValueError("The sample directory contains unexpected test files. Use a fresh --data-dir.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", default=Path("runs/inria_local"), type=Path)
    parser.add_argument("--data-dir", default=Path("data/inria_test_sample"), type=Path)
    args = parser.parse_args()
    stage_sample(args.archive, args.data_dir)
    truth, images = inria_scenes(args.data_dir)
    negatives = {image["id"] for image in truth["images"] if image["file_name"].startswith("Test/neg/")}
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "ground_truth.json", truth)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    run = {
        "sample_seed": SEED, "images": len(truth["images"]), "people": len(truth["annotations"]),
        "negatives": len(negatives), "device": device, "torch": torch.__version__,
        "archive_sha256": ARCHIVE_HASH, "manifest_sha256": digest(args.out / "ground_truth.json"),
        "weights": {}, "jpeg_quality": 50, "confidence": 0.50, "fixed_match_iou": 0.50,
    }
    print(f"INRIA sample: {run['images']} scenes with {run['people']} person boxes. Computing on {device}.", flush=True)
    rows = [
        "# Local INRIA Person results", "",
        f"Sample of 90 positive and 70 negative official test scenes, with {run['people']} person boxes.",
        "This archive lacks published usage terms. Raw images and annotations are kept local.", "",
        "| Detector | Condition | AP50-95 | AP50 | F1 | False detections | Misses | Negative scenes with false alarms |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    metrics = {}
    for index, name in enumerate(DETECTORS):
        is_yolo = index == 0
        print(f"Running {name}", flush=True)
        model, weights = load_detector(is_yolo, device)
        before = digest(weights)
        predictions = collect(model, truth, images, device, SEED, is_yolo, CONDITIONS)
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        run["weights"][name] = {"filename": weights.name, "sha256": before}
        write_json(args.out / ("yolo.json" if is_yolo else "faster_rcnn.json"), predictions)
        metrics[name] = {}
        for condition, detections in predictions.items():
            fixed = operating_point(match_at_iou50(truth, detections), 0.50, negatives)
            if fixed["tp"] + fixed["fn"] != run["people"]:
                raise ValueError(f"Unscored labels in {name}, {condition}")
            ap = score(truth, detections)
            metrics[name][condition] = {**ap, "fixed": fixed}
            rows.append(
                f"| {name} | {condition} | {100*ap['person_ap']:.2f} | {100*ap['ap50']:.2f} | "
                f"{fixed['f1']:.1%} | {fixed['fp']} | {fixed['fn']} | {fixed['false_alarm_images']}/{len(negatives)} |"
            )
        write_json(args.out / "metrics.json", metrics)
        write_json(args.out / "run.json", run)
    rows.extend(["", "The scenes and matching rules are identical across conditions. Counts use confidence 0.50 and box IoU 0.50."])
    (args.out / "table.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print((args.out / "table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
