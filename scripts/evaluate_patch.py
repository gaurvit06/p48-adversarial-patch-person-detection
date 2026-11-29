"""Evaluate trained patches on held-out INRIA test scenes: attack, transfer, defences and ablations.

Every labelled person on the official-test sample (90 positive and 70 negative scenes) receives a
patch of the same size at the same place. Controls with the same geometry (a gray square and a
random-noise square) separate the optimised pixels from ordinary occlusion. Three detectors are
scored on identical inputs: YOLOv8n, YOLOv8s and Faster R-CNN R50-FPN.

Patches are passed as NAME=PATH. Patches named in --full also get the defence conditions
(JPEG quality 50, Gaussian blur radius 1.5) and the patch-size sweep. The defences are not adaptive:
the patch was optimised without them.
"""

import argparse
import io
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from torchvision.transforms.functional import to_tensor
from ultralytics import YOLO

from p48_patch.benchmark import digest, load_detector, person_predictions, score, write_json
from p48_patch.data.scenes import inria_scenes
from p48_patch.patch import PATCH_SIDE_FRACTION, paste_patches, to_pil
from verify_openimages import match_at_iou50, operating_point

SEED = 48
CONFIDENCE = 0.50
JPEG_QUALITY = 50
BLUR_RADIUS = 1.5
SCALES = {"scale010": 0.10, "scale015": 0.15, "scale030": 0.30}
ROTATIONS = {"rot30": 0.5236, "rot45": 0.7854}  # in-plane rotation of the pasted patch, radians (30 and 45 degrees)
BRIGHTNESS = {"dark": 0.6, "bright": 1.4}  # patch pixels multiplied by this factor (then clipped to [0,1])
TILTS = {"tilt30": 0.866, "tilt60": 0.5}  # horizontal squeeze = cos(30 deg), cos(60 deg)
DETECTORS = ("YOLOv8n", "YOLOv8s", "Faster R-CNN")


def defend(image: Image.Image, kind: str | None) -> Image.Image:
    if kind and kind.startswith("jpeg"):  # "jpeg" = quality 50 (the main setting); "jpeg95", "jpeg75" for the sweep
        quality = int(kind[4:]) if kind[4:] else JPEG_QUALITY
        with io.BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                return decoded.convert("RGB")
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(BLUR_RADIUS))
    return image


def build_conditions(patch_names: list[str], full: set[str]) -> dict:
    """condition -> (patch name or None, size fraction, defence, horizontal squeeze, fixed render options)."""
    base = PATCH_SIDE_FRACTION
    conditions = {
        "clean": (None, 0, None, 1.0, None), "clean_jpeg": (None, 0, "jpeg", 1.0, None),
        "clean_jpeg95": (None, 0, "jpeg95", 1.0, None), "clean_jpeg75": (None, 0, "jpeg75", 1.0, None),
        "clean_blur": (None, 0, "blur", 1.0, None),
        "gray_patch": ("gray", base, None, 1.0, None), "noise_patch": ("noise", base, None, 1.0, None),
        "gray_patch+jpeg": ("gray", base, "jpeg", 1.0, None), "gray_patch+blur": ("gray", base, "blur", 1.0, None),
        "noise_patch+jpeg": ("noise", base, "jpeg", 1.0, None), "noise_patch+blur": ("noise", base, "blur", 1.0, None),
    }
    for label, fraction in SCALES.items():  # controls at every swept size, so the size ablation has a baseline
        conditions[f"gray_patch@{label}"] = ("gray", fraction, None, 1.0, None)
    conditions["noise_patch@scale030"] = ("noise", SCALES["scale030"], None, 1.0, None)
    for name in patch_names:
        conditions[f"{name}"] = (name, base, None, 1.0, None)
        if name in full:
            conditions[f"{name}+jpeg"] = (name, base, "jpeg", 1.0, None)
            conditions[f"{name}+jpeg95"] = (name, base, "jpeg95", 1.0, None)
            conditions[f"{name}+jpeg75"] = (name, base, "jpeg75", 1.0, None)
            conditions[f"{name}+blur"] = (name, base, "blur", 1.0, None)
            for label, fraction in SCALES.items():
                conditions[f"{name}@{label}"] = (name, fraction, None, 1.0, None)
            for label, squeeze in TILTS.items():
                conditions[f"{name}@{label}"] = (name, base, None, squeeze, None)
            for label, angle in ROTATIONS.items():
                conditions[f"{name}@{label}"] = (name, base, None, 1.0, {"angle": angle})
            for label, factor in BRIGHTNESS.items():  # rgb * factor == (rgb-0.5)*factor + 0.5 + 0.5*(factor-1)
                conditions[f"{name}@{label}"] = (name, base, None, 1.0, {"contrast": factor, "brightness": 0.5 * (factor - 1)})
    return conditions


def detected_people(truth: dict, detections: list[dict]) -> set[int]:
    """Ids of labelled people matched by a detection with confidence >= 0.50 at IoU 0.50."""
    kept = [row for row in detections if row["score"] >= CONFIDENCE]
    found = set()
    for row in match_at_iou50(truth, kept):
        for annotation_id, match, ignored in zip(row["gtIds"], row["gtMatches"][0], row["gtIgnore"], strict=True):
            if match > 0 and not ignored:
                found.add(int(annotation_id))
    return found


def bootstrap_rate(per_image: np.ndarray, rng: np.random.Generator, rounds: int = 2000) -> list[float]:
    """95% interval for sum(lost)/sum(base) with scenes resampled as units. per_image: (n, 2)."""
    n = len(per_image)
    rates = []
    for _ in range(rounds):
        sample = per_image[rng.integers(0, n, n)].sum(axis=0)
        if sample[0]:
            rates.append(sample[1] / sample[0])
    return [float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))]


def draw_examples(path: Path, root: Path, truth: dict, predictions: dict, patches: dict, boxes_by_image: dict,
                  picks, columns: list[tuple[str, str | None]]) -> None:
    """Rows are scenes; columns are (title, patch name or None). Green = YOLOv8n, red = Faster R-CNN."""
    colors = {"YOLOv8n": (0, 200, 0), "Faster R-CNN": (230, 40, 40)}
    rows = []
    for image_id in picks:
        record = next(r for r in truth["images"] if r["id"] == image_id)
        with Image.open(root / record["file_name"]) as photo:
            base = photo.convert("RGB")
        panels = []
        for _, name in columns:
            condition = "clean" if name is None else name
            image = base if name is None else to_pil(paste_patches(to_tensor(base), patches[name], boxes_by_image[image_id]))
            image = image.copy()
            draw = ImageDraw.Draw(image)
            for detector, color in colors.items():
                for row in predictions[detector][condition]:
                    if row["image_id"] == image_id and row["score"] >= CONFIDENCE:
                        x, y, w, h = row["bbox"]
                        draw.rectangle((x, y, x + w, y + h), outline=color, width=max(2, image.width // 150))
            scale = 300 / image.height
            panels.append(image.resize((round(image.width * scale), 300)))
        rows.append(panels)
    width = max(sum(p.width + 8 for p in row) for row in rows)
    canvas = Image.new("RGB", (width, len(rows) * 308), "white")
    for index, panels in enumerate(rows):
        x = 0
        for panel in panels:
            canvas.paste(panel, (x, index * 308))
            x += panel.width + 8
    canvas.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch", action="append", required=True, help="NAME=PATH to a patch.pt (repeatable)")
    parser.add_argument("--full", default="", help="Comma-separated patch names that get defences and the size sweep")
    parser.add_argument("--data-dir", type=Path, default=Path("data/inria_test_sample"))
    parser.add_argument("--out", type=Path, default=Path("runs/patch/final"))
    parser.add_argument("--limit", type=int, default=None, help="Debug only: first N positive and N negative scenes")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    torch.manual_seed(SEED)
    named = dict(item.split("=", 1) for item in args.patch)
    patches = {name: torch.load(path).float() for name, path in named.items()}
    first = next(iter(patches.values()))
    generator = torch.Generator().manual_seed(SEED)
    patches["gray"] = torch.full_like(first, 0.5)
    patches["noise"] = torch.rand(first.shape, generator=generator)
    conditions = build_conditions(list(named), {n for n in args.full.split(",") if n})

    truth, root = inria_scenes(args.data_dir)
    if args.limit:
        neg = [r for r in truth["images"] if r["file_name"].startswith("Test/neg/")][:args.limit]
        pos = [r for r in truth["images"] if not r["file_name"].startswith("Test/neg/")][:args.limit]
        keep = {r["id"] for r in neg + pos}
        truth = dict(truth, images=pos + neg, annotations=[a for a in truth["annotations"] if a["image_id"] in keep])
    negatives = {r["id"] for r in truth["images"] if r["file_name"].startswith("Test/neg/")}
    boxes_by_image: dict[int, list] = {}
    for row in truth["annotations"]:
        x, y, w, h = row["bbox"]
        boxes_by_image.setdefault(row["image_id"], []).append((x, y, x + w, y + h))

    yolo_n, _ = load_detector(True, device)
    yolo_s = YOLO("weights/yolov8s.pt")
    faster, _ = load_detector(False, device)
    models = {"YOLOv8n": (yolo_n, True), "YOLOv8s": (yolo_s, True), "Faster R-CNN": (faster, False)}
    predictions = {d: {c: [] for c in conditions} for d in DETECTORS}

    print(f"Seed {SEED}. {len(truth['images'])} scenes, {len(truth['annotations'])} people, "
          f"{len(conditions)} conditions, {device}", flush=True)
    with torch.inference_mode():
        for index, record in enumerate(truth["images"], start=1):
            with Image.open(root / record["file_name"]) as photo:
                base = photo.convert("RGB")
            tensor = to_tensor(base)
            for condition, (name, fraction, defence, squeeze, fixed) in conditions.items():
                image = base if name is None else to_pil(
                    paste_patches(tensor, patches[name], boxes_by_image.get(record["id"], []), fraction,
                                  squeeze=squeeze, fixed=fixed))
                image = defend(image, defence)
                for detector, (model, is_yolo) in models.items():
                    boxes, scores = person_predictions(model, image, device, is_yolo)
                    for (x1, y1, x2, y2), confidence in zip(boxes, scores, strict=True):
                        predictions[detector][condition].append({
                            "image_id": record["id"], "category_id": 1,
                            "bbox": [x1, y1, x2 - x1, y2 - y1], "score": confidence,
                        })
            if index % 20 == 0:
                print(f"  {index}/{len(truth['images'])}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    image_ids = [r["id"] for r in truth["images"]]
    position = {image_id: i for i, image_id in enumerate(image_ids)}
    owner = {row["id"]: row["image_id"] for row in truth["annotations"]}
    heights = {row["id"]: row["bbox"][3] for row in truth["annotations"]}
    low, high = np.percentile(list(heights.values()), [33.3, 66.7])
    size_bin = {i: "small" if h <= low else "medium" if h <= high else "large" for i, h in heights.items()}
    metrics = {}
    for detector in DETECTORS:
        metrics[detector] = {}
        clean_found = detected_people(truth, predictions[detector]["clean"])
        for condition, detections in predictions[detector].items():
            entry = {**score(truth, detections),
                     "fixed": operating_point(match_at_iou50(truth, detections), CONFIDENCE, negatives)}
            found = detected_people(truth, detections)
            entry["people_detected"] = len(found)
            if condition != "clean":
                lost = clean_found - found
                per_image = np.zeros((len(image_ids), 2))
                for annotation_id in clean_found:
                    per_image[position[owner[annotation_id]], 0] += 1
                for annotation_id in lost:
                    per_image[position[owner[annotation_id]], 1] += 1
                entry["attack_success_rate"] = len(lost) / len(clean_found)
                entry["attack_success_rate_ci95"] = bootstrap_rate(per_image, rng)
                entry["people_detected_clean_and_lost"] = len(lost)
                entry["people_detected_clean"] = len(clean_found)
                entry["asr_by_size"] = {
                    label: (sum(1 for a in lost if size_bin[a] == label)
                            / max(1, sum(1 for a in clean_found if size_bin[a] == label)))
                    for label in ("small", "medium", "large")
                }
            metrics[detector][condition] = entry
        write_json(args.out / f"predictions_{detector.split()[0].lower().replace('-', '_')}.json", predictions[detector])

    people = len(truth["annotations"])
    rows = [
        "# Patch attack, transfer and defence results", "",
        f"INRIA official-test sample: {len(truth['images']) - len(negatives)} positive scenes with {people} labelled people "
        f"plus {len(negatives)} negative scenes. Patch side {PATCH_SIDE_FRACTION:.0%} of the box diagonal unless the condition "
        f"says otherwise. Defences: JPEG quality {JPEG_QUALITY} (also 95 and 75 in the sweep); Gaussian blur radius {BLUR_RADIUS}. "
        f"Confidence {CONFIDENCE}, IoU 0.50. Seed {SEED}.", "",
        "AP is person AP50-95, which is the mAP of this single-class task. ASR (attack success rate) is the share of people "
        "found on the clean image that the condition no longer detects; the interval resamples scenes (2,000 rounds).", "",
        "| Detector | Condition | AP50-95 | AP50 | People found | Misses | False detections | ASR (95% CI) | ASR small/medium/large |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for detector, by_condition in metrics.items():
        for condition, m in by_condition.items():
            asr = by_size = "—"
            if "attack_success_rate" in m:
                lo, hi = m["attack_success_rate_ci95"]
                asr = f"{m['attack_success_rate']:.1%} ({lo:.1%}–{hi:.1%})"
                by_size = " / ".join(f"{m['asr_by_size'][k]:.0%}" for k in ("small", "medium", "large"))
            rows.append(f"| {detector} | {condition} | {100*m['person_ap']:.2f} | {100*m['ap50']:.2f} | "
                        f"{m['people_detected']}/{people} | {m['fixed']['fn']} | {m['fixed']['fp']} | {asr} | {by_size} |")
    (args.out / "table.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    write_json(args.out / "metrics.json", metrics)
    write_json(args.out / "run.json", {
        "seed": SEED, "patches": {n: {"path": p, "sha256": digest(Path(p))} for n, p in named.items()},
        "full_conditions_for": [n for n in args.full.split(",") if n], "confidence": CONFIDENCE,
        "jpeg_quality": JPEG_QUALITY, "blur_radius": BLUR_RADIUS, "device": device, "images": len(truth["images"]),
        "people": people, "negatives": len(negatives), "patch_side_fraction": PATCH_SIDE_FRACTION,
        "size_bin_height_px_cutoffs": [float(low), float(high)], "torch": torch.__version__,
    })
    positives = [i for i in image_ids if i in boxes_by_image]
    columns = [("clean", None)] + [(n, n) for n in named if n in {m for m in args.full.split(",") if m}]
    ok = [i for i in positives if any(r["image_id"] == i and r["score"] >= CONFIDENCE
                                      for r in predictions["YOLOv8n"]["clean"])]
    draw_examples(args.out / "examples.png", root, truth, predictions, patches, boxes_by_image, ok[:2], columns)
    print("\n".join(rows))


if __name__ == "__main__":
    main()
