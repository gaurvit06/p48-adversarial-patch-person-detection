"""Select a stronger YOLOv8 configuration on development images, then score it on a fresh holdout."""

import argparse
import gc
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from bootstrap_yolo import f1
from p48_patch.benchmark import collect, digest, person_predictions, score, write_json
from p48_patch.data.openimages import prepare
from verify_openimages import compact_manifest, match_at_iou50, operating_point, read_json

BASELINE = ("yolov8m", 640)
CANDIDATES = (BASELINE, ("yolov8m", 800), ("yolov8m", 960), ("yolov8l", 640), ("yolov8l", 800), ("yolov8x", 640))
CONDITIONS = ("clean", "occluded")
RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0"
CHECKPOINT_SIZES = {"yolov8m": 52136884, "yolov8l": 87792836, "yolov8x": 136890692}
PINNED_HASHES = {
    "yolov8m": "5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5",
    "yolov8l": "64c9115303f6a25575f82200d1b22ec409fa6bd7d08d0313884fc20d919478cd",
    "yolov8x": "3df4ada6b4dad6d657868f2fdf7faecfb34dcfccf3a25c4b82079064718524c8",
}
FIXED_CUTOFF = 0.50
CONDITIONS_SEED = 49


def key(config: tuple[str, int]) -> str:
    return f"{config[0]}_{config[1]}"


def title(config: tuple[str, int]) -> str:
    return f"YOLOv8{config[0][-1]} at {config[1]}"


def checkpoint(name: str) -> Path:
    path = Path("weights") / f"{name}.pt"
    path.parent.mkdir(exist_ok=True)
    expected = PINNED_HASHES.get(name)
    if not path.is_file():
        temporary = path.with_suffix(".part")
        torch.hub.download_url_to_file(f"{RELEASE}/{path.name}", temporary, hash_prefix=expected)
        if temporary.stat().st_size != CHECKPOINT_SIZES[name]:
            raise ValueError(f"Unexpected release asset length for {name}")
        temporary.replace(path)
    if path.stat().st_size != CHECKPOINT_SIZES[name] or (expected and digest(path) != expected):
        raise ValueError(f"Checkpoint differs from the recorded release asset: {path}")
    return path


def infer(config, truth, images, folder, device) -> tuple[dict, dict]:
    folder.mkdir(parents=True, exist_ok=True)
    prediction_path = folder / f"{key(config)}.json"
    metadata_path = folder / f"{key(config)}_run.json"
    weight_path = checkpoint(config[0])
    specification = {
        "ground_truth_sha256": digest(folder / "ground_truth.json"),
        "weight_sha256": digest(weight_path), "config": list(config),
        "device": device, "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
        "occlusion_seed": CONDITIONS_SEED,
    }
    if prediction_path.is_file() and metadata_path.is_file():
        cached = read_json(metadata_path)
        if all(cached.get(name) == value for name, value in specification.items()):
            return read_json(prediction_path), cached

    print(f"{folder.name}: {title(config)} on {device}", flush=True)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    with Image.open(images / truth["images"][0]["file_name"]) as photo:
        reference = photo.convert("RGB")
    model = YOLO(weight_path)
    with torch.inference_mode():
        for _ in range(2):
            person_predictions(model, reference, device, True, config[1])
    times = {condition: [] for condition in CONDITIONS}
    predictions = collect(
        model, truth, images, device, CONDITIONS_SEED, True, CONDITIONS,
        image_size=config[1], inference_times=times,
    )
    memory = torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else None
    del model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    specification.update({
        "median_ms": {name: float(np.median(values) * 1000) for name, values in times.items()},
        "peak_cuda_allocated_mib": memory,
    })
    write_json(prediction_path, predictions)
    write_json(metadata_path, specification)
    return predictions, specification


def remap(truth: dict, predictions: dict):
    compact, ids = compact_manifest(truth)
    return compact, {
        condition: [dict(row, image_id=ids[row["image_id"]]) for row in predictions[condition]]
        for condition in CONDITIONS
    }


def assess(truth: dict, predictions: dict, cutoff: float | None = None):
    compact, mapped = remap(truth, predictions)
    negatives = {row["id"] for row in compact["images"] if row["verified_negative"]}
    matches = {condition: match_at_iou50(compact, rows) for condition, rows in mapped.items()}
    if cutoff is None:
        def objective(value):
            quality = np.mean([operating_point(rows, value, negatives)["f1"] for rows in matches.values()])
            return float(quality), -abs(value - FIXED_CUTOFF)
        cutoff = max((step / 20 for step in range(1, 20)), key=objective)
    metrics = {}
    for condition, rows in mapped.items():
        fixed = operating_point(matches[condition], FIXED_CUTOFF, negatives)
        if fixed["tp"] + fixed["fn"] != len(compact["annotations"]):
            raise ValueError(f"Incomplete person coverage in {condition}")
        metrics[condition] = {
            **score(compact, rows), "fixed": fixed,
            "tuned": operating_point(matches[condition], cutoff, negatives),
        }
    return cutoff, metrics, matches


def intervals(truth: dict, before: dict, after: dict, cutoffs: tuple[float, float]):
    n = len(truth["images"])
    class_split = np.array([row["verified_negative"] for row in truth["images"]])
    rng = np.random.default_rng(50)
    groups = [np.flatnonzero(mask) for mask in (class_split, ~class_split)]
    draws = np.concatenate([rng.choice(group, size=(5000, len(group)), replace=True) for group in groups], axis=1)
    # COCOeval receives sequential compact IDs. Convert matched rows to sample positions.
    def by_image(matches, cutoff):
        values = np.zeros((n, 3), dtype=int)
        for row in matches:
            if not 1 <= row["image_id"] <= n:
                raise ValueError("An evaluation row is outside the compact image index")
            current = operating_point([row], cutoff, set())
            values[row["image_id"] - 1] = [current[field] for field in ("tp", "fp", "fn")]
        return f1(values[draws].sum(axis=1))
    output = {}
    for condition in CONDITIONS:
        output[condition] = {}
        for name, pair in (("fixed", (FIXED_CUTOFF, FIXED_CUTOFF)), ("tuned", cutoffs)):
            differences = by_image(after[condition], pair[1]) - by_image(before[condition], pair[0])
            output[condition][name] = np.quantile(differences, [0.025, 0.975]).tolist()
    return output


def write_report(path, trial, final, decision, counts):
    winner = tuple(decision["winner"])
    lines = [
        "# Detector improvement and independent check", "",
        "The previous 160-image sample served as development data. Selection used the equal-weight mean of clean "
        "and ordinary-occlusion person AP50–95. Each confidence cutoff was chosen on development data to maximize "
        "the mean of clean and occluded F1. Both were frozen before measuring the fresh holdout.", "",
        "| Development configuration | Clean AP | Occluded AP | Mean AP | Locked cutoff | Clean inference ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for config in CANDIDATES:
        row = trial[key(config)]
        metrics = row["metrics"]
        lines.append(
            f"| {title(config)} | {100 * metrics['clean']['person_ap']:.2f} | "
            f"{100 * metrics['occluded']['person_ap']:.2f} | {100 * row['selection_ap']:.2f} | "
            f"{row['cutoff']:.2f} | {row['runtime']['median_ms']['clean']:.1f} |"
        )
    lines.extend([
        "", f"Selected {title(winner)}. The fresh holdout has {counts['images']} scenes, "
        f"including {counts['negatives']} verified negative scenes and {counts['people']} individually boxed people.",
        f"Inference ran on {decision['device']}. CUDA VRAM is only reported when CUDA inference was used.", "",
        "| Holdout configuration | Condition | AP50–95 | Small-person AP | F1 at 0.50 | False detections at 0.50 | Misses at 0.50 | Tuned cutoff | Tuned F1 | Tuned false detections | Tuned misses | Clean or occluded median ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for config in dict.fromkeys((BASELINE, winner)):
        row = final[key(config)]
        for condition, result in row["metrics"].items():
            fixed, tuned = result["fixed"], result["tuned"]
            small = f"{100*result['ap_small']:.2f}" if result['ap_small'] is not None else "—"
            lines.append(
                f"| {title(config)} | {condition} | {100*result['person_ap']:.2f} | {small} | {fixed['f1']:.1%} | "
                f"{fixed['fp']} | {fixed['fn']} | {row['cutoff']:.2f} | {tuned['f1']:.1%} | {tuned['fp']} | "
                f"{tuned['fn']} | {row['runtime']['median_ms'][condition]:.1f} |"
            )
    lines.extend([
        "", "Intervals in metrics.json use 5,000 paired scene resamples with the positive and negative counts fixed. "
        "Scores characterize this sample and these conditions. Exact duplicates and known Flickr matches were "
        "screened against both prior Open Images samples and the COCO baseline sample.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/yolo_upgrade"))
    args = parser.parse_args()
    out = args.out
    dev = Path("runs/yolo_scaling")
    earlier = Path("runs/openimages/ground_truth.json")
    root = Path("data/openimages")
    images = root / "validation"
    trial_folder, final_folder = out / "development", out / "holdout"
    for folder in (trial_folder, final_folder):
        folder.mkdir(parents=True, exist_ok=True)
    development = read_json(dev / "ground_truth.json")
    write_json(trial_folder / "ground_truth.json", development)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    torch.manual_seed(50)
    torch.backends.cudnn.benchmark = False
    trial = {}
    prior_run = read_json(dev / "run.json")
    prior_metrics = read_json(dev / "metrics.json")
    for config in CANDIDATES:
        if (config == BASELINE and device == prior_run["device"] and torch.__version__ == prior_run["torch"]
                and torch.get_num_threads() == prior_run["threads"]
                and digest(dev / "ground_truth.json") == prior_run["ground_truth_sha256"]):
            predictions = read_json(dev / f"{key(config)}.json")
            runtime = {
                "median_ms": {condition: prior_metrics[title(config)][condition]["median_ms"] for condition in CONDITIONS},
                "weight_sha256": prior_run["configurations"][title(config)]["sha256"],
            }
        else:
            predictions, runtime = infer(config, development, images, trial_folder, device)
        cutoff, metrics, _ = assess(development, predictions)
        selection = float(np.mean([value["person_ap"] for value in metrics.values()]))
        trial[key(config)] = {"cutoff": cutoff, "selection_ap": selection, "metrics": metrics, "runtime": runtime}
        write_json(out / "development.json", trial)
        print(f"{title(config)} development mean AP: {100 * selection:.2f}, cutoff {cutoff:.2f}", flush=True)

    winner = max(CANDIDATES, key=lambda config: trial[key(config)]["selection_ap"])
    decision = {"winner": list(winner), "baseline": list(BASELINE), "selection": "Mean clean and occluded AP50–95",
                "device": device, "dev_manifest_sha256": digest(trial_folder / "ground_truth.json"),
                "cutoffs": {key(config): trial[key(config)]["cutoff"] for config in (BASELINE, winner)}}
    write_json(out / "locked_selection.json", decision)
    print(f"Locked {title(winner)}. Starting the holdout comparison.", flush=True)

    cache = root / "upgrade_holdout.json"
    if cache.is_file():
        holdout = read_json(cache)
    else:
        holdout, images = prepare(
            root, Path("runs/coco/ground_truth.json"), Path("data/coco/val2017"), seed=50,
            previous_openimages=earlier, extra_openimages=(dev / "ground_truth.json",),
        )
        write_json(cache, holdout)
    prior_keys = {row["openimages_id"] for manifest in (development, read_json(earlier)) for row in manifest["images"]}
    held_keys = {row["openimages_id"] for row in holdout["images"]}
    negative_count = sum(row["verified_negative"] for row in holdout["images"])
    if held_keys & prior_keys or len(held_keys) != 160 or negative_count != 70 or holdout["info"]["seed"] != 50:
        raise ValueError("Expected a third disjoint holdout with seed 50 and 70 verified negatives")
    write_json(final_folder / "ground_truth.json", holdout)
    final, matches = {}, {}
    for config in dict.fromkeys((BASELINE, winner)):
        predictions, runtime = infer(config, holdout, images, final_folder, device)
        cutoff, metrics, matched = assess(holdout, predictions, trial[key(config)]["cutoff"])
        final[key(config)] = {"cutoff": cutoff, "metrics": metrics, "runtime": runtime}
        matches[key(config)] = matched
        write_json(final_folder / "metrics.json", final)
    bootstrap = intervals(holdout, matches[key(BASELINE)], matches[key(winner)],
                          (trial[key(BASELINE)]["cutoff"], trial[key(winner)]["cutoff"]))
    write_json(out / "metrics.json", {"development": trial, "holdout": final, "paired_f1_intervals": bootstrap})
    write_report(out / "table.md", trial, final, decision, {
        "images": len(held_keys), "people": len(holdout["annotations"]), "negatives": negative_count,
    })
    print((out / "table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
