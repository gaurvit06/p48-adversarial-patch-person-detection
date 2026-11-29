"""Create fixed, auditable train/validation image manifests."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from p48_patch.data.audit import image_files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=48)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between 0 and 1")
    files = image_files(args.root / "Train" / "pos")
    if len(files) < 2:
        parser.error("Expected at least two full-scene images in Train/pos")
    relpaths = sorted(p.relative_to(args.root).as_posix() for p in files)
    rng = random.Random(args.seed)
    rng.shuffle(relpaths)
    n_val = min(len(relpaths) - 1, max(1, round(len(relpaths) * args.validation_fraction)))
    payload = {
        "dataset": "INRIA Person",
        "official_split": "train",
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "train_images": sorted(relpaths[n_val:]),
        "validation_images": sorted(relpaths[:n_val]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(payload['train_images'])} train and {len(payload['validation_images'])} validation image paths to {args.output}")


if __name__ == "__main__":
    main()
