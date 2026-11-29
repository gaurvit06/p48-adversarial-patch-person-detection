"""Stage the INRIA test sample and the disjoint train/validation split used by the patch experiments.

Needs the INRIA Person ZIP (SHA-256 recorded in scripts/reproduce_inria.py). Nothing is downloaded.
"""

import argparse
from pathlib import Path

from p48_patch.benchmark import digest
from p48_patch.data.scenes import inria_scenes
from finetune_inria import build_training_set
from reproduce_inria import stage_sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--test-dir", default=Path("data/inria_test_sample"), type=Path)
    parser.add_argument("--train-dir", default=Path("data/inria_finetune"), type=Path)
    args = parser.parse_args()
    if not (args.test_dir / "Test").is_dir():
        stage_sample(args.archive, args.test_dir)
    truth, images = inria_scenes(args.test_dir)
    if not (args.train_dir / "dataset.yaml").is_file():
        # Train and validation images identical to a test image (by hash) are excluded.
        build_training_set(args.archive, args.train_dir, {digest(images / row["file_name"]) for row in truth["images"]})
    print(f"Test sample: {len(truth['images'])} scenes, {len(truth['annotations'])} people. Train data: {args.train_dir}")


if __name__ == "__main__":
    main()
