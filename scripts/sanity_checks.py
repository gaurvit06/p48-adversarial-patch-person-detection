"""Gate-1 sanity checks: identity control, evaluator fixture, label mapping and split disjointness.

1. Identity: compositing with no patch (empty mask) reproduces the original image exactly.
2. Evaluator: ground-truth boxes used as predictions score AP 1.0 and F1 1.0 on the test sample.
3. Labels: YOLOv8 class 0 and torchvision label 1 are both 'person' and map to COCO category 1.
4. Splits: no image (by SHA-256) is shared between the test sample and the train/validation split.
"""

import argparse
import hashlib
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from ultralytics import YOLO

from p48_patch.benchmark import FASTER_WEIGHTS, score
from p48_patch.data.scenes import inria_scenes
from p48_patch.patch import paste_patches, to_pil
from verify_openimages import match_at_iou50, operating_point


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, default=Path("data/inria_test_sample"))
    parser.add_argument("--train-dir", type=Path, default=Path("data/inria_finetune"))
    parser.add_argument("--out", type=Path, default=Path("runs/patch/final/sanity.txt"))
    args = parser.parse_args()
    lines, failures = [], []

    def record(name: str, ok: bool, detail: str) -> None:
        lines.append(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
        if not ok:
            failures.append(name)

    truth, root = inria_scenes(args.test_dir)
    patch = torch.rand(3, 128, 128)
    identical = 0
    sample = truth["images"][:20]
    for record_ in sample:
        with Image.open(root / record_["file_name"]) as photo:
            image = photo.convert("RGB")
        tensor = to_tensor(image)
        same_roundtrip = list(to_pil(tensor).getdata()) == list(image.getdata())
        same_empty = torch.equal(paste_patches(tensor, patch, []), tensor)
        identical += int(same_roundtrip and same_empty)
    record("identity control (empty mask)", identical == len(sample), f"{identical}/{len(sample)} images reproduced exactly")

    perfect = [{"image_id": a["image_id"], "category_id": 1, "bbox": a["bbox"], "score": 1.0} for a in truth["annotations"]]
    ap = score(truth, perfect)
    fixed = operating_point(match_at_iou50(truth, perfect), 0.5, set())
    record("evaluator fixture (GT boxes as predictions)", ap["person_ap"] > 0.999 and fixed["f1"] > 0.999,
           f"AP50-95 {ap['person_ap']:.3f}, AP50 {ap['ap50']:.3f}, F1 {fixed['f1']:.3f}, FP {fixed['fp']}, FN {fixed['fn']}")

    yolo_name = YOLO("weights/yolov8n.pt").names[0]
    frcnn_name = FASTER_WEIGHTS.meta["categories"][1]
    record("label mapping", yolo_name == "person" and frcnn_name == "person",
           f"YOLOv8 class 0 = '{yolo_name}', torchvision label 1 = '{frcnn_name}', both written as COCO category 1")

    if (args.train_dir / "images").is_dir():
        test_hashes = {sha(p) for p in (args.test_dir / "Test").rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
        split = {role: {sha(p) for p in (args.train_dir / "images" / role).iterdir() if p.suffix.lower() in {".png", ".jpg"}}
                 for role in ("train", "val")}
        overlap = (test_hashes & split["train"]) | (test_hashes & split["val"]) | (split["train"] & split["val"])
        record("split disjointness (by SHA-256)", not overlap,
               f"test {len(test_hashes)}, train {len(split['train'])}, val {len(split['val'])} images; shared: {len(overlap)}")
    else:
        lines.append("SKIP  split disjointness: training data not present (eval-only run)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if failures:
        raise SystemExit(f"Sanity checks failed: {failures}")


if __name__ == "__main__":
    main()
