"""Optimise a digital patch that lowers YOLOv8n person confidence (white-box, INRIA train scenes).

The patch is pasted on every labelled person in the INRIA training positives, rotated, scaled,
re-lit and noised at random, and optimised with Adam against the largest person confidence in the
image plus a total-variation smoothness term (Thys et al., 2019). The validation split picks the
best epoch. The official INRIA test scenes are never touched here.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from p48_patch.benchmark import load_detector, write_json
from p48_patch.patch import (
    PATCH_SIDE_FRACTION, letterbox, paste_patches, to_pil, total_variation, yolo_person_scores,
)

SEED = 48
SIZE = 640


def load_split(root: Path, split: str, limit: int | None):
    """Letterboxed uint8 scenes and person boxes (x1,y1,x2,y2 in letterbox pixels)."""
    scenes = []
    paths = sorted(p for p in (root / "images" / split).glob("pos_*") if p.suffix.lower() in {".png", ".jpg"})
    for path in paths[:limit]:
        label = root / "labels" / split / f"{path.stem}.txt"
        rows = [list(map(float, line.split())) for line in label.read_text().splitlines() if line.strip()]
        if not rows:
            continue
        with Image.open(path) as photo:
            width, height = photo.size
            tensor, ratio, dx, dy = letterbox(photo, SIZE)
        boxes = []
        for _, cx, cy, w, h in rows:
            x1, y1 = (cx - w / 2) * width * ratio + dx, (cy - h / 2) * height * ratio + dy
            x2, y2 = (cx + w / 2) * width * ratio + dx, (cy + h / 2) * height * ratio + dy
            boxes.append((x1, y1, x2, y2))
        scenes.append((tensor, boxes))
    return scenes


def batch_loss(model, scenes, patch, device, augment, mode="person", target="yolo"):
    images = torch.stack([
        paste_patches(tensor.to(device).float() / 255, patch, boxes, PATCH_SIDE_FRACTION, augment)
        for tensor, boxes in scenes
    ])
    if target == "frcnn":
        return frcnn_loss(model, images, scenes)
    raw = model(images)[0]
    scores = yolo_person_scores(raw)
    if mode == "image":  # Thys et al.: the single largest person confidence in the image
        return scores.max(dim=1).values.mean()
    # "person": the largest confidence among anchors centred inside each labelled person, averaged
    # over people, so that every person (not only the best detected one) pushes on the patch.
    per_image = []
    for index, (_, boxes) in enumerate(scenes):
        centre_x, centre_y = raw[index, 0], raw[index, 1]
        values = []
        for x1, y1, x2, y2 in boxes:
            inside = (centre_x >= x1) & (centre_x <= x2) & (centre_y >= y1) & (centre_y <= y2)
            values.append((scores[index] * inside).max())
        per_image.append(torch.stack(values).mean())
    return torch.stack(per_image).mean()


MARGIN_FLOOR = -4.0


def frcnn_loss(model, images, scenes):
    """Faster R-CNN logit-margin loss over region proposals centred inside each labelled person.

    A softmax probability near 1 has almost no gradient, so this loss uses the box classifier's
    pre-softmax person logit minus its largest competing logit (background included), taken from the
    proposals whose centre lies inside the person, floored at -4 and scaled by 1/10. Lower is better
    for the attacker. Torchvision detaches the proposals, so only the classifier and the features it
    reads receive gradient; the region proposal network is not attacked directly.
    """
    captured = {}
    pool = model.roi_heads.box_roi_pool.register_forward_hook(
        lambda module, args, output: captured.__setitem__("proposals", args[1]))
    head = model.roi_heads.box_predictor.register_forward_hook(
        lambda module, args, output: captured.__setitem__("logits", output[0]))
    try:
        model(list(images))
    finally:
        pool.remove()
        head.remove()
    logits = captured["logits"].split([len(p) for p in captured["proposals"]])
    per_image = []
    for proposals, class_logits, (_, boxes) in zip(captured["proposals"], logits, scenes):
        person = class_logits[:, 1]
        others = torch.cat([class_logits[:, :1], class_logits[:, 2:]], dim=1).max(dim=1).values
        margin = (person - others).clamp(min=MARGIN_FLOOR) / 10
        centre_x, centre_y = (proposals[:, 0] + proposals[:, 2]) / 2, (proposals[:, 1] + proposals[:, 3]) / 2
        values = []
        for x1, y1, x2, y2 in boxes:
            inside = (centre_x >= x1) & (centre_x <= x2) & (centre_y >= y1) & (centre_y <= y2)
            values.append(margin[inside].max() if inside.any() else margin.new_zeros(()))
        per_image.append(torch.stack(values).mean())
    return torch.stack(per_image).mean()


def evaluate(model, scenes, patch, device, batch, mode="person", target="yolo"):
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(scenes), batch):
            chunk = scenes[i:i + batch]
            total += batch_loss(model, chunk, patch, device, False, mode, target).item() * len(chunk)
    return total / len(scenes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/inria_finetune"))
    parser.add_argument("--weights", type=Path, default=Path("weights/yolov8n.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/patch/yolov8n_image_loss"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--loss", choices=("person", "image"), default="image",
                        help="YOLO detector term: image (Thys et al.) or per-person; Faster R-CNN always uses per-person")
    parser.add_argument("--target", choices=("yolo", "frcnn"), default="yolo")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--tv-weight", type=float, default=2.5)
    parser.add_argument("--limit", type=int, default=None, help="Use only the first N scenes per split (smoke test)")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"seed={args.seed} target={args.target} loss={args.loss}", flush=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if args.target == "frcnn":
        model, _ = load_detector(False, device)
        model.roi_heads.score_thresh, model.roi_heads.detections_per_img = 0.05, 100
    else:
        model = YOLO(args.weights).model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    train = load_split(args.data, "train", args.limit)
    val = load_split(args.data, "val", args.limit)
    print(f"{len(train)} training and {len(val)} validation scenes with people, on {device}", flush=True)

    patch = torch.rand(3, args.patch_size, args.patch_size, device=device).requires_grad_(True)
    optimizer = torch.optim.Adam([patch], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=6)
    gray = torch.full_like(patch, 0.5)
    baseline = {"gray_patch": evaluate(model, val, gray, device, args.batch, args.loss, args.target),
                "random_noise_patch": evaluate(model, val, patch.detach(), device, args.batch, args.loss, args.target)}
    print("Validation mean max person confidence before training:", baseline, flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    history, best, started = [], float("inf"), time.time()
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train)))
        random.shuffle(order)
        detection = smoothness = 0.0
        for i in range(0, len(order), args.batch):
            chunk = [train[j] for j in order[i:i + args.batch]]
            loss_det = batch_loss(model, chunk, patch, device, True, args.loss, args.target)
            loss_tv = total_variation(patch)
            optimizer.zero_grad(set_to_none=True)
            total = loss_det + args.tv_weight * loss_tv
            total.backward()
            optimizer.step()
            with torch.no_grad():
                patch.clamp_(0, 1)
            detection += loss_det.item() * len(chunk)
            smoothness += loss_tv.item() * len(chunk)
        val_score = evaluate(model, val, patch.detach(), device, args.batch, args.loss, args.target)
        scheduler.step(val_score)
        row = {"epoch": epoch, "train_max_confidence": detection / len(train),
               "total_variation": smoothness / len(train), "val_max_confidence": val_score,
               "lr": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - started)}
        history.append(row)
        marker = ""
        if val_score < best:
            best = val_score
            torch.save(patch.detach().cpu(), args.out / "patch.pt")
            to_pil(patch.detach()).save(args.out / "patch.png")
            marker = " *"
        print(json.dumps(row) + marker, flush=True)
        write_json(args.out / "history.json", history)

    write_json(args.out / "run.json", {
        "seed": args.seed, "target_detector": args.target, "epochs": args.epochs, "batch": args.batch, "patch_size": args.patch_size,
        "patch_side_fraction_of_box_diagonal": PATCH_SIDE_FRACTION, "lr": args.lr,
        "tv_weight": args.tv_weight, "loss": args.loss, "train_scenes": len(train), "val_scenes": len(val),
        "best_val_max_confidence": best, "baseline_val_max_confidence": baseline,
        "device": device,
        "augmentation": "rotation +-20 deg, scale 0.9-1.1, brightness +-0.1, contrast 0.8-1.2, noise 0.03, jitter +-0.1 side",
    })
    print(f"Best validation mean max person confidence: {best:.4f}")


if __name__ == "__main__":
    main()
