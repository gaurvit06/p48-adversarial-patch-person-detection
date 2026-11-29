"""Differentiable patch rendering and the YOLOv8 detection objective.

This module supports a digital replication of the person-detector patch study by Thys et al.
(2019). A square patch is pasted on each labelled person box, the patched image is passed through
a detector, and the patch pixels are optimised to lower the detector's person confidence.
Everything here is digital: no printing, perspective or lighting model is included.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PATCH_SIDE_FRACTION = 0.20  # patch side relative to the person box diagonal, as in Thys et al.
MIN_PATCH_SIDE = 8


def patch_side(box: tuple[float, float, float, float], fraction: float) -> int:
    x1, y1, x2, y2 = box
    return round(fraction * math.hypot(x2 - x1, y2 - y1))


def render_patch(patch: torch.Tensor, side: int, *, angle: float = 0.0, brightness: float = 0.0,
                 contrast: float = 1.0, noise: float = 0.0, width: int | None = None
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """Resize and optionally perturb a 3xPxP patch. Returns RGB (3,side,width) and alpha (1,side,width).

    `width` (default: side) narrows the patch horizontally to model out-of-plane tilt; it is only
    used without rotation.
    """
    width = width or side
    rgb = F.interpolate(patch[None], size=(side, width), mode="bilinear",
                        align_corners=False, antialias=side < patch.shape[-1] or width < patch.shape[-1])
    alpha = torch.ones(1, 1, side, width, device=patch.device)
    if angle:
        cos, sin = math.cos(angle), math.sin(angle)
        theta = torch.tensor([[[cos, -sin, 0.0], [sin, cos, 0.0]]], device=patch.device)
        grid = F.affine_grid(theta, (1, 4, side, side), align_corners=False)
        warped = F.grid_sample(torch.cat([rgb, alpha], 1), grid, padding_mode="zeros", align_corners=False)
        rgb, alpha = warped[:, :3], warped[:, 3:]
    rgb = (rgb - 0.5) * contrast + 0.5 + brightness
    if noise:
        rgb = rgb + noise * (torch.rand_like(rgb) * 2 - 1)
    return rgb.clamp(0, 1)[0], alpha[0]


def paste_patches(image: torch.Tensor, patch: torch.Tensor, boxes, fraction: float = PATCH_SIDE_FRACTION,
                  augment: bool = False, squeeze: float = 1.0, fixed: dict | None = None) -> torch.Tensor:
    """Paste the patch at the centre of every (x1,y1,x2,y2) box of a 3xHxW image in [0,1].

    `squeeze` < 1 narrows the patch horizontally (cosine of a tilt angle) for viewing-angle tests.
    `fixed` passes fixed render_patch options (angle, brightness, contrast) for test-time viewing conditions.
    """
    out = image.clone()
    height, width = image.shape[-2:]
    for box in boxes:
        side = patch_side(box, fraction)
        if augment:
            side = max(1, round(side * float(np.random.uniform(0.9, 1.1))))
        if side < MIN_PATCH_SIDE or side > min(height, width):
            continue
        options = {"width": max(1, round(side * squeeze))} if squeeze != 1.0 else {}
        if fixed:
            options.update(fixed)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if augment:
            options = {
                "angle": float(np.random.uniform(-math.radians(20), math.radians(20))),
                "brightness": float(np.random.uniform(-0.1, 0.1)),
                "contrast": float(np.random.uniform(0.8, 1.2)),
                "noise": 0.03,
            }
            cx += float(np.random.uniform(-0.1, 0.1)) * side
            cy += float(np.random.uniform(-0.1, 0.1)) * side
        rgb, alpha = render_patch(patch, side, **options)
        patch_width = rgb.shape[-1]
        x0 = int(min(max(round(cx - patch_width / 2), 0), width - patch_width))
        y0 = int(min(max(round(cy - side / 2), 0), height - side))
        region = out[:, y0:y0 + side, x0:x0 + patch_width].clone()  # a view would be overwritten for autograd
        out[:, y0:y0 + side, x0:x0 + patch_width] = region * (1 - alpha) + rgb * alpha
    return out


def total_variation(patch: torch.Tensor) -> torch.Tensor:
    horizontal = (patch[:, :, 1:] - patch[:, :, :-1]).abs().sum()
    vertical = (patch[:, 1:, :] - patch[:, :-1, :]).abs().sum()
    return (horizontal + vertical) / patch.numel()


def letterbox(image: Image.Image, size: int = 640) -> tuple[torch.Tensor, float, int, int]:
    """Resize with preserved aspect ratio and pad with grey 114, like the YOLOv8 predictor."""
    width, height = image.size
    ratio = min(size / width, size / height)
    new_w, new_h = round(width * ratio), round(height * ratio)
    resized = np.asarray(image.convert("RGB").resize((new_w, new_h), Image.BILINEAR))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    dx, dy = (size - new_w) // 2, (size - new_h) // 2
    canvas[dy:dy + new_h, dx:dx + new_w] = resized
    return torch.from_numpy(canvas).permute(2, 0, 1).contiguous(), ratio, dx, dy


def yolo_person_scores(raw: torch.Tensor) -> torch.Tensor:
    """Person confidence of every anchor from a YOLOv8 raw output of shape (B, 4+classes, anchors)."""
    return raw[:, 4]


def to_pil(image: torch.Tensor) -> Image.Image:
    array = (image.detach().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(array)
