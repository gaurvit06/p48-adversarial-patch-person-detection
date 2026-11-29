"""Fill the README results section from results/final/metrics.json (run after run_all.sh)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = json.loads((ROOT / "results/final/metrics.json").read_text(encoding="utf-8"))
RUN = json.loads((ROOT / "results/final/run.json").read_text(encoding="utf-8"))


def ap(d, c):
    return f"{100 * M[d][c]['person_ap']:.1f}"


def asr(d, c):
    m = M[d][c]
    lo, hi = m["attack_success_rate_ci95"]
    return f"{100 * m['attack_success_rate']:.1f} ({100 * lo:.0f}–{100 * hi:.0f})"


lines = [
    f"Test: {RUN['images']} INRIA test scenes, {RUN['people']} labelled people, seed {RUN['seed']}, confidence 0.50, IoU 0.50. "
    "mAP = COCO AP50–95 of the single class *person*. Patch = 20% of the person-box diagonal. "
    "Defences (JPEG q50, Gaussian blur r=1.5) are non-adaptive. Full table: [`results/final/table.md`](results/final/table.md).",
    "",
    "**mAP (%) clean / attacked / defended**", "",
    "| Target detector | Patch (type) | Clean | Gray square | Attacked | Attacked + JPEG | Attacked + blur |",
    "|---|---|---:|---:|---:|---:|---:|",
]
for det, patch, label in [("YOLOv8n", "yolo_s48", "YOLOv8n-trained (white-box)"),
                          ("Faster R-CNN", "frcnn_s48", "Faster R-CNN-trained (white-box)"),
                          ("Faster R-CNN", "yolo_s48", "YOLOv8n-trained (transfer)"),
                          ("YOLOv8n", "frcnn_s48", "Faster R-CNN-trained (transfer)"),
                          ("YOLOv8s", "yolo_s48", "YOLOv8n-trained (transfer)")]:
    lines.append(f"| {det} | {label} | {ap(det, 'clean')} | {ap(det, 'gray_patch')} | {ap(det, patch)} | "
                 f"{ap(det, patch + '+jpeg')} | {ap(det, patch + '+blur')} |")
lines += ["", "**Patch transferability: attack success rate % (95% scene-bootstrap interval)**", "",
          "| Patch \\ target | YOLOv8n | YOLOv8s | Faster R-CNN |", "|---|---:|---:|---:|"]
for name, label in [("yolo_s48", "YOLOv8n-trained, seed 48"), ("yolo_s1", "YOLOv8n-trained, seed 1"),
                    ("yolo_s2", "YOLOv8n-trained, seed 2"), ("yolo_person", "YOLOv8n-trained, per-person loss"),
                    ("frcnn_s48", "Faster R-CNN-trained, seed 48")]:
    lines.append(f"| {label} | " + " | ".join(asr(d, name) for d in ("YOLOv8n", "YOLOv8s", "Faster R-CNN")) + " |")
for name, label in [("gray_patch", "Gray square (control)"), ("noise_patch", "Noise square (control)")]:
    lines.append(f"| {label} | " + " | ".join(asr(d, name) for d in ("YOLOv8n", "YOLOv8s", "Faster R-CNN")) + " |")
lines += ["", "**Ablation (attack success rate %, by patch side as % of box diagonal; trained at 20%)**", "",
          "| Patch | Target | 10% | 15% | 20% | 30% | +JPEG | +blur | tilt 30° | tilt 60° |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]


def pct(d, c):
    return f"{100 * M[d][c]['attack_success_rate']:.1f}"


for patch, short in (("yolo_s48", "YOLO"), ("frcnn_s48", "F-RCNN")):
    for det in ("YOLOv8n", "YOLOv8s", "Faster R-CNN"):
        keys = [patch + "@scale010", patch + "@scale015", patch, patch + "@scale030", patch + "+jpeg", patch + "+blur",
                patch + "@tilt30", patch + "@tilt60"]
        lines.append(f"| {short} | {det} | " + " | ".join(pct(det, k) for k in keys) + " |")
for det in ("YOLOv8n", "YOLOv8s", "Faster R-CNN"):
    keys = ["gray_patch@scale010", "gray_patch@scale015", "gray_patch", "gray_patch@scale030"]
    lines.append(f"| Gray square | {det} | " + " | ".join(pct(det, k) for k in keys) + " | – | – | – | – |")
lines += ["", "Main findings: the attack works white-box on both detectors; the Faster R-CNN-trained patch transfers strongly to "
          "YOLOv8n/s, the YOLOv8n-trained patch transfers to YOLOv8s but only weakly to Faster R-CNN; JPEG and blur do not restore mAP; "
          "the effect needs a large, untilted patch. Three YOLOv8n seeds differ by about 12 points, so small differences are noise. "
          "See the report for the failure analysis and limitations."]

readme = ROOT / "README.md"
text = readme.read_text(encoding="utf-8")
marker = "RESULTS_TABLE_PLACEHOLDER"
if marker in text:
    readme.write_text(text.replace(marker, "\n".join(lines)), encoding="utf-8")
    print("README results filled")
else:
    print("Placeholder not found; printing instead\n" + "\n".join(lines))
