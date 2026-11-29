# P48 — Adversarial Patch Attack and Defence on Person Detectors

**Author:** Gaurvit Joshi (roll 1024170145), solo submission.
**Repository:** <https://github.com/gaurvit06/p48-adversarial-patch-person-detection> (`git clone` it, then follow *Reproduce* below).

UCS532 Open Challenge, problem **P48**: *a printed patch can hide a person from a detector. Optimise a patch attack
against one detector, measure transfer to a second, and evaluate one defence.* Expected outcome: mAP clean / attacked /
defended for two detectors, a patch transferability table, and a physical-world plausibility discussion.

**Everything here is a digital experiment on stored benchmark images. Nothing was printed or photographed.**

## What this repository contains

| Path | Content |
|---|---|
| `run_all.sh` | One command that trains the patches, evaluates attack / transfer / defence, and writes `results/` |
| `src/p48_patch/patch.py` | Differentiable patch renderer (paste, rotate, scale, tilt, noise), total variation |
| `scripts/train_patch.py` | Patch optimisation against YOLOv8n or Faster R-CNN |
| `scripts/evaluate_patch.py` | Attack, transfer, defence, size / tilt ablation, per-size analysis |
| `scripts/prepare_patch_data.py` | Builds the INRIA test sample and train/validation split from the archive |
| `scripts/build_patch_report_assets.py` | Turns `results/final/metrics.json` into the report's tables, macros and figure |
| `results/` | Committed result tables, metrics, logs and patch figures (the report's numbers come from here); trained tensors are release downloads |
| `report/p48_report.tex`, `report/p48_report.pdf` | The 4–6 page CVPR-format report |
| `docs/VIVA_GUIDE.md` | File-by-file walkthrough and likely viva questions || `docs/LITERATURE_COMPARISON.md` | Published patch results read from the cited papers, kept apart from our numbers |
| `docs/` other files, other `scripts/` | A supplementary benign-degradation study done earlier (occlusion and JPEG on COCO, Open Images, INRIA); not part of the P48 results |

## Dataset and subset

- **INRIA Person** (Dalal and Triggs, CVPR 2005). Kaggle mirror used: <https://www.kaggle.com/datasets/hanxunyu828/inriaperson>
  (archive SHA-256 `b1410e741e6160f31c7957cff90681857c8a4156dea9847dbb9beb3e6f1d388b`). Its usage terms could not be verified,
  so the data are **not** redistributed here.
- **Training** (patch optimisation): 510 official-train positive scenes (1,027 labelled people). **Validation** (epoch
  selection): the remaining official-train positives. **Test**: a seed-48 sample of the official test split, 90 positive scenes
  (170 labelled people) and 70 negative scenes. Images identical (by hash) to a test image are excluded from training.
- Weights: `yolov8n.pt` (hash-pinned download), `yolov8s.pt` (Ultralytics release v8.3.0), torchvision `fasterrcnn_resnet50_fpn`
  COCO weights. None are committed.

## Trained patch downloads

The five original trained patch tensors used for the report are distributed as a
[GitHub Release download](https://github.com/gaurvit06/p48-adversarial-patch-person-detection/releases/download/patches-v1/p48-trained-patches-v1.zip)
(about 0.87 MB). No checkpoints or datasets are tracked in this repository.
The archive and individual file SHA-256 hashes are recorded in
[`results/patches/manifest.json`](results/patches/manifest.json); the individual hashes also match
the original evaluation's `results/final/run.json`. No patch pixels or measured results were changed.

`bash run_all.sh --eval-only` downloads and verifies these files automatically. To prepare them separately:

```bash
python scripts/download_patches.py
```

For offline use, download them beforehand, or copy the release ZIP to the laptop and run:

```bash
python scripts/download_patches.py --archive /path/to/p48-trained-patches-v1.zip --offline
```

Downloaded or retrained `.pt` files under `results/` stay ignored by Git. The portal submission ZIP
includes the five small original tensors, as permitted by its checkpoint size limit. Detector weights,
data and Python dependencies must also be present before an offline demo.

Maintenance note: Codex (OpenAI) added this release downloader and checkpoint exclusions in the
submission packager after the original experiments. The original report patches and results are unchanged.

## Reproduce (one command)

Requirements: Python 3.12, an NVIDIA GPU is strongly recommended (the numbers below were produced on an RTX 4050 Laptop 6 GB,
Windows 11, PyTorch 2.8.0+cu128). Install:

```bash
python -m venv .venv-cuda
.venv-cuda/Scripts/python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
.venv-cuda/Scripts/python -m pip install -r requirements.txt -e .
```

Then (Git Bash / Linux / macOS shell; use `.venv-cuda/bin/python` paths on Linux):

```bash
INRIA_ZIP=/path/to/INRIA-Person.zip bash run_all.sh     # full: about 70 min on an RTX 4050
bash run_all.sh --eval-only                             # fetch verified report patches and evaluate, about 15 min
```

`run_all.sh` prints and logs the seeds (48; extra patch seeds 1 and 2). The main table is written to
`results/final/table.md`. Runtime: see the logs in `results/patches/*/train.log` (about 8 min per YOLOv8n patch, about 25 min for
the Faster R-CNN patch) and `results/final/eval.log`. CUDA kernels are not bit-deterministic, so a re-run can differ slightly
from the committed numbers; the committed `results/` are the source of every number in the report.

## Results

Test: 160 INRIA test scenes, 170 labelled people, seed 48, confidence 0.50, IoU 0.50. mAP = COCO AP50–95 of the single class *person*. Patch = 20% of the person-box diagonal. Defences (JPEG q50, Gaussian blur r=1.5) are non-adaptive. Full table: [`results/final/table.md`](results/final/table.md).

**mAP (%) clean / attacked / defended**

| Target detector | Patch (type) | Clean | Gray square | Attacked | Attacked + JPEG | Attacked + blur |
|---|---|---:|---:|---:|---:|---:|
| YOLOv8n | YOLOv8n-trained (white-box) | 67.8 | 66.2 | 15.6 | 14.6 | 15.7 |
| Faster R-CNN | Faster R-CNN-trained (white-box) | 66.3 | 60.9 | 10.0 | 10.5 | 13.2 |
| Faster R-CNN | YOLOv8n-trained (transfer) | 66.3 | 60.9 | 42.4 | 40.2 | 41.7 |
| YOLOv8n | Faster R-CNN-trained (transfer) | 67.8 | 66.2 | 16.4 | 14.3 | 19.0 |
| YOLOv8s | YOLOv8n-trained (transfer) | 67.4 | 66.3 | 33.5 | 31.8 | 36.4 |

**Patch transferability: attack success rate % (95% scene-bootstrap interval)**

| Patch \ target | YOLOv8n | YOLOv8s | Faster R-CNN |
|---|---:|---:|---:|
| YOLOv8n-trained, seed 48 | 46.4 (37–55) | 24.6 (17–33) | 7.7 (3–12) |
| YOLOv8n-trained, seed 1 | 44.6 (36–53) | 31.7 (23–41) | 10.1 (5–16) |
| YOLOv8n-trained, seed 2 | 57.2 (48–66) | 18.0 (12–24) | 5.9 (3–9) |
| YOLOv8n-trained, per-person loss | 41.6 (32–51) | 22.8 (14–32) | 7.7 (3–12) |
| Faster R-CNN-trained, seed 48 | 48.2 (39–57) | 41.3 (32–50) | 39.1 (29–48) |
| Gray square (control) | 4.2 (1–8) | 2.4 (1–5) | 0.6 (0–2) |
| Noise square (control) | 2.4 (1–5) | 1.8 (0–4) | 1.2 (0–3) |

**Ablation (attack success rate %, by patch side as % of box diagonal; trained at 20%)**

| Patch | Target | 10% | 15% | 20% | 30% | +JPEG | +blur | tilt 30° | tilt 60° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO | YOLOv8n | 4.2 | 18.7 | 46.4 | 79.5 | 56.6 | 53.0 | 33.7 | 4.8 |
| YOLO | YOLOv8s | 2.4 | 8.4 | 24.6 | 73.7 | 37.7 | 31.1 | 16.2 | 3.6 |
| YOLO | Faster R-CNN | 0.6 | 4.1 | 7.7 | 16.0 | 8.9 | 7.7 | 7.1 | 1.2 |
| F-RCNN | YOLOv8n | 3.6 | 13.3 | 48.2 | 91.0 | 56.6 | 52.4 | 34.9 | 4.2 |
| F-RCNN | YOLOv8s | 1.8 | 9.6 | 41.3 | 94.6 | 46.1 | 43.1 | 26.3 | 2.4 |
| F-RCNN | Faster R-CNN | 0.6 | 12.4 | 39.1 | 80.5 | 37.3 | 31.4 | 29.6 | 4.1 |
| Gray square | YOLOv8n | 1.8 | 2.4 | 4.2 | 33.1 | – | – | – | – |
| Gray square | YOLOv8s | 1.2 | 1.2 | 2.4 | 28.1 | – | – | – | – |
| Gray square | Faster R-CNN | 1.2 | 0.6 | 0.6 | 3.6 | – | – | – | – |

Main findings: the attack works white-box on both detectors; the Faster R-CNN-trained patch transfers strongly to YOLOv8n/s, the YOLOv8n-trained patch transfers to YOLOv8s but only weakly to Faster R-CNN; JPEG and blur do not restore mAP; the effect needs a large, untilted patch. Three YOLOv8n seeds differ by about 12 points, so small differences are noise. See the report for the failure analysis and limitations.

## Credits and reused material

- **Method:** S. Thys, W. Van Ranst, T. Goedemé, *Fooling automated surveillance cameras: adversarial patches to attack person
  detection*, CVPR Workshops 2019 (<https://arxiv.org/abs/1904.08653>; reference code <https://gitlab.com/EAVISE/adversarial-yolo>).
  **We did not copy their code**; the patch renderer, losses and evaluation here were written for this project.
- Transfer study consulted: Z. Wu et al., *Making an invisibility cloak*, ECCV 2020 (<https://arxiv.org/abs/1910.14667>).
- **YOLOv8** weights and `ultralytics` package (AGPL-3.0), <https://docs.ultralytics.com/models/yolov8/>.
- **Faster R-CNN** R50-FPN: torchvision (BSD-3), COCO-pretrained weights.
- **COCO evaluator:** `pycocotools`. **Dataset:** INRIA Person (N. Dalal, B. Triggs), via the Kaggle mirror above.
- All other references are listed in the report.

## AI declaration

Claude Code (Anthropic) wrote the patch renderer, the training and evaluation scripts, run_all.sh, the analysis, this report, the slides and the README, ran the experiments, and read the cited papers' public arXiv pages to extract statements used in Related Work. Codex (OpenAI) wrote the earlier benign-degradation benchmark code (model loading, prediction and COCO scoring in benchmark.py) that the evaluation reuses. All reported numbers come from running the repository code; the logs are in results/.
