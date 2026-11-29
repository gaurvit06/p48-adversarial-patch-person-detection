# P48 project proposal: adversarial patch attack and defence on person detectors

**Author:** Gaurvit Joshi (roll 1024170145), solo. **Course:** UCS532 Open Challenge, problem P48.
**Date written:** 29 November 2026, at submission time. The course did not collect proposals earlier, so this document was
not submitted in Week 3. Because it was written after the experiments were run, it records the plan and the expectations
taken from the literature. It is **not** a prediction made in advance and is not presented as one.

## 1. Problem (restated)

A printed patch can hide a person from an object detector. Optimise a patch attack against one detector, measure how well it
transfers to a second detector, and evaluate one defence. Expected outcome per the problem statement: mAP clean, attacked and
defended for two detectors; a patch transferability table; a physical-world plausibility discussion (print constraints,
viewing angles).

## 2. Plan

1. **Attack on YOLOv8n.** Reproduce the digital patch method of Thys et al. (2019): a 128x128 patch pasted on every person
   (side 20% of the box diagonal), optimised with Adam against the largest person confidence, with total variation and
   random rotation, scale, brightness, contrast and noise.
2. **Attack on Faster R-CNN R50-FPN.** A logit-margin loss, because the softmax probability saturates near 1.
3. **Transfer table.** Each patch tested on YOLOv8n, YOLOv8s and Faster R-CNN, against gray and random-noise squares of the same
   size and place. Three seeds for the YOLOv8n patch.
4. **Defence.** JPEG re-encoding (quality 50) and Gaussian blur (radius 1.5), applied to the whole image before detection.
5. **Ablation and failure analysis.** Patch size sweep (10/15/20/30% of the box diagonal), tilt (horizontal foreshortening
   by cos 30 and cos 60 degrees), attack success by person height.
6. **Physical plausibility.** A written discussion of print constraints, viewing angle, distance and lighting, supported by the
   size and tilt measurements. No printing or camera experiments.

## 3. Data

INRIA Person (Dalal and Triggs, 2005). Training and validation from the official train split (510 positive scenes with
1,027 labelled people for optimisation; the remaining train positives for epoch selection). Test: a seed-48 sample of the
official test split, 90 positive and 70 negative scenes (170 labelled people). Test images are excluded from training by file
hash. Subsetting is stated in the report.

## 4. Metrics

- **mAP:** COCO AP50-95 of the single class *person*.
- **Attack success rate (ASR):** share of people matched on the clean image (confidence 0.50, IoU 0.50) that a condition no
  longer matches; 95% interval from 2,000 scene resamples. ASR is not inflated by false detections, which AP is.
- Fixed seeds (48, plus patch seeds 1 and 2), printed in every log. Epoch selection on validation data only.

## 5. Expectations from the literature (stated for comparison, not as advance predictions)

1. A white-box patch should sharply lower detection (Thys et al.).
2. YOLO to Faster R-CNN transfer: poor according to Thys et al., effective according to Wu et al. (2020), so no single
   expectation.
3. Faster R-CNN to YOLO transfer: weak according to Wu et al.
4. JPEG should help against small perturbations (Dziugaite et al.), but defences can be broken by adaptive attacks
   (Athalye et al.), so non-adaptive results are an optimistic baseline for the defender.
5. Physical factors (size, angle) should limit a digital patch.

## 6. Risks and how they were handled

| Risk | Handling |
|---|---|
| Small test set (170 people) | Scene-bootstrap intervals; three patch seeds; state the limits |
| A gray square alone may hide people | Gray and noise controls of identical size and position, at every swept size |
| Test-set tuning | Epoch selection on validation only; a variant designed after seeing a test result is disclosed and not preferred |
| Weak gradients through Faster R-CNN's softmax | Logit-margin loss |
| Non-adaptive defences overstate robustness | Say so; do not claim robustness |
| Time and compute | One 6 GB GPU; about 70 minutes for the full pipeline (`run_all.sh`) |

## 7. Scope limits

Digital edits of stored images only. No printing, no camera trials, no attack adaptive to the defences, no attack on the Faster
R-CNN region proposal network (torchvision detaches proposals).

## 8. Deliverables

Report (CVPR format, 4-6 pages), public repository with `run_all.sh`, 10-slide deck, results folder.
