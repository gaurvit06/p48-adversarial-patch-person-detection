# Viva guide (read this before Week 10)

Every team member may be asked to explain any line of code and defend any number. This guide is the map.
Read the three source files once, top to bottom, with this guide open. Then be able to answer the questions in
section 5 without looking.

## 1. The project in 60 seconds

- **Problem (P48):** a printed patch can hide a person from a detector. Optimise a patch against one detector,
  measure transfer to a second, evaluate a defence.
- **What we did:** pasted a small learned image on every person in INRIA test photos and measured how many people the
  detector stopped finding. Attack on YOLOv8n and on Faster R-CNN; each patch tested on both (transfer); also YOLOv8s.
  Defences: JPEG and blur on the whole image before detection.
- **Core idea of the attack:** a patch is just a tensor of pixels (3x128x128). Paste it on the image with a
  differentiable operation, run the detector, compute "how confident is the detector that there is a person", and
  use gradient descent on the *pixels* (not the weights) to lower it.
- **Headline findings** are in `results/final/table.md` and the report: white-box works, transfer is weaker,
  size matters a lot, tilt kills it, JPEG/blur only partly help. Learn the exact numbers from the report tables.

## 2. Data flow in one picture

INRIA train scenes (510 positives, YOLO-format boxes) -> letterbox to 640x640 -> `paste_patches` (patch on each person,
random rotation/scale/brightness/noise) -> detector forward pass -> loss -> `backward()` -> Adam updates the patch ->
repeat 80 epochs -> keep the epoch with the lowest *validation* loss -> `patch.pt`.
Evaluation: INRIA *test* sample (160 scenes) -> paste the final patch (no augmentation) -> optional defence ->
three detectors -> COCO AP + attack success rate.

## 3. File walkthrough (what to say about each)

### `src/p48_patch/patch.py`
- `patch_side(box, fraction)`: side = fraction x box diagonal. Thys uses ~20%.
- `render_patch(...)`: resizes the patch to `side` with bilinear interpolation (differentiable). If `angle` is set,
  `F.affine_grid` + `F.grid_sample` rotate it and an alpha mask hides the empty corners. Then contrast/brightness/noise.
  `width` < `side` squeezes the patch horizontally = a tilted patch (foreshortening by cos of the tilt angle).
- `paste_patches(image, patch, boxes, ...)`: for each person box, compute the centre, render the patch, and blend it into
  a *clone* of the image (`region * (1-alpha) + patch * alpha`). The `.clone()` matters: writing into a view breaks
  autograd. `augment=True` is used only in training.
- `total_variation`: sum of absolute neighbour differences / number of elements -> smooth, printable patches.
- `letterbox`: resize keeping aspect ratio, pad with grey 114 to 640x640, as YOLO does at inference.

### `scripts/train_patch.py`
- `load_split`: reads images + YOLO labels, letterboxes, converts boxes to pixel corners in letterbox space.
- `batch_loss(..., target="yolo", mode="image"|"person")`:
  - YOLO raw output is `(B, 84, 8400)`: rows 0-3 box (cx, cy, w, h), rows 4-83 class scores (sigmoid already applied).
    Person score = row 4. `mode="image"` = Thys: take the **max person score over all 8400 anchors**, average over the batch.
    `mode="person"` = per labelled person take the max over anchors whose centre lies inside that person's box.
  - `frcnn_loss`: torchvision applies softmax, and a probability of 0.99 has almost no gradient. So we hook the box
    classifier (`register_forward_hook`) to grab raw logits and the proposals, and minimise
    `person_logit - max(other logits)` for proposals centred inside each person (floored at -4, divided by 10).
    Proposals are detached inside torchvision, so only the classifier head and the image features get gradient.
- Main loop: `patch` is an `nn`-free tensor with `requires_grad=True`; `Adam([patch], lr=0.03)`; loss =
  detector loss + 2.5 x total variation; after each step `patch.clamp_(0,1)`; `ReduceLROnPlateau` halves the learning rate
  when validation stalls; the best validation epoch is saved. Model weights are frozen (`requires_grad_(False)`).
- Seeds: `--seed` seeds `random`, `numpy`, `torch`.

### `scripts/evaluate_patch.py`
- `build_conditions`: every condition is a tuple (patch name, size fraction, defence, squeeze). Controls: gray (0.5) and
  noise squares of the same geometry. Patches named in `--full` also get JPEG, blur, size sweep (10/15/30%), tilt (30/60 degrees).
- `defend`: JPEG quality 50 via an in-memory buffer; or `GaussianBlur(radius=1.5)`.
- Detectors are scored through the same `person_predictions` function (confidence floor 0.001 so AP is well defined).
- `score` (from `benchmark.py`) = COCOeval on the single person class: **mAP = AP at IoU 0.50:0.95**.
- `detected_people`: keep detections with confidence >= 0.50, match to ground truth at IoU 0.50 one-to-one, return the
  set of matched person ids.
- **Attack success rate (ASR)** = people matched on the clean image but not matched in the condition, divided by people
  matched on the clean image. It only counts people that *disappeared*, so it is not inflated by new false detections.
- `bootstrap_rate`: resample scenes with replacement 2000 times, recompute lost/base, take the 2.5 and 97.5 percentiles.
- `asr_by_size`: people split into height terciles (small/medium/large).

### `run_all.sh` (repository root)
Prepares data (needs the INRIA zip), trains five patches (YOLO seeds 48, 1, 2; YOLO per-person loss; Faster R-CNN),
evaluates, collects `results/`, builds the report assets.
With `--eval-only`, it uses `scripts/download_patches.py` to fetch the original report tensors from
the GitHub Release and check their SHA-256 hashes. Trained tensors are not tracked in Git;
the submission ZIP includes them. Download them before an offline demo.

## 4. Definitions you must be able to state

- **mAP** here = COCO AP averaged over IoU 0.50..0.95 for the single class "person" (so mAP = AP).
- **IoU** = overlap area / union area of predicted and true box.
- **White-box / transfer:** white-box = attacker optimises through the same detector that is tested; transfer = patch
  optimised on detector A, tested on detector B.
- **Non-adaptive defence:** the attacker did not know about the defence. A real attacker could optimise through JPEG or
  blur (e.g. a differentiable approximation), so our defence numbers are optimistic for the defender.
- **Gray/noise controls:** same patch size and place, so any extra drop is due to the learned pixels, not occlusion.
- **Letterbox:** aspect-preserving resize with padding.
- **Total variation:** penalty on neighbour pixel differences.
- **Why optimise logits for Faster R-CNN:** softmax saturation -> vanishing gradient.

## 5. Questions you will probably get (and the honest answers)

1. **Why this baseline?** It is the published formulation (Thys et al.) on the dataset they used (INRIA); YOLOv8 and
   Faster R-CNN are the two detectors named in the problem statement.
2. **What does the ablation prove?** Patch size: the attack works only above a size threshold (the 10% patch is as weak as
   a gray square), so physical distance matters. Tilt: foreshortened patches fail, so viewing angle matters. Both are
   evidence about physical plausibility, not proof (nothing was printed).
3. **Where does it fail?** Transfer to Faster R-CNN is weak; small patches; tilted patches; JPEG/blur only partly recover
   mAP; the patch itself creates false detections (why we report ASR, not only AP). See the failure-analysis section.
4. **Did you tune on the test set?** No for epoch selection (validation split). Disclosed: the per-person-loss variant was
   designed after the first patch's test result was seen; both are reported and neither was selected on test score.
5. **Why is YOLO -> Faster R-CNN transfer weak while Wu et al. report it works?** Different models (YOLOv8n vs YOLOv2/3),
   different patch size/training budget, different metric (confidence 0.5 matches vs AP), small sample. We do not claim a
   contradiction.
6. **Is the result statistically solid?** 170 people in 90 scenes, bootstrap intervals are wide; three patch seeds show the
   run-to-run spread. Say this plainly.
7. **Are the defences real defences?** No guarantee: they are non-adaptive; an adaptive attacker (Athalye et al.) can
   optimise through them.
8. **What is mAP clean/attacked/defended?** Table 1 of the report: columns Clean, Attacked, Attacked+JPEG, Attacked+blur.
9. **Why 20% of the diagonal?** It matches ~40 cm on a standing adult, the patch size in Thys et al.
10. **What did AI write?** Claude Code (Anthropic) wrote the patch renderer, the training and evaluation scripts, run_all.sh, the analysis, this report, the slides and the README, ran the experiments, and read the cited papers' public arXiv pages to extract statements used in Related Work. Codex (OpenAI) wrote the earlier benign-degradation benchmark code (model loading, prediction and COCO scoring in benchmark.py) that the evaluation reuses. All reported numbers come from running the repository code; the logs are in results/.

## 6. Reproduce from scratch (do this before the viva, offline)

```bash
INRIA_ZIP=/path/to/INRIA-Person.zip bash run_all.sh          # about 70 minutes on an RTX 4050
bash run_all.sh --eval-only                                  # about 15 minutes, fetches verified report patches
```
If your laptop has no GPU use `bash run_all.sh --eval-only` (CPU works but is slow) and show `results/final/table.md`.
