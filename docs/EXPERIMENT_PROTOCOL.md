# Evaluation protocol

The experiment measures how two pretrained person detectors respond to ordinary occlusion and JPEG re-encoding. YOLOv8n and Faster R-CNN R50-FPN see every selected image under the same six conditions.

| Condition | Input |
|---|---|
| Clean | Original RGB image |
| JPEG | Original re-encoded at JPEG quality 50 |
| Occluded | Two solid gray rectangles in random image locations |
| Occluded + JPEG | Same two rectangles, followed by JPEG re-encoding |
| More occluded | Two additional rectangles |
| More occluded + JPEG | Same four rectangles, followed by JPEG re-encoding |

Each rectangle is 18% of the image width and height, subject to rounding. Positions depend only on the seed, image identifier, and dimensions. Rectangles can overlap. The occlusion severity ablation changes the rectangle count and preserves the first two positions. There are no detector queries or ground-truth boxes involved in choosing positions.

Use official INRIA test scenes when usage terms can be verified. The COCO fallback selects 80% images with annotated people and 20% images without person annotations from val2017. It samples the two pools separately using seed 48 and restricts the sample to CC BY and CC BY-SA images. The detector weights were trained with COCO and the scores describe this custom subset. The saved manifest preserves crowd annotations and image licence metadata.

The primary metric is person AP averaged over box IoU thresholds from 0.50 to 0.95. AP50, AR100, and AP by object size use the same COCO evaluator on both models. The size bins follow the evaluator's area thresholds. The original labels are used in all conditions. JPEG can degrade clean images, so compare clean with JPEG as well as occluded with occluded plus JPEG. The two models use their own native resizing and postprocessing, recorded in the run metadata.

Occlusion effects depend on how much of a person a rectangle happens to cover. In aggregate, an apparent improvement can reflect changes in false positives or localisation as well as fewer missed people. AP by size can reveal different sensitivity across object scales. This benign-degradation comparison does not measure physical patch efficacy or adversarial transfer; the patch experiment below measures digital transfer only. Print colour shifts, perspective changes, resolution limits, lighting, and motion can all make real camera images differ from a digital test. This study does not estimate those effects.

## External verification

The Open Images validation subset samples 90 positive scenes from the MIAP person annotations and
70 scenes with human-verified negative Person labels. Positive scenes contain individual boxes and
exclude group or depiction annotations. The negative pool excludes conflicting positive person or
descendant labels and MIAP image IDs. Eligible images carry a CC BY 2.0 listing and zero recorded
rotation. Exact file hashes and Flickr identifiers are checked against the original 300-image COCO
sample. This does not check near duplicates or the full training corpus. The final sample is
deterministic with seed 48, and the manifest preserves image attribution.

Use the same weights and inference settings as COCO. Run clean, JPEG, two ordinary rectangles, and
two rectangles with JPEG. Report COCO-style person AP and AP50. At confidence 0.50 and IoU 0.50,
count one match per person. Unmatched detections, including duplicates, are false positives.
Unmatched people are false negatives. Report the number of verified negative scenes with any false
alarm separately and retain a Wilson interval in the result JSON. These rates describe the
deliberately sampled positive-to-negative mix.

As a separate operating-point comparison, maximize person-detection F1 on the original clean COCO
predictions over confidence cutoffs 0.05–0.95 in steps of 0.05 and apply each frozen cutoff to Open
Images. This comparison does not retrain the weights or improve AP by itself.

## Adversarial patch experiment (P48)

Reproduced by `bash run_all.sh`; the report (`report/p48_report.pdf`) and `results/` hold the outcome.

- **Goal.** Optimise a patch against YOLOv8n and, separately, against Faster R-CNN R50-FPN; measure transfer to the other
  detector and to YOLOv8s; evaluate JPEG and blur preprocessing; ablate patch size and tilt.
- **Training data.** INRIA official-train positives only: 510 scenes (1,027 labelled people) for optimisation and the remaining
  official-train positives for validation (epoch selection). Test scenes are never used for training or selection.
- **Patch.** 128x128 RGB, pasted at the centre of every labelled person, side 20% of the box diagonal. Augmentation: rotation
  +-20 degrees, scale 0.9-1.1, shift +-0.1 side, brightness +-0.1, contrast 0.8-1.2, noise 0.03. Adam, lr 0.03 with plateau
  halving, total-variation weight 2.5, pixels clipped to [0,1]. No non-printability term (nothing is printed).
- **Losses.** YOLOv8n: largest person confidence in the image (Thys et al.), 80 epochs, batch 8, seeds 48/1/2, plus one
  per-person-box variant. Faster R-CNN: person logit minus largest competing logit over proposals centred inside each person,
  floored at -4 and divided by 10, 25 epochs, batch 4; proposals are detached by torchvision.
- **Test.** The 160-scene INRIA test sample (90 positive scenes with 170 people, 70 negative scenes), seed 48.
- **Conditions.** clean, clean+JPEG, clean+blur, gray square, noise square (same size and place); each patch at 20%; the two
  main patches also +JPEG (quality 50), +blur (Gaussian radius 1.5), sizes 10/15/30%, horizontal foreshortening cos30 and cos60;
  gray squares at 10/15/30% and a noise square at 30% as size controls.
- **Metrics.** Person AP50-95 (the mAP of this single-class task) and, at confidence 0.50 / IoU 0.50, misses, false detections
  and attack success rate (ASR): the share of people matched on the clean image that the condition no longer matches, with a 95%
  interval from 2,000 scene resamples (seed 48). ASR counts only people that disappeared, so it is not inflated by new false
  detections; AP is.
- **Not done.** Printing or photographing a patch, attacks adaptive to the defences, attacking the Faster R-CNN region proposal
  network, other datasets.
