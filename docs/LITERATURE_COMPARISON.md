# Published patch results versus this project

Published findings and this project's own measurements are kept apart. Everything in the first two
sections comes from the cited papers' text (read from the arXiv HTML versions on 2026-11-29). Numbers
that appear only inside figures, or in tables whose extraction was garbled, are not quoted here: read
them from the PDF before quoting them in a submission.

## Thys, Van Ranst and Goedemé (CVPR Workshops 2019), arXiv:1904.08653

- **Target:** YOLOv2 trained on MS COCO. The patch was trained and tested on INRIA Person. Ground-truth
  boxes were produced by the target detector, so the clean baseline is perfect by construction.
- **Loss:** `L = α·L_nps + β·L_tv + L_obj`, where `L_obj` is the largest objectness score in the image
  (variants: objectness only, class only, objectness × class). α and β are stated to be set empirically;
  no values are printed.
- **Training:** Adam, detector weights frozen, random initialisation, random rotation (±20°), scale,
  noise, brightness and contrast.
- **Result (Table 1, recall at the clean-image working threshold 0.4):** clean 100%, random noise patch
  87.14%, objectness×class patch 39.31%, objectness-only patch 26.46%, class-only patch 77.58%.
- **Transfer:** the paper's only statement is qualitative (Section 6): its patches "do not transfer
  well to completely different architectures like Faster R-CNN". No transfer numbers are reported.
- **Not reported in the text I could read:** AP values (only a precision-recall figure), the patch-to-box
  size ratio, and any other-detector experiment.

## Wu, Lim, Davis and Goldstein (ECCV 2020), arXiv:1910.14667

- **Detectors:** YOLOv2, YOLOv3, Faster R-CNN with ResNet-50 C4 and FPN backbones, retrained copies of
  each, plus ensembles. Further backbones, RetinaNet and FCOS appear in Figure 5 (values not extracted).
- **Digital results (Section 4.1, Table 1):** every learned patch cut AP on every tested detector by at
  least 29%. The text says patches transferred well to retrained copies of the same architecture, that
  YOLO-trained patches transferred effectively to Faster R-CNN, and that Faster R-CNN-trained patches
  were not very effective against YOLO. Ensemble patches did better than Faster R-CNN patches but worse
  than YOLO patches in the white-box table.
- **Physical results (Sections 5–6):** digital performance correlated with physical performance, but
  patches lost effectiveness when printed. Wearable (sweatshirt) patches reached about 50% success on
  the detector they were trained against and did not transfer well to others.
- The table's per-cell AP values were garbled in extraction. Check them against the PDF before use.

## How this project relates

| Question | Thys et al. | Wu et al. | This project (measured, INRIA test sample, 170 people) |
|---|---|---|---|
| Target detector | YOLOv2 | YOLOv2/v3, Faster R-CNN | YOLOv8n and Faster R-CNN R50-FPN, each as white-box target |
| White-box effect | recall 26-39% left (Table 1) | AP down by at least 29% | attack success 46.4% (YOLOv8n), 39.1% (Faster R-CNN) |
| YOLO patch -> Faster R-CNN | qualitatively poor, no numbers | effective | weak: 7.7% (gray control 0.6%) |
| Faster R-CNN patch -> YOLO | not tested | not very effective | strong: 48.2% on YOLOv8n, 41.3% on YOLOv8s |
| Controls | random-noise patch | random and gray patches | gray and noise squares of identical size and place, at every swept size |
| Defences | none | not covered in the text read | JPEG q50 and blur: no restoration of mAP |
| Physical test | printed patch, qualitative | posters and wearables | none (digital only); size and tilt ablations as proxies |

Our Faster R-CNN to YOLO direction is the opposite of Wu et al.'s asymmetry. We did not investigate why; differences in
detectors (YOLOv8n vs YOLOv2/v3), objective (logit margin vs objectness), patch size, metric and a small test sample all
prevent a numerical comparison, and we do not claim a contradiction.
