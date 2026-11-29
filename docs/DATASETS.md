# Dataset decision and terms

## Preferred: INRIA Person

The Thys et al. reference implementation uses INRIA Person. The original official page historically links `INRIAPerson.tar` (about 970 MB), but the official host timed out during checks on 2026-11-29. The old LEAR dataset page also returned HTTP 404.

Two Kaggle mirrors were located:

- [`hanxunyu828/inriaperson`](https://www.kaggle.com/datasets/hanxunyu828/inriaperson), approximately 1.01 GB; its file listing contains original-style image and PASCAL annotation paths.
- [`jcoral02/inriaperson`](https://www.kaggle.com/datasets/jcoral02/inriaperson), approximately 1.22 GB; its listing includes XML annotations.

Kaggle reports both mirrors' licences as **Unknown**. A sample from the first mirror contained valid bounding boxes. Its catalogue returned 7,027 filenames with no named README, licence, copyright, or terms file. This benchmark uses the COCO fallback because the original INRIA usage terms could not be verified.

The user-provided archive matches the first mirror's file listing and byte count. Its SHA-256 is
`b1410e741e6160f31c7957cff90681857c8a4156dea9847dbb9beb3e6f1d388b`. A read-only audit paired
all 614 full-scene training positives with 1,237 boxes and all 288 test positives with 589 boxes.
The archive includes 1,218 training negatives and 453 test negatives. The mirror stores positive
test images in `Test/images`, while the annotations refer to `Test/pos`. The loader accepts both
layouts. The archive does not include usage terms. After the owner supplied the copy and asked to
proceed, the local benchmark used a seed-48 sample of 90 test positives and 70 test negatives.
The dataset files and bounding boxes are excluded from the project bundle.

Useful checks once the data is available:

- Compare the number and paths of images and annotations with the original INRIA distribution.
- Prefer full-resolution `Train/pos` and `Test/pos` scenes with original bounding boxes; do not train or evaluate on cropped 64x128 classifier samples as if they were full detector scenes.
- Review known missing/ambiguous pedestrian labels. Record the chosen annotation protocol and its limitations.
- Use the official test split for final evaluation. Include the official negative scenes when measuring false positives.
- Preserve source attribution and a copy of the applicable terms in the local data directory; do not commit dataset files.

## Fallback: COCO 2017

Use a person-only subset from official COCO 2017 train and validation images only if INRIA is inaccessible or its usage terms cannot be verified. The annotations are CC BY 4.0; the images remain subject to their original rights and Flickr terms. Keep image-level licence metadata and cite COCO. Download from the [official COCO page](https://cocodataset.org/#download) and follow the [official terms](https://cocodataset.org/#termsofuse). Do not use an unlabeled Kaggle re-upload in place of the official terms.

## Reference links

- [INRIA Person official homepage](https://pascal.inrialpes.fr/data/human/)
- [Thys et al. reference repository](https://gitlab.com/EAVISE/adversarial-yolo)
- [Thys et al. paper](https://arxiv.org/abs/1904.08653)
- [Kaggle mirror A](https://www.kaggle.com/datasets/hanxunyu828/inriaperson)
- [Kaggle mirror B](https://www.kaggle.com/datasets/jcoral02/inriaperson)

## Open Images verification sample

The second benchmark uses [MIAP validation person boxes](https://storage.googleapis.com/openimages/web/extended.html#miap)
for positive scenes and [Open Images human-verified labels](https://storage.googleapis.com/openimages/web/download_v7.html)
for negative scenes. The local manifest contains original image IDs, attribution, image licence metadata, and boxes.
Only person boxes and visibility flags are used from MIAP. The benchmark does not use demographic annotations.
