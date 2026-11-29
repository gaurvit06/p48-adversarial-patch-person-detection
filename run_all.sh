#!/usr/bin/env bash
# One command to reproduce the P48 main results: train five patches, evaluate attack, transfer and defences.
#   bash run_all.sh                       full run (about 55 min training + 15 min evaluation on an RTX 4050)
#   INRIA_ZIP=/path/INRIAPerson.zip bash run_all.sh   also builds the data from the archive
#   bash run_all.sh --eval-only           fetch verified report patches, then skip training and re-evaluate
# Seeds are fixed (48; extra patch seeds 1 and 2) and printed at the start of every log.
set -euo pipefail
cd "$(dirname "$0")"
if [ -x .venv-cuda/Scripts/python.exe ]; then PY=.venv-cuda/Scripts/python.exe
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
else PY=${PY:-python}; fi
export PYTHONPATH=scripts
EVAL_ONLY=0; [ "${1:-}" = "--eval-only" ] && EVAL_ONLY=1

echo "Python: $($PY --version)  GPU: $($PY -c 'import torch;print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)")')"

if [ ! -d data/inria_test_sample/Test ] || { [ $EVAL_ONLY = 0 ] && [ ! -f data/inria_finetune/dataset.yaml ]; }; then
  : "${INRIA_ZIP:?Set INRIA_ZIP to the INRIA Person archive (see README for the link and checksum)}"
  $PY scripts/prepare_patch_data.py --archive "$INRIA_ZIP"
fi
mkdir -p weights runs/patch
[ -f weights/yolov8s.pt ] || $PY -c "import torch; torch.hub.download_url_to_file('https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt','weights/yolov8s.pt')"

train() {  # name, then train_patch.py arguments
  name=$1; shift
  mkdir -p "runs/patch/$name"
  $PY scripts/train_patch.py --out "runs/patch/$name" "$@" 2>&1 | tee "runs/patch/$name/train.log"
}
if [ $EVAL_ONLY = 0 ]; then
  train yolo_s48    --target yolo  --loss image  --seed 48
  train frcnn_s48   --target frcnn --seed 48 --batch 4 --epochs 25
  train yolo_s1     --target yolo  --loss image  --seed 1
  train yolo_s2     --target yolo  --loss image  --seed 2
  train yolo_person --target yolo  --loss person --seed 48
  SRC=runs/patch
else
  $PY scripts/download_patches.py
  SRC=results/patches
fi

mkdir -p runs/patch/final
$PY scripts/sanity_checks.py --out runs/patch/final/sanity.txt
$PY scripts/evaluate_patch.py \
  --patch yolo_s48=$SRC/yolo_s48/patch.pt --patch frcnn_s48=$SRC/frcnn_s48/patch.pt \
  --patch yolo_s1=$SRC/yolo_s1/patch.pt --patch yolo_s2=$SRC/yolo_s2/patch.pt \
  --patch yolo_person=$SRC/yolo_person/patch.pt \
  --full yolo_s48,frcnn_s48 --out runs/patch/final 2>&1 | tee runs/patch/final/eval.log
$PY scripts/collect_results.py
$PY scripts/build_patch_report_assets.py
echo "Main table: results/final/table.md"
