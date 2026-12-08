#!/usr/bin/env bash
# Step 2: channel evidence (top-4 channels, crop caption at each peak, BLIP-2 VQA) for one backbone.
#   BACKBONE=resnet34 scripts/02_evidence.sh
# Fine-grained datasets (real photos, fine-tuned classifier):
#   python scripts/sample_train_images.py <train_dir> data/cub/train_imgs 2500
#   NAME=cub IMAGES=data/cub/train_imgs WEIGHTS=model.pth NUM_CLASSES=200 CLASS_NAMES=cub200_2011 VQA=0 scripts/02_evidence.sh
set -euo pipefail
cd "$(dirname "$0")/.."

BACKBONE=${BACKBONE:-resnet34}
NAME=${NAME:-${BACKBONE}}
IMAGES=${IMAGES:-data/flux_imgs/train}
OUT=${OUT:-data/evidence_${NAME}.jsonl}
CLASS_NAMES=${CLASS_NAMES:-imagenet}
CAPTIONS=()
[ -f data/flux_train.jsonl ] && [ "$IMAGES" = "data/flux_imgs/train" ] && CAPTIONS=(--reuse_captions data/flux_train.jsonl)

python scripts/build_evidence.py \
  --model_name "$BACKBONE" \
  ${WEIGHTS:+--custom_weights_path "$WEIGHTS"} \
  --num_classes "${NUM_CLASSES:-1000}" \
  --class_names_json "$(python -c "from tepic import class_names_path as p; print(p('$CLASS_NAMES'))")" \
  --image_dir "$IMAGES" ${CAPTIONS[@]+"${CAPTIONS[@]}"} \
  --output_file "$OUT" \
  --k_top 4 --crop_frac 0.45 \
  $([ "${VQA:-1}" = "0" ] && echo --no_vqa)
