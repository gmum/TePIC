#!/usr/bin/env bash
# Step 1: FLUX images for the 900 training classes (+ BLIP-2 captions).  ->  data/flux_imgs/train, data/flux_train.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/build_class_images.py \
  --image_dir data/flux_imgs/train \
  --output_file data/flux_train.jsonl \
  --backbone "${BACKBONE:-resnet34}"
