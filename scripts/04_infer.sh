#!/usr/bin/env bash
# Step 4: prompts -> FLUX prototypes -> ProDG heatmaps and boxes -> figures for the best checkpoint of a run.
#   VARIANT=j_base BACKBONE=resnet34 IMAGES=/path/to/imagenet/val scripts/04_infer.sh
# Fine-grained datasets: NAME=cub IMAGES=<test dir> WEIGHTS=model.pth NUM_CLASSES=200 CLASS_NAMES=cub200_2011
# Sharding for large runs: SHARD_ID/NUM_SHARDS, then `python scripts/merge_shards.py <out_dir>`.
set -euo pipefail
cd "$(dirname "$0")/.."

VARIANT=${VARIANT:-j_base}
BACKBONE=${BACKBONE:-resnet34}
NAME=${NAME:-${BACKBONE}}
IMAGES=${IMAGES:?set IMAGES to the folder with test photos (ImageFolder layout)}
NUM_IMAGES=${NUM_IMAGES:-50}
CLASS_NAMES=${CLASS_NAMES:-imagenet}
case $VARIANT in j_base) HINT=crop ;; j_attrs) HINT=crop_attrs ;; *) echo "unknown VARIANT=$VARIANT" >&2; exit 1 ;; esac

RUN="${VARIANT}_${NAME}"
CKPT=${CKPT:-$(python scripts/pick_checkpoint.py "runs/${RUN}")}
OUT="outputs/${RUN}_n${NUM_IMAGES}"
mkdir -p "$OUT"; echo "$CKPT" > "$OUT/checkpoint.txt"

python -u scripts/visualize.py \
  --classic_style both \
  --checkpoint_dir "$CKPT" \
  --imagenet_dir "$IMAGES" \
  --concept_variant "joint:${HINT}" \
  --class_names_json "$(python -c "from tepic import class_names_path as p; print(p('$CLASS_NAMES'))")" \
  --backbone "$BACKBONE" \
  ${WEIGHTS:+--backbone_weights "$WEIGHTS"} --num_classes "${NUM_CLASSES:-1000}" \
  --output_dir "$OUT" \
  --num_images "$NUM_IMAGES" --sample_seed 0 --k_top 4 \
  ${SHARD_ID:+--shard_id "$SHARD_ID" --num_shards "${NUM_SHARDS:?}"} \
  --temperature 0.0 --max_new_tokens 384 \
  --flux_steps 4 --gen_resolution 256 --num_prototypes 4 --seed 1234 \
  --rows_per_figure 4 --fig_width 6.875 --prompt_width 1.7 --display_res 512 \
  --formats pdf,png --dpi 300
