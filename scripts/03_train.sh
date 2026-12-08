#!/usr/bin/env bash
# Step 3: GRPO training of the prompt policy (Qwen2.5-7B-Instruct + LoRA), rewards = purity of FLUX prototypes
# on a frozen classifier.  VARIANT: j_base (hint = crop caption) | j_attrs (+ BLIP-2 color/texture/shape of the crop)
#   VARIANT=j_base BACKBONE=resnet34 scripts/03_train.sh
# Needs: step 2 (data/evidence_<NAME>.jsonl), `python scripts/patch_swift.py`, GPU with >= 80 GB.
# Env: NAME (run name suffix), EVIDENCE, WEIGHTS + NUM_CLASSES (custom classifier), TRAIN_HOURS, REPORT_TO (wandb|none).
set -euo pipefail
cd "$(dirname "$0")/.."

VARIANT=${VARIANT:-j_base}
BACKBONE=${BACKBONE:-resnet34}
NAME=${NAME:-${BACKBONE}}
EVIDENCE=${EVIDENCE:-data/evidence_${NAME}.jsonl}
TRAIN_HOURS=${TRAIN_HOURS:-8}
case $VARIANT in
  j_base)  HINT=crop ;;
  j_attrs) HINT=crop_attrs ;;
  *) echo "unknown VARIANT=$VARIANT (j_base | j_attrs)" >&2; exit 1 ;;
esac
[ -f "$EVIDENCE" ] || { echo "missing $EVIDENCE -- run scripts/02_evidence.sh first" >&2; exit 1; }

# hyper-parameters (identical for every backbone and dataset)
LR=5e-5; BETA=0.005; M=2; SHARED_SEEDS=true; LAMBDA_SIB=0.5; W_DISTINCT=0.3; NUM_GEN=8; TEMP=1.0
GRAD_ACC=$(( 4 * NUM_GEN / 8 ))

RUN="${VARIANT}_${NAME}"
DATA="data/train_${RUN}.jsonl"
RUN_DIR="runs/${RUN}"
mkdir -p "$RUN_DIR"
python scripts/make_variant.py --input "$EVIDENCE" --output "$DATA" --joint --hint "$HINT"

#       set_purity set_length set_copy set_distinct   set_format purity_raw sibling_leak
WEIGHTS_R=(1.0     0.1        0.1      ${W_DISTINCT} 0.1        0.0        0.0)

timeout -k 5m "${TRAIN_HOURS}h" swift rlhf \
  --rlhf_type grpo \
  --external_plugins tepic/rewards.py \
  --model "Qwen/Qwen2.5-7B-Instruct" \
  --train_type lora --lora_rank 64 --lora_alpha 128 --torch_dtype bfloat16 \
  --reward_funcs concept_set_purity concept_set_length concept_set_copy concept_set_distinct concept_set_format concept_purity_raw concept_sibling_leak \
  --reward_weights "${WEIGHTS_R[@]}" \
  --purity_model_name "$BACKBONE" \
  --purity_custom_weights_path "${WEIGHTS:-}" \
  --purity_num_classes "${NUM_CLASSES:-1000}" \
  --purity_flux_model_id "black-forest-labs/FLUX.1-schnell" \
  --purity_gen_steps 4 \
  --purity_num_prototypes_per_prompt "$M" \
  --purity_shared_seeds "$SHARED_SEEDS" \
  --purity_log_every_n_steps 50 --purity_log_max_groups 4 \
  --concept_gen_chunk 16 --concept_sibling_lambda "$LAMBDA_SIB" \
  --concept_len_min 4 --concept_len_target 12 --concept_len_max 30 \
  --concept_copy_tau 0.4 --concept_require_tag true \
  --dataset "$DATA" --remove_unused_columns false \
  --num_generations "$NUM_GEN" --per_device_train_batch_size 8 --gradient_accumulation_steps "$GRAD_ACC" \
  --max_completion_length 384 --max_length 2048 --max_steps 2000 \
  --lr_scheduler_type constant_with_warmup --warmup_steps 10 --learning_rate "$LR" \
  --save_steps 50 --save_total_limit 40 --logging_steps 5 \
  --output_dir "$RUN_DIR" --report_to "${REPORT_TO:-wandb}" --run_name "$RUN" --log_completions true \
  --temperature "$TEMP" --top_p 0.95 --top_k 80 --epsilon 0.24 --beta "$BETA" --seed 2 || \
  [ $? -eq 124 ]   # reaching TRAIN_HOURS is the normal way for a run to end

python scripts/pick_checkpoint.py "$RUN_DIR" | tee "$RUN_DIR/best.txt"
