#!/bin/bash
# =============================================================================
# KI Short-Run Training  (20k steps, 50% web + 50% RoboTwin epi 4500-4999)
# =============================================================================
# Prerequisites:
#   1. python tools/correlation_analysis/compute_shortrun_cholesky.py \
#          --root $SUBTASK_DATA_ROOT --start_episode 4500 --end_episode 4999
#      (generates norm_stats_delta_shortrun/ for RoboTwin; does NOT touch
#       norm_stats_delta/ used by full training)
#
#   2. Ensure fast_q01/q99.npy exist in norm_stats_delta/ — the script above
#      copies them into norm_stats_delta_shortrun/ automatically.
#
# Launch:
#   bash scripts/train_ki_short_run.sh
#   bash scripts/train_ki_short_run.sh > shortrun.log 2>&1 &
#
# [FULL TRAINING] Use train_ki_joint.sh instead (sources ki.env, all three
#   embodiments, 30k steps, full episode range, norm_stats_delta/ stats).
# =============================================================================

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$( cd "$SCRIPT_DIR/.." && pwd )"

# Activate conda env
if [ "${CONDA_DEFAULT_ENV:-}" != "qwen3vl" ]; then
    if command -v conda &> /dev/null; then
        eval "$(conda shell.bash hook)"
        conda activate qwen3vl
    else
        echo "WARNING: conda not found. Skipping auto-activation."
    fi
fi

# Load full-training defaults first, then override with short-run values.
# Order matters: ki_short_run.env uses plain assignments to forcefully override.
# [FULL TRAINING] Source only ki.env and use train_ki_joint.sh.
# shellcheck disable=SC1090
source "$SCRIPT_DIR/env/ki.env"
source "$SCRIPT_DIR/env/ki_short_run.env"

mkdir -p "$OUTPUT_DIR"
NUM_GPUS=${NUM_GPUS:-2}

cd "$PROJECT_DIR"
export NCCL_P2P_DISABLE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"

echo "====================================================================="
echo "KI Short-Run Training (20k steps)"
echo "  Project:       $PROJECT_DIR"
echo "  Model:         $MODEL_PATH"
echo "  Output:        $OUTPUT_DIR"
echo "  GPUs:          $NUM_GPUS"
echo "  Mix:           subtask=$SUBTASK_WEIGHT  web=$WEB_WEIGHT"
echo "  Episode range: [$START_EPISODE, $END_EPISODE]"
echo "  Stats subdir:  $NORM_STATS_SUBDIR"
echo "  Cholesky:      $EMBODIMENT_CHOLESKY_PATHS"
echo "====================================================================="

AUG_ARGS=""
if [ "$USE_IMAGE_AUGMENTATION" = "true" ] || [ "$USE_IMAGE_AUGMENTATION" = "True" ]; then
    AUG_ARGS="--use_image_augmentation"
fi

accelerate launch --num_processes=$NUM_GPUS src/train_ki.py \
    --model_path "$MODEL_PATH" \
    --subtask_data_root "$SUBTASK_DATA_ROOT" \
    --web_data_root "$WEB_DATA_ROOT" \
    ${ACTION_DATA_ROOT:+--action_data_root "$ACTION_DATA_ROOT"} \
    --output_dir "$OUTPUT_DIR" \
    --subtask_weight "$SUBTASK_WEIGHT" \
    --action_weight "$ACTION_WEIGHT" \
    --web_weight "$WEB_WEIGHT" \
    ${SUBTASK_CHILD_WEIGHTS:+--subtask_child_weights "$SUBTASK_CHILD_WEIGHTS"} \
    --text_loss_weight "$TEXT_LOSS_WEIGHT" \
    --action_loss_weight "$ACTION_LOSS_WEIGHT" \
    --num_fm_samples "$NUM_FM_SAMPLES" \
    --lr_action "$LR_ACTION" \
    --lr_vision "$LR_VISION" \
    --lr_vlm "$LR_VLM" \
    --weight_decay "$WEIGHT_DECAY" \
    --warmup_steps "$WARMUP_STEPS" \
    --max_steps "$MAX_STEPS" \
    --max_grad_norm "$MAX_GRAD_NORM" \
    --batch_size "$BATCH_SIZE" \
    --gradient_accumulation_steps "$GRAD_ACCUMULATION_STEPS" \
    --workers "$WORKERS" \
    --max_seq_length "$MAX_SEQ_LENGTH" \
    --buffer_size "$BUFFER_SIZE" \
    --val_split_ratio "$VAL_SPLIT_RATIO" \
    --val_steps "$VAL_STEPS" \
    --val_batches "$VAL_BATCHES" \
    --chunk_size "$CHUNK_SIZE" \
    --action_dim "$ACTION_DIM" \
    --save_steps "$SAVE_STEPS" \
    --log_freq "$LOG_FREQ" \
    --print_freq "$PRINT_FREQ" \
    --bf16 \
    --use_flash_attention \
    --use_linear_patch \
    --use_wandb \
    $AUG_ARGS \
    --norm_stats_subdir "$NORM_STATS_SUBDIR" \
    --wandb_name "$WANDB_NAME" \
    --cholesky_shrink_beta "$CHOLESKY_SHRINK_BETA" \
    ${EMBODIMENT_ID_MAP:+--embodiment_id_map "$EMBODIMENT_ID_MAP"} \
    ${EMBODIMENT_CHOLESKY_PATHS:+--embodiment_cholesky_paths "$EMBODIMENT_CHOLESKY_PATHS"} \
    ${RESUME_CKPT:+--resume_from_checkpoint "$RESUME_CKPT"} \
    ${NUM_EXPERT_LAYERS:+--num_expert_layers "$NUM_EXPERT_LAYERS"} \
    --start_episode "$START_EPISODE" \
    --end_episode "$END_EPISODE" \
    "$@"
