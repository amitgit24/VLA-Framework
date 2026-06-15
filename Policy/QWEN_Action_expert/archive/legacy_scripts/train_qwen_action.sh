#!/bin/bash
# =============================================================================
# Behavior-Based Training Launch Script (Location Agnostic)
#
# Quick launch (foreground):
#   bash scripts/train_qwen_action.sh --start_episode 8500 --end_episode 8999 --val_split_ratio 0.0
#
# Quick launch (background w/ log):
#   bash scripts/train_qwen_action.sh --start_episode 8500 --end_episode 8999 --val_split_ratio 0.0 \
#       > train_output.log 2>&1 &
# ===================================================================

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$( cd "$SCRIPT_DIR/.." && pwd )"

# --- Activate conda env qwen3vl if not already active ---
if [ "${CONDA_DEFAULT_ENV:-}" != "qwen3vl" ]; then
    if command -v conda &> /dev/null; then
        eval "$(conda shell.bash hook)"
        conda activate qwen3vl
    else
        echo "WARNING: conda command not found in PATH. Skipping auto-activation."
    fi
fi

# =============================================================================
# MODE switch:
#   MODE=action  → Action-expert-only training (existing recipe, src/train.py)
#                  sources scripts/env/action.env
#   MODE=ki      → KI joint training (web + subtask CE + FM, src/train_ki.py)
#                  sources scripts/env/ki.env
# Default: action (preserves current behaviour bit-for-bit).
# =============================================================================
MODE=${MODE:-action}
ENV_FILE="$SCRIPT_DIR/env/${MODE}.env"
if [ ! -f "$ENV_FILE" ]; then
    echo "ERROR: env file '$ENV_FILE' not found (MODE=$MODE)" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "$ENV_FILE"

mkdir -p "$OUTPUT_DIR"
NUM_GPUS=${NUM_GPUS:-1}

cd "$PROJECT_DIR"
export NCCL_P2P_DISABLE=1

echo "====================================================================="
echo "MODE:         $MODE"
echo "Env file:     $ENV_FILE"
echo "Project Root: $PROJECT_DIR"
echo "Model Path:   $MODEL_PATH"
echo "Output Dir:   $OUTPUT_DIR"
echo "GPUs:         $NUM_GPUS"
echo "====================================================================="

if [ "$MODE" = "action" ]; then
    echo "Data Path:    $DATA_PATH"
    echo "LR:           $LEARNING_RATE"
    echo "Per-GPU Batch: $BATCH_SIZE | Accumulation: $GRAD_ACCUMULATION_STEPS"
    echo "Effective Total Batch: $((BATCH_SIZE * NUM_GPUS * GRAD_ACCUMULATION_STEPS))"
    echo "====================================================================="

    accelerate launch --num_processes=$NUM_GPUS src/train.py \
        --data_path "$DATA_PATH" \
        --model_path "$MODEL_PATH" \
        --output_dir "$OUTPUT_DIR" \
        --batch_size "$BATCH_SIZE" \
        --gradient_accumulation_steps "$GRAD_ACCUMULATION_STEPS" \
        --workers "$WORKERS" \
        --learning_rate "$LEARNING_RATE" \
        --weight_decay "$WEIGHT_DECAY" \
        --warmup_steps "$WARMUP_STEPS" \
        --max_steps "$MAX_STEPS" \
        --start_episode "$START_EPISODE" \
        --end_episode "$END_EPISODE" \
        --frames_per_episode 1 \
        --max_seq_length "$MAX_SEQ_LENGTH" \
        --save_steps "$SAVE_STEPS" \
        --bf16 \
        --use_flash_attention \
        --use_linear_patch \
        --gradient_checkpointing \
        --use_wandb \
        --max_grad_norm 1.0 \
        --freeze_vlm \
        --val_split_ratio 0.0 \
        --wandb_name "$WANDB_NAME" \
        --wandb_run_id "${WANDB_RUN_ID:-}" \
        --val_buffer_size "$VAL_BUFFER_SIZE" \
        --time_beta_alpha "$TIME_BETA_ALPHA" \
        --time_beta_beta "$TIME_BETA_BETA" \
        --use_gaussian_noise \
        ${RESUME_CKPT:+--resume_from_checkpoint "$RESUME_CKPT"} \
        ${NUM_EXPERT_LAYERS:+--num_expert_layers "$NUM_EXPERT_LAYERS"} \
        ${DESCRIPTION:+--description "$DESCRIPTION"} \
        "$@"

elif [ "$MODE" = "ki" ]; then
    echo "Subtask Data: $SUBTASK_DATA_ROOT"
    echo "Web Data:     $WEB_DATA_ROOT"
    echo "Mix:          subtask=$SUBTASK_WEIGHT action=$ACTION_WEIGHT web=$WEB_WEIGHT"
    echo "Loss w:       text=$TEXT_LOSS_WEIGHT action=$ACTION_LOSS_WEIGHT"
    echo "LR(a/vis/vlm): $LR_ACTION / $LR_VISION / $LR_VLM"
    echo "Per-GPU Batch: $BATCH_SIZE | Accumulation: $GRAD_ACCUMULATION_STEPS"
    echo "Effective Total Batch: $((BATCH_SIZE * NUM_GPUS * GRAD_ACCUMULATION_STEPS))"
    echo "====================================================================="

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
        ${ACTION_CHILD_WEIGHTS:+--action_child_weights "$ACTION_CHILD_WEIGHTS"} \
        ${WEB_CHILD_WEIGHTS:+--web_child_weights "$WEB_CHILD_WEIGHTS"} \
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
        --chunk_size "$CHUNK_SIZE" \
        --action_dim "$ACTION_DIM" \
        --save_steps "$SAVE_STEPS" \
        --log_freq "$LOG_FREQ" \
        --print_freq "$PRINT_FREQ" \
        --bf16 \
        --use_flash_attention \
        --use_linear_patch \
        --use_wandb \
        --wandb_name "$WANDB_NAME" \
        --cholesky_shrink_beta "$CHOLESKY_SHRINK_BETA" \
        ${EMBODIMENT_ID_MAP:+--embodiment_id_map "$EMBODIMENT_ID_MAP"} \
        ${EMBODIMENT_CHOLESKY_PATHS:+--embodiment_cholesky_paths "$EMBODIMENT_CHOLESKY_PATHS"} \
        ${RESUME_CKPT:+--resume_from_checkpoint "$RESUME_CKPT"} \
        ${NUM_EXPERT_LAYERS:+--num_expert_layers "$NUM_EXPERT_LAYERS"} \
        "$@"

else
    echo "ERROR: unknown MODE='$MODE' (expected 'action' or 'ki')" >&2
    exit 1
fi

