#!/bin/bash
# =============================================================================
# KI Joint Training Launch Script
#
# Standalone script for Knowledge Insulation (KI) joint training:
#   - VLM CE loss on web + subtask text
#   - FM loss on robot subtask action trajectories
#   - Gradient barrier between FM and VLM paths (via .detach() in kv_capture.py)
#   - Three independent LR groups: action / vision / vlm
#
# All defaults are sourced from scripts/env/ki.env.
# Override any variable inline before the script, or pass extra args via "$@".
#
# Quick launch (foreground):
#   bash scripts/train_ki_joint.sh
#
# Quick launch (background w/ log):
#   bash scripts/train_ki_joint.sh > ki_train.log 2>&1 &
#
# Override examples:
#   SUBTASK_WEIGHT=0.7 WEB_WEIGHT=0.3 bash scripts/train_ki_joint.sh
#   RESUME_CKPT=checkpoints/qwen_ki_joint/checkpoint-5000 bash scripts/train_ki_joint.sh
#   NUM_GPUS=2 bash scripts/train_ki_joint.sh
#
# Entry point: src/train_ki.py
# Env file:    scripts/env/ki.env
# =============================================================================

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

# --- Load KI defaults (paths, mix weights, LRs, Cholesky config) ---
# shellcheck disable=SC1090
source "$SCRIPT_DIR/env/ki.env"

mkdir -p "$OUTPUT_DIR"
NUM_GPUS=${NUM_GPUS:-2}

# --- Auto-detect latest checkpoint (overrides ki.env default if a newer one exists) ---
_latest_ckpt=$(ls -d "$OUTPUT_DIR"/checkpoint-* 2>/dev/null | \
    grep -E '/checkpoint-[0-9]+$' | \
    sort -t- -k2 -n | tail -1)
if [ -n "$_latest_ckpt" ]; then
    RESUME_CKPT="$_latest_ckpt"
fi

cd "$PROJECT_DIR"
export NCCL_P2P_DISABLE=1        # P2P deadlocks on Blackwell over PCIe-NODE; force SHM/socket transport instead
export NCCL_SHM_DISABLE=0        # ensure shared-memory transport is used when P2P is unavailable
export NCCL_TIMEOUT=3600         # 60-minute timeout — matches InitProcessGroupKwargs(timedelta(minutes=60))
export NCCL_DEBUG=WARN           # print NCCL warnings/errors without flooding the log
export NCCL_SOCKET_IFNAME=lo     # use loopback for NCCL sockets — WiFi (wlp99s0) goes DORMANT and breaks TCP
export MASTER_ADDR=127.0.0.1     # bind rendezvous to localhost, not the WiFi IP
export PYTORCH_ALLOC_CONF=expandable_segments:True        # reduce CUDA memory fragmentation
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline                                  # prevent wandb network calls from blocking rank 0 during gradient sync
export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"

echo "====================================================================="
echo "KI Joint Training"
echo "  Project Root:  $PROJECT_DIR"
echo "  Model Path:    $MODEL_PATH"
echo "  Output Dir:    $OUTPUT_DIR"
echo "  GPUs:          $NUM_GPUS"
echo "  Subtask Data:  $SUBTASK_DATA_ROOT"
echo "  Web Data:      $WEB_DATA_ROOT"
echo "  Mix:           subtask=$SUBTASK_WEIGHT  action=$ACTION_WEIGHT  web=$WEB_WEIGHT"
echo "  Loss w:        text=$TEXT_LOSS_WEIGHT  action=$ACTION_LOSS_WEIGHT"
echo "  LR(a/vis/vlm): $LR_ACTION / $LR_VISION / $LR_VLM"
echo "  Per-GPU Batch: $BATCH_SIZE | Accumulation: $GRAD_ACCUMULATION_STEPS"
echo "  Effective Total Batch: $((BATCH_SIZE * NUM_GPUS * GRAD_ACCUMULATION_STEPS))"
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
    ${ACTION_CHILD_WEIGHTS:+--action_child_weights "$ACTION_CHILD_WEIGHTS"} \
    ${WEB_CHILD_WEIGHTS:+--web_child_weights "$WEB_CHILD_WEIGHTS"} \
    --text_loss_weight "${TEXT_LOSS_WEIGHT:-1}" \
    --action_loss_weight "${ACTION_LOSS_WEIGHT:-3}" \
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
    --wandb_name "$WANDB_NAME" \
    --cholesky_shrink_beta "$CHOLESKY_SHRINK_BETA" \
    ${EMBODIMENT_ID_MAP:+--embodiment_id_map "$EMBODIMENT_ID_MAP"} \
    ${EMBODIMENT_CHOLESKY_PATHS:+--embodiment_cholesky_paths "$EMBODIMENT_CHOLESKY_PATHS"} \
    ${RESUME_CKPT:+--resume_from_checkpoint "$RESUME_CKPT"} \
    ${NUM_EXPERT_LAYERS:+--num_expert_layers "$NUM_EXPERT_LAYERS"} \
    ${START_EPISODE:+--start_episode "$START_EPISODE"} \
    ${END_EPISODE:+--end_episode "$END_EPISODE"} \
    ${PROFILE_STEPS:+--profile_steps "$PROFILE_STEPS"} \
    "$@"



### three big changes from the previous versions : 
### 1. we are doing KI training with out web data.
### 2. no input state proprio.
### 3. no fast token update on vlm ( no use of fast tokens ).