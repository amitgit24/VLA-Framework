#!/bin/bash
# =============================================================================
# Training Launch Script v2 - Industry Standard Data Loading
# =============================================================================

# WandB API Key (New Account)
export WANDB_API_KEY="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"

set -e

export CUDA_VISIBLE_DEVICES=0,1
export TOKENIZERS_PARALLELISM=false
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export NCCL_DEBUG=INFO
export NCCL_TIMEOUT=3600  # 1 hour timeout
export TORCH_NCCL_BLOCKING_WAIT=1
export WANDB_MODE=online
export WANDB_PROJECT=QWEN_3_pretraining
export WANDB_NAME="pretrain_Mar24_v3"
export WANDB_SILENT=false
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$( cd "$SCRIPT_DIR/.." && pwd )"
cd "$PROJECT_DIR/src"

# --- Paths (override via .env or environment variables) ---
MODEL_PATH="${MODEL_PATH:-/mnt/3466ADC766AD8A66/1. QWEN_pretraining/QWEN_model_02/Qwen3-VL-2B-Instruct}"
DATA_PATH="${DATA_PATH:-/mnt/3466ADC766AD8A66/1. QWEN_pretraining/Pretraining_dataset}"

# --- Checkpoint directory: per-run subdirectory to avoid conflicts ---
OUTPUT_DIR="$PROJECT_DIR/checkpoints/$WANDB_NAME"
mkdir -p "$OUTPUT_DIR"

# --- Log directory ---
LOG_DIR="$PROJECT_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_$(date +%Y%m%d_%H%M%S).log"

echo "============================================"
echo "Qwen3-VL Training v2"
echo "============================================"
echo "Data loading: Processing in workers"
echo "Label masking: Enabled (proper instruction tuning)"
echo "Frames per episode: 3"
echo "Checkpoint dir: $OUTPUT_DIR"
echo "Log file: $LOG_FILE"
echo "============================================"

# --- Build resume argument (set RESUME_CKPT env var to resume, leave empty to start fresh) ---
RESUME_ARG=()
if [ -n "$RESUME_CKPT" ]; then
    RESUME_ARG=(--resume_from_checkpoint "$RESUME_CKPT")
    echo "Resuming from: $RESUME_CKPT"
else
    echo "Starting fresh (set RESUME_CKPT=<path> to resume)"
fi
echo "============================================"

accelerate launch \
    --config_file "$PROJECT_DIR/configs/accelerate_config.yaml" \
    --num_processes 2 \
    train.py \
    --model_path "$MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --batch_size 8 \
    --gradient_accumulation_steps 16 \
    --workers 10 \
    --buffer_size 10 \
    --frames_per_episode 3 \
    --max_seq_length 2048 \
    --learning_rate 2e-5 \
    --warmup_steps 1000 \
    --max_steps 1000000 \
    --log_freq 10 \
    --save_steps 500 \
    --bf16 \
    --use_flash_attention \
    --use_linear_patch \
    --gradient_checkpointing \
    --use_wandb \
    --wandb_name "$WANDB_NAME" \
    "${RESUME_ARG[@]}" \
    --val_split_ratio 0.15 \
    --eval_steps 400 \
    "$@" 2>&1 | tee "$LOG_FILE"

echo "Training complete! Log saved to: $LOG_FILE"
