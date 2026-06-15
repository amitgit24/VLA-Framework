#!/bin/bash
# =============================================================================
# Pure QWEN Pretraining — Launch Script
# =============================================================================
# Sets up the environment (conda, NCCL, PYTHONPATH) and launches
# scripts/run_qwen_pretraining.py via accelerate.
#
# Project layout (all paths relative to QWEN_Action_expert/):
#   HYPERPARAMETERS:   src/configs/qwen_pretraining_config.py   ← edit configs here
#   ENTRY POINT:       scripts/run_qwen_pretraining.py           ← parses config name, calls train()
#   TRAINING LOOP:     src/train_qwen_pretraining.py             ← model, optimizer, dataloader
#   DATASET:           src/dataset_qwen_pretraining.py           ← DCT→BPE tokenized action data
#   ACCELERATE CFG:    configs/accelerate_config.yaml            ← 2-GPU, bf16, multi-process
#
# THIS FILE ONLY SETS: conda env, NCCL env vars, GPU count, config name.
#
# What this training does:
#   Fine-tunes Qwen3-VL-2B-Instruct to predict discretized robot action tokens
#   (DCT → BPE tokenization). No Action Expert is involved at this stage.
#   The output checkpoint is the starting point for:
#     - KI / full training  →  launch_full_training.sh
#     - Joint action training →  launch_action_training.sh
#
# Available named configs (defined in src/configs/qwen_pretraining_config.py):
#   qwen_pretrain        — full mixed-dataset production run (default)
#   qwen_pretrain_resume — resume from a saved checkpoint
#
# Quick launch (uses qwen_pretrain config, 2 GPUs):
#   bash scripts/launch_qwen_pretraining.sh
#
# Choose a different config:
#   CONFIG_NAME=qwen_pretrain_resume bash scripts/launch_qwen_pretraining.sh
#
# Override a single hyperparameter without editing the config:
#   bash scripts/launch_qwen_pretraining.sh --override max_steps=1000
#
# Change GPU count:
#   NUM_GPUS=1 bash scripts/launch_qwen_pretraining.sh
#
# Background run with log:
#   bash scripts/launch_qwen_pretraining.sh > pretrain.log 2>&1 &
# =============================================================================

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$( cd "$SCRIPT_DIR/.." && pwd )"
PRETRAIN_DIR="$PROJECT_DIR"

# --- Config name (edit here or override via env var) ---
CONFIG_NAME=${CONFIG_NAME:-qwen_pretrain}
NUM_GPUS=${NUM_GPUS:-2}

# --- Activate conda env ----------------------------------------------------
if [ "${CONDA_DEFAULT_ENV:-}" != "qwen3vl" ]; then
    if command -v conda &> /dev/null; then
        eval "$(conda shell.bash hook)"
        conda activate qwen3vl
    else
        echo "WARNING: conda not found. Skipping auto-activation."
    fi
fi

# --- Environment variables (NCCL / PyTorch) --------------------------------
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=0
export NCCL_TIMEOUT=3600
export NCCL_DEBUG=WARN
export NCCL_SOCKET_IFNAME=lo
export MASTER_ADDR=127.0.0.1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline
export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"

# --- Source training env file (optional parameter overrides) ----------------
ENV_FILE="$PROJECT_DIR/env/qwen_pretrain.env"
if [ -f "$ENV_FILE" ]; then
    source "$ENV_FILE"
    echo "Loaded overrides from env/qwen_pretrain.env"
fi

# ---------------------------------------------------------------------------
cd "$PROJECT_DIR"
echo "====================================================================="
echo "Pure QWEN Pretraining"
echo "  Config:  $CONFIG_NAME"
echo "  Config file: src/configs/qwen_pretraining_config.py"
echo "  GPUs:    $NUM_GPUS"
echo "  Extra:   $*"
echo "====================================================================="

accelerate launch \
    --config_file "$PRETRAIN_DIR/configs/accelerate_config.yaml" \
    --num_processes "$NUM_GPUS" \
    scripts/run_qwen_pretraining.py \
    --config-name "$CONFIG_NAME" \
    "$@"
