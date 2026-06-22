#!/bin/bash
# =============================================================================
# Joint / Frozen-VLM Training — Launch Script
# =============================================================================
# Handles environment setup (conda, NCCL, PYTHONPATH) and calls
# scripts/run_action_training.py which reads all hyperparameters from
# src/configs/action_training_config.py.
#
# HYPERPARAMETERS ARE IN:  src/configs/action_training_config.py
# TRAINING CODE IS IN:     src/train.py
# THIS FILE ONLY SETS:     conda env, NCCL settings, GPU count, config name
#
# Two sub-modes are controlled by the `freeze_vlm` field in the config:
#   freeze_vlm = True   → only Action Expert trained (VLM backbone frozen)
#   freeze_vlm = False  → VLM + Expert trained jointly (full joint)
#
# Quick launch:
#   bash scripts/launch_action_training.sh
#
# Choose a different config (see: python scripts/run_action_training.py --list):
#   CONFIG_NAME=qwen_frozen_action_training_subset bash scripts/launch_action_training.sh
#
# Override a single hyperparameter without editing the config:
#   bash scripts/launch_action_training.sh --override max_steps=5000
#
# Change GPU count:
#   NUM_GPUS=1 bash scripts/launch_action_training.sh
#
# Background run with log:
#   bash scripts/launch_action_training.sh > joint_train.log 2>&1 &
# =============================================================================

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$( cd "$SCRIPT_DIR/.." && pwd )"

# --- Config name (edit here or override via env var) ---
CONFIG_NAME=${CONFIG_NAME:-qwen_frozen_action_training}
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
ENV_FILE="$PROJECT_DIR/env/action_training.env"
if [ -f "$ENV_FILE" ]; then
    source "$ENV_FILE"
    echo "Loaded overrides from env/action_training.env"
fi

# ---------------------------------------------------------------------------
cd "$PROJECT_DIR"
echo "====================================================================="
echo "Joint / Frozen-VLM Training"
echo "  Config:  $CONFIG_NAME  (src/configs/action_training_config.py)"
echo "  GPUs:    $NUM_GPUS"
echo "  Extra:   $*"
echo "====================================================================="

accelerate launch \
    --config_file "$PROJECT_DIR/configs/accelerate_config.yaml" \
    --num_processes "$NUM_GPUS" \
    scripts/run_action_training.py \
    --config-name "$CONFIG_NAME" \
    "$@"
