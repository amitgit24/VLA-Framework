#!/bin/bash
# =============================================================================
# KI Joint Training — Launch Script
# =============================================================================
# Handles environment setup (conda, NCCL, PYTHONPATH) and calls
# scripts/run_full_training.py which reads all hyperparameters from
# src/configs/full_training_config.py.
#
# HYPERPARAMETERS ARE IN:  src/configs/full_training_config.py
# TRAINING CODE IS IN:     src/train_full_training.py
# THIS FILE ONLY SETS:     conda env, NCCL settings, GPU count, config name
#
# Quick launch:
#   bash scripts/launch_full_training.sh
#
# Choose a different config (see: python scripts/run_full_training.py --list):
#   CONFIG_NAME=ki_robotwin_shortrun bash scripts/launch_full_training.sh
#
# Override a single hyperparameter without editing the config:
#   bash scripts/launch_full_training.sh --override max_steps=5000
#
# Change GPU count:
#   NUM_GPUS=1 bash scripts/launch_full_training.sh
#
# Background run with log:
#   bash scripts/launch_full_training.sh > ki_train.log 2>&1 &
# =============================================================================

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$( cd "$SCRIPT_DIR/.." && pwd )"

# --- Config name (edit here or override via env var) ---
CONFIG_NAME=${CONFIG_NAME:-ki_robotwin_full}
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
export NCCL_P2P_DISABLE=1          # P2P deadlocks on Blackwell over PCIe-NODE
export NCCL_SHM_DISABLE=0          # shared-memory transport
export NCCL_TIMEOUT=3600           # 60-min timeout — matches InitProcessGroupKwargs
export NCCL_DEBUG=WARN
export NCCL_SOCKET_IFNAME=lo       # loopback — WiFi goes DORMANT and breaks TCP
export MASTER_ADDR=127.0.0.1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline          # prevent wandb network calls blocking rank 0
export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"

# --- Source training env file (optional parameter overrides) ----------------
ENV_FILE="$PROJECT_DIR/env/full_training.env"
if [ -f "$ENV_FILE" ]; then
    source "$ENV_FILE"
    echo "Loaded overrides from env/full_training.env"
fi

# ---------------------------------------------------------------------------
cd "$PROJECT_DIR"
echo "====================================================================="
echo "KI Joint Training"
echo "  Config:  $CONFIG_NAME  (src/configs/full_training_config.py)"
echo "  GPUs:    $NUM_GPUS"
echo "  Extra:   $*"
echo "====================================================================="

# Show resolved hyperparameters before launching
python scripts/run_full_training.py --config-name "$CONFIG_NAME" --list > /dev/null 2>&1 || true

accelerate launch \
    --config_file "$PROJECT_DIR/configs/accelerate_config.yaml" \
    --num_processes "$NUM_GPUS" \
    scripts/run_full_training.py \
    --config-name "$CONFIG_NAME" \
    "$@"
