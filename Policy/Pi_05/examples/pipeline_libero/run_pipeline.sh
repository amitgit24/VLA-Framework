#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# LIBERO → LeRobot Full Pipeline
#
# Converts raw LIBERO RLDS data to a LeRobot dataset, computes
# normalization statistics, and validates the output.
#
# Prerequisites:
#   pip install tensorflow tensorflow_datasets
#   # Download LIBERO RLDS data:
#   #   git clone https://huggingface.co/datasets/openvla/modified_libero_rlds /data/libero
#
# Usage:
#   cd examples/pipeline_libero
#   bash run_pipeline.sh --data-dir /data/libero
#
# Optional:
#   --repo-id  Override the output repo id (default from pipeline_config.py)
#   --push     Push final dataset to HuggingFace Hub after conversion
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

DATA_DIR=""
REPO_ID_ARG=""
PUSH=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --repo-id)  REPO_ID_ARG="--repo-id $2"; shift 2 ;;
        --push)     PUSH="--push-to-hub"; shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

if [[ -z "$DATA_DIR" ]]; then
    echo "Usage: bash run_pipeline.sh --data-dir /path/to/libero/rlds"
    echo ""
    echo "  Download LIBERO RLDS data first:"
    echo "    git clone https://huggingface.co/datasets/openvla/modified_libero_rlds /data/libero"
    exit 1
fi

echo "=================================================="
echo " LIBERO Pipeline"
echo "  data-dir : $DATA_DIR"
echo "=================================================="

# ── Step 1: Convert RLDS → LeRobot ───────────────────────────────────────────
echo ""
echo "── Step 1: Converting LIBERO RLDS → LeRobot ───────────"
python step1_convert_to_lerobot.py \
    --data-dir "$DATA_DIR" \
    $REPO_ID_ARG \
    $PUSH

# ── Step 2: Compute normalization stats ──────────────────────────────────────
echo ""
echo "── Step 2: Computing normalization statistics ──────────"
python step2_compute_norm_stats.py $REPO_ID_ARG

# ── Step 3: Validate dataset ─────────────────────────────────────────────────
echo ""
echo "── Step 3: Validating dataset ──────────────────────────"
python step3_validate_dataset.py $REPO_ID_ARG

echo ""
echo "=================================================="
echo " Pipeline complete."
echo "=================================================="
