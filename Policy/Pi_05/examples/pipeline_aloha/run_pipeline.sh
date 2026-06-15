#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# ALOHA → LeRobot Full Pipeline
#
# Converts raw ALOHA HDF5 episodes to a LeRobot dataset, computes
# normalization statistics, and validates the output.
#
# Usage:
#   cd examples/pipeline_aloha
#   bash run_pipeline.sh --raw-dir /path/to/episodes --repo-id org/my_task --task "Pick the block"
#
# Required arguments:
#   --raw-dir   Path to folder containing episode_*.hdf5 files
#   --repo-id   HuggingFace-style repo id  (e.g.  myorg/aloha_pick_block)
#   --task      Language instruction string shown to the model during training
#
# Optional:
#   --mobile    Set for Mobile ALOHA variant
#   --push      Push final dataset to HuggingFace Hub after conversion
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

RAW_DIR=""
REPO_ID=""
TASK=""
MOBILE=""
PUSH=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --raw-dir) RAW_DIR="$2"; shift 2 ;;
        --repo-id) REPO_ID="$2"; shift 2 ;;
        --task)    TASK="$2";    shift 2 ;;
        --mobile)  MOBILE="--mobile"; shift ;;
        --push)    PUSH="--push-to-hub"; shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

if [[ -z "$RAW_DIR" || -z "$REPO_ID" || -z "$TASK" ]]; then
    echo "Usage: bash run_pipeline.sh --raw-dir <path> --repo-id <org/ds> --task \"description\""
    exit 1
fi

echo "=================================================="
echo " ALOHA Pipeline"
echo "  raw-dir : $RAW_DIR"
echo "  repo-id : $REPO_ID"
echo "  task    : $TASK"
echo "=================================================="

# ── Step 1: Convert HDF5 → LeRobot ───────────────────────────────────────────
echo ""
echo "── Step 1: Converting ALOHA HDF5 → LeRobot ────────────"
python step1_convert_to_lerobot.py \
    --raw-dir "$RAW_DIR" \
    --repo-id "$REPO_ID" \
    --task    "$TASK"    \
    $MOBILE              \
    $PUSH

# ── Step 2: Compute normalization stats ──────────────────────────────────────
echo ""
echo "── Step 2: Computing normalization statistics ──────────"
python step2_compute_norm_stats.py --repo-id "$REPO_ID"

# ── Step 3: Validate dataset ─────────────────────────────────────────────────
echo ""
echo "── Step 3: Validating dataset ──────────────────────────"
python step3_validate_dataset.py --repo-id "$REPO_ID"

echo ""
echo "=================================================="
echo " Pipeline complete.  Dataset: $REPO_ID"
echo "=================================================="
