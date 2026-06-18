#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# RoboTwin → LeRobot full pipeline (direct conversion, +per-timestep subtask).
#
#   step1   raw RoboTwin HDF5 → per-task LeRobot dataset (+subtask, mp4 videos)  (every task in config.TASKS)
#   step3   merge per-task datasets → one multi-task dataset (copies mp4s)
#   step2a  state/action stats → <merged>/dataset_stats.json
#   step2b  per-timestep delta-action stats → <merged>/norm_stats_delta/{delta_mu,delta_sigma}.npy
#   step4   validate the merged dataset (videos + subtask column)
#
# Output goes to config.TRAINING_DATA_ROOT (a project folder), NOT the HF cache.
# The task list, state/action source, cameras, fps and splits all come from
# config.py — this script only orchestrates.
#
# Run this in the SAME environment as Pi_05/examples/convert_robotwin
# (LeRobot v2.x, `lerobot.common` namespace).
#
# Usage:
#   cd data_conversion/robotwin_data_lerobot
#   bash run_pipeline.sh
#   NUM_EPISODES=10 bash run_pipeline.sh      # override episode cap
#   DRY_RUN=1       bash run_pipeline.sh      # print commands only
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

NUM_EPISODES=${NUM_EPISODES:-}
DRY_RUN=${DRY_RUN:-0}

run() {
    echo ""
    echo ">>> $*"
    if [ "$DRY_RUN" = "0" ]; then "$@"; fi
}

# Pull the task list + merged repo id straight from config.py (single source of truth).
mapfile -t TASK_LINES < <(python - <<'PY'
from config import TASKS
for raw, repo in TASKS:
    print(f"{raw}\t{repo}")
PY
)
MERGED_REPO_ID=$(python -c "from config import MERGED_REPO_ID; print(MERGED_REPO_ID)")
SOURCE=$(python -c "from config import STATE_ACTION_SOURCE, STATE_DIM; print(f'{STATE_ACTION_SOURCE} ({STATE_DIM}-dim)')")

echo "=================================================="
echo " RoboTwin → LeRobot (+subtask)  |  tasks=${#TASK_LINES[@]}  source=${SOURCE}"
echo "=================================================="

# ── Step 1: per-task conversion ──────────────────────────────────────────────
for line in "${TASK_LINES[@]}"; do
    RAW="${line%%$'\t'*}"
    REPO="${line##*$'\t'}"
    echo ""
    echo "── Task: ${RAW} → ${REPO} ─────────────────────────"
    if [ -n "${NUM_EPISODES}" ]; then
        run python step1_convert_to_lerobot.py "${RAW}" "${REPO}" --num-episodes "${NUM_EPISODES}"
    else
        run python step1_convert_to_lerobot.py "${RAW}" "${REPO}"
    fi
done

# ── Step 3: merge ────────────────────────────────────────────────────────────
echo ""
echo "── Step 3: Merging datasets (parquet + mp4) ───────────"
run python step3_merge_datasets.py

# ── Step 2a: state/action stats → dataset_stats.json ─────────────────────────
echo ""
echo "── Step 2a: Computing dataset_stats.json ──────────────"
run python step2a_compute_norm_stats.py

# ── Step 2b: per-timestep delta-action stats → norm_stats_delta/ ─────────────
echo ""
echo "── Step 2b: Computing delta_mu / delta_sigma ──────────"
run python step2b_compute_delta_stats.py

# ── Step 4: validate ─────────────────────────────────────────────────────────
echo ""
echo "── Step 4: Validating merged dataset ──────────────────"
run python step4_validate_dataset.py --repo-id "${MERGED_REPO_ID}" --fast

echo ""
echo "=================================================="
echo " Pipeline complete → merged repo: ${MERGED_REPO_ID}"
echo "=================================================="
