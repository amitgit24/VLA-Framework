#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# RoboTwin → LeRobot full pipeline (direct conversion).
#
#   step1  raw RoboTwin HDF5 → per-task LeRobot dataset   (for every task in config.TASKS)
#   step3  merge per-task datasets → one multi-task dataset
#   step2  compute multi-task norm stats
#   step4  validate the merged dataset
#
# The task list, state/action source, cameras, fps and splits all come from
# config.py — this script only orchestrates.
#
# Usage:
#   cd examples/convert_robotwin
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
echo " RoboTwin → LeRobot  |  tasks=${#TASK_LINES[@]}  source=${SOURCE}"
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
echo "── Step 3: Merging datasets ───────────────────────────"
run python step3_merge_datasets.py

# ── Step 2: multi-task norm stats ────────────────────────────────────────────
echo ""
echo "── Step 2: Computing multi-task norm stats ────────────"
run python step2_compute_norm_stats.py

# ── Step 4: validate ─────────────────────────────────────────────────────────
echo ""
echo "── Step 4: Validating merged dataset ──────────────────"
run python step4_validate_dataset.py --repo-id "${MERGED_REPO_ID}" --fast

echo ""
echo "=================================================="
echo " Pipeline complete → merged repo: ${MERGED_REPO_ID}"
echo "=================================================="
