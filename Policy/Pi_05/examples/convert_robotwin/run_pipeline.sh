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

# Run every step inside the Pi_05 uv-managed .venv (same env as training/eval),
# so a fresh `clone → uv sync` gives one consistent pipeline. Override by
# exporting PY (e.g. PY=python to use the currently-active env instead).
PI05_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PY:-$PI05_ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then
    echo "Python not found at: $PY"
    echo "Build the env first:  cd $PI05_ROOT && GIT_LFS_SKIP_SMUDGE=1 uv sync"
    echo "(or use an existing env:  PY=python bash run_pipeline.sh)"
    exit 1
fi

run() {
    echo ""
    echo ">>> $*"
    if [ "$DRY_RUN" = "0" ]; then "$@"; fi
}

# Pull the task list + merged repo id straight from config.py (single source of truth).
mapfile -t TASK_LINES < <("$PY" - <<'PY'
from config import TASKS
for raw, repo in TASKS:
    print(f"{raw}\t{repo}")
PY
)
MERGED_REPO_ID=$("$PY" -c "from config import MERGED_REPO_ID; print(MERGED_REPO_ID)")
SOURCE=$("$PY" -c "from config import STATE_ACTION_SOURCE, STATE_DIM; print(f'{STATE_ACTION_SOURCE} ({STATE_DIM}-dim)')")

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
        run "$PY" step1_convert_to_lerobot.py "${RAW}" "${REPO}" --num-episodes "${NUM_EPISODES}"
    else
        run "$PY" step1_convert_to_lerobot.py "${RAW}" "${REPO}"
    fi
done

# ── Step 3: merge ────────────────────────────────────────────────────────────
echo ""
echo "── Step 3: Merging datasets ───────────────────────────"
run "$PY" step3_merge_datasets.py

# ── Step 2: multi-task norm stats ────────────────────────────────────────────
echo ""
echo "── Step 2: Computing multi-task norm stats ────────────"
run "$PY" step2_compute_norm_stats.py

# ── Step 4: validate ─────────────────────────────────────────────────────────
echo ""
echo "── Step 4: Validating merged dataset ──────────────────"
run "$PY" step4_validate_dataset.py --repo-id "${MERGED_REPO_ID}" --fast

echo ""
echo "=================================================="
echo " Pipeline complete → merged repo: ${MERGED_REPO_ID}"
echo "=================================================="
