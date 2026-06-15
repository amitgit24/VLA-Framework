#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# RoboTwin → LeRobot Full Pipeline
#
# Runs all 5 steps end-to-end for every task defined in pipeline_config.py,
# then merges the per-task datasets into one multi-task dataset and computes
# combined normalization statistics.
#
# Usage:
#   cd examples/pipeline_robotwin
#   bash run_pipeline.sh
#
#   # Or override episode count:
#   NUM_EPISODES=10 bash run_pipeline.sh
#
#   # Dry-run (skip actual conversion, just print commands):
#   DRY_RUN=1 bash run_pipeline.sh
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

NUM_EPISODES=${NUM_EPISODES:-50}
DRY_RUN=${DRY_RUN:-0}

run() {
    echo ""
    echo ">>> $*"
    if [ "$DRY_RUN" = "0" ]; then
        "$@"
    fi
}

# ── Task list (must match pipeline_config.py TASKS) ──────────────────────────
declare -a RAW_NAMES=(
    "handover_block"
    "adjust_bottle"
    "click_bell"
    "grab_roller"
    "lift_pot"
    "open_laptop"
    "pick_diverse_bottles"
    "place_bread_skillet"
    "place_burger_fries"
    "place_shoe"
)

declare -a REPO_IDS=(
    "handover_block_robotwin"
    "adjust_bottle_robotwin"
    "click_bell_robotwin"
    "grab_roller_robotwin"
    "lift_pot_robotwin"
    "open_laptop_robotwin"
    "pick_diverse_bottles_robotwin"
    "place_bread_skillet_robotwin"
    "place_burger_fries_robotwin"
    "place_shoe_robotwin"
)

NUM_TASKS=${#RAW_NAMES[@]}

echo "=================================================="
echo " RoboTwin Pipeline  |  tasks=${NUM_TASKS}  episodes=${NUM_EPISODES}"
echo "=================================================="

# ── Step 1 + 2 per task ───────────────────────────────────────────────────────
for i in $(seq 0 $((NUM_TASKS - 1))); do
    TASK="${RAW_NAMES[$i]}"
    REPO="${REPO_IDS[$i]}"

    echo ""
    echo "── Task: ${TASK} ──────────────────────────────────────"

    run python step1_process_raw.py "${TASK}" "${NUM_EPISODES}"
    run python step2_convert_to_lerobot.py "${TASK}" "${REPO}" \
        --num-episodes "${NUM_EPISODES}"
done

# ── Step 3: Per-task norm stats (optional — multi-task stats done in step 3 call below) ──
# Uncomment if you need per-task norm stats in addition to the combined ones.
# for REPO in "${REPO_IDS[@]}"; do
#     run python step3_compute_norm_stats.py --repo-id "${REPO}"
# done

# ── Step 4: Merge all tasks ───────────────────────────────────────────────────
echo ""
echo "── Step 4: Merging datasets ───────────────────────────"
run python step4_merge_datasets.py

# ── Step 3: Multi-task norm stats ─────────────────────────────────────────────
echo ""
echo "── Step 3: Computing multi-task norm stats ────────────"
run python step3_compute_norm_stats.py

# ── Step 5: Validate merged dataset ──────────────────────────────────────────
echo ""
echo "── Step 5: Validating merged dataset ──────────────────"
run python step5_validate_dataset.py --repo-id all_tasks_robotwin

echo ""
echo "=================================================="
echo " Pipeline complete."
echo "=================================================="
