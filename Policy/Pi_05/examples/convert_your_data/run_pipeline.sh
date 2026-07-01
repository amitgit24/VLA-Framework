#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# convert_your_data — full pipeline driver.
#
#   step1  any source (via adapter) → per-task LeRobot dataset(s)
#   step3  merge → one multi-task dataset      (only if output_mode == "combined")
#   step2  compute state/action norm stats
#   step4  validate
#
# Everything is driven by a config JSON produced by 0_setup_wizard.py.
#
# Usage:
#   python 0_setup_wizard.py                  # → my_dataset_config.json
#   bash run_pipeline.sh my_dataset_config.json
#   DRY_RUN=1 bash run_pipeline.sh my_dataset_config.json
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

CONFIG="${1:-my_dataset_config.json}"
DRY_RUN=${DRY_RUN:-0}

# Run every step inside the Pi_05 uv-managed .venv (same env as training/eval),
# so a fresh `clone → uv sync` gives one consistent pipeline. Override by
# exporting PY (e.g. PY=python to use the currently-active env instead).
PI05_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PY:-$PI05_ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then
    echo "Python not found at: $PY"
    echo "Build the env first:  cd $PI05_ROOT && GIT_LFS_SKIP_SMUDGE=1 uv sync"
    echo "(or use an existing env:  PY=python bash run_pipeline.sh $CONFIG)"
    exit 1
fi

run() {
    echo ""
    echo ">>> $*"
    if [ "$DRY_RUN" = "0" ]; then "$@"; fi
}

if [ ! -f "$CONFIG" ]; then
    echo "Config not found: $CONFIG  (run: python 0_setup_wizard.py)"
    exit 1
fi

OUTPUT_MODE=$("$PY" -c "from config_schema import DatasetConfig; print(DatasetConfig.load('$CONFIG').output_mode)")

echo "=================================================="
echo " convert_your_data  |  config=$CONFIG  mode=$OUTPUT_MODE"
echo "=================================================="

run "$PY" step1_convert_to_lerobot.py --config "$CONFIG"

if [ "$OUTPUT_MODE" = "combined" ]; then
    run "$PY" step3_merge_datasets.py --config "$CONFIG"
fi

run "$PY" step2_compute_norm_stats.py --config "$CONFIG"
run "$PY" step4_validate_dataset.py   --config "$CONFIG" --fast

echo ""
echo "=================================================="
echo " Pipeline complete."
echo "=================================================="
