#!/bin/bash
### Driver: raw RoboTwin -> your format, for all tasks in config.py.
###
### Usage:
###   bash run_pipeline.sh                # all tasks (config.TASKS / EPISODES_PER_TASK)
###   NUM_EPISODES=10 bash run_pipeline.sh   # cap episodes per task
###
### Fill in the [TODO] steps (merge / stats / validate) for your format.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

NUM_EPISODES="${NUM_EPISODES:-}"
ep_arg=()
[ -n "$NUM_EPISODES" ] && ep_arg=(--num-episodes "$NUM_EPISODES")

echo "== step1: convert all tasks =="
python step1_convert.py "${ep_arg[@]}"

# echo "== step_merge: per-task datasets -> merged dataset (global instruction registry) =="
# python step_merge.py                       # [TODO]

# echo "== step_stats: normalization stats (state/action; deltas if used) =="
# python step_stats.py                       # [TODO]

# echo "== step_validate: images decode, shapes + instructions consistent =="
# python step_validate.py                    # [TODO]

echo "Done. Converted dataset under the OUTPUT_ROOT set in config.py."
