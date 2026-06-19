#!/bin/bash
### Single-task RoboTwin evaluation for your_policy.
###
### Usage:
###   bash "eval.sh" <model_path> [task_name] [ckpt_label] [gpu_id]
###     $1 model_path  checkpoint dir/file your get_model() loads (required)
###     $2 task_name   RoboTwin task (default: handover_block)
###     $3 ckpt_label  short label used in the result folder name (default: checkpoint)
###     $4 gpu_id      GPU index (default: 0)

# --- Resolve repo root name-agnostically: walk up to a dir holding Policy/ and
#     RoboTwin_Evaluation/, so this works in any clone/location. ---
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
_d="$SCRIPT_DIR"
while { [ ! -d "$_d/Policy" ] || [ ! -d "$_d/RoboTwin_Evaluation" ]; } && [ "$_d" != "/" ]; do
    _d="$(dirname "$_d")"
done
if [ "$_d" = "/" ]; then
    echo "ERROR: repo root (a dir with Policy/ and RoboTwin_Evaluation/) not found above $SCRIPT_DIR" >&2
    exit 1
fi
ACCENTURE_VLA_FRAMEWORK="$_d"

SIMULATION_EVAL_DIR="$SCRIPT_DIR"                              # this folder (contains deploy_policy.py)
ROBOTWIN_ROOT="${ACCENTURE_VLA_FRAMEWORK}/RoboTwin_Evaluation"

# --- Arguments ---
model_path=${1:-""}
task_name=${2:-"handover_block"}
ckpt=${3:-"checkpoint"}
gpu_id=${4:-0}

if [ -z "$model_path" ]; then
    echo -e "\033[31mERROR: model_path is required as \$1.\033[0m"
    echo "Usage: bash eval.sh <model_path> [task_name] [ckpt_label] [gpu_id]"
    exit 1
fi

# --- Run configuration ([TODO] adjust to your policy) ---
policy_name="deploy_policy"            # = deploy module filename (imported by eval_policy.py)
task_config="demo_randomized"          # demo_randomized (training dist) or demo_clean
test_num=20                            # episodes to evaluate
seed=42                                # reproducibility
# stats_path="${SIMULATION_EVAL_DIR}/data_stats/${task_name}"   # [TODO] point at your stats

# Results: eval_policy.py writes <eval_result_dir>/<task_name>/<task_config>/<timestamp>/
eval_result_dir="${SIMULATION_EVAL_DIR}/eval_results/${ckpt}"

# --- Launch ---
export CUDA_VISIBLE_DEVICES=${gpu_id}
# This folder is on PYTHONPATH so `import deploy_policy` resolves (folder name has a space).
export PYTHONPATH="${SIMULATION_EVAL_DIR}:${PYTHONPATH}"
echo -e "\033[33mgpu: ${gpu_id} | task: ${task_name} | ckpt: ${ckpt}\033[0m"
echo -e "\033[33mresults: ${eval_result_dir}\033[0m"

# Run from the RoboTwin_Evaluation root so `import envs.<task_name>` works.
cd "${ROBOTWIN_ROOT}"

PYTHONWARNINGS=ignore::UserWarning \
python script/eval_policy.py \
    --config "${SIMULATION_EVAL_DIR}/deploy_policy.yml" \
    --overrides \
    --task_name "${task_name}" \
    --task_config "${task_config}" \
    --ckpt_setting "${ckpt}" \
    --seed "${seed}" \
    --gpu_id "${gpu_id}" \
    --policy_name "${policy_name}" \
    --model_path "${model_path}" \
    --test_num "${test_num}" \
    --eval_result_dir "${eval_result_dir}"
    # [TODO] add your params: --stats_path "${stats_path}" --action_type "delta" ...
