#!/bin/bash
### Single-task evaluation — Qwen Action Expert (Behaviour-Code)
###
### Usage:
###   bash "eval_behaviour_code.sh" <model_path> [task_name] [ckpt_label] [gpu_id]
###
###   $1  model_path   path to checkpoint dir with model.safetensors,
###                    action_expert.pth, mixed_transform.pth
###   $2  task_name    RoboTwin task (default: handover_block)
###   $3  ckpt_label   short label used in result folders (default: checkpoint)
###   $4  gpu_id       GPU index (default: 0)
###
### Auto-resume: just re-run the same command to continue from last completed seed.
### Force fresh start: FRESH_START=1 bash eval_behaviour_code.sh ...

# ---------------------------------------------------------------------------
# Resolve Accenture_Project root from this script's location.
# This script lives at: <Accenture_Project>/Policy/QWEN_Action_expert/inference/
#                       Simulation_eval/Qwen_.../eval script/eval_behaviour_code.sh
# Walk up from $0 until we find a directory named Accenture_Project.
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
_d="$SCRIPT_DIR"
while [ "$(basename "$_d")" != "Accenture_Project" ] && [ "$_d" != "/" ]; do
    _d="$(dirname "$_d")"
done
if [ "$_d" = "/" ]; then
    echo "ERROR: Could not find Accenture_Project in parent directories of $SCRIPT_DIR" >&2
    exit 1
fi
ACCENTURE_PROJECT="$_d"

SIMULATION_EVAL_DIR="${ACCENTURE_PROJECT}/Policy/QWEN_Action_expert/inference/Simulation_eval"
EVAL_CODE_DIR="${SIMULATION_EVAL_DIR}/Qwen_action_expert_behaviour_code/eval code"
EVAL_SCRIPT_DIR="${SIMULATION_EVAL_DIR}/Qwen_action_expert_behaviour_code/eval script"
STATS_BASE="${SIMULATION_EVAL_DIR}/data_stats"
ROBOTWIN_ROOT="${ACCENTURE_PROJECT}/RoboTwin_Evaluation"

export QWEN_PRETRAIN_ROOT="${ACCENTURE_PROJECT}/Policy/QWEN_Action_expert"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.4

# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------
model_path=${1:-""}
task_name=${2:-"handover_block"}
ckpt=${3:-"checkpoint"}
gpu_id=${4:-0}

if [ -z "$model_path" ]; then
    echo -e "\033[31mERROR: model_path is required as \$1.\033[0m"
    echo "Usage: bash eval_behaviour_code.sh <model_path> [task_name] [ckpt_label] [gpu_id]"
    exit 1
fi

# ---------------------------------------------------------------------------
# Run configuration
# ---------------------------------------------------------------------------
policy_name="deploy_policy_behaviour_code"
model_used="Qwen_action_expert_behaviour_code"
run_id="run_layer28_action_expert"
run_i="1_iteration"
task_config="demo_randomized"
seed=42
gpu_id=${4:-0}
attn_layer=28

action_expert_path="${model_path}/action_expert.pth"
mixed_transform_path="${model_path}/mixed_transform.pth"

# Use per-task stats if they exist, else fall back to handover_block stats.
if [ -d "${STATS_BASE}/Robotwin_${task_name}/norm_stats_delta" ]; then
    stats_path="${STATS_BASE}/Robotwin_${task_name}/norm_stats_delta"
else
    stats_path="${STATS_BASE}/Robotwin_handover_block/norm_stats_delta"
fi

eval_result_dir="${SIMULATION_EVAL_DIR}/eval_result/${model_used}/${run_id}/${ckpt}/${task_name}/${run_i}"
extra_eval_info="Qwen Action Expert — frozen VLM + FM action expert. ckpt=${ckpt}, task=${task_name}"

use_soft_inpainting="False"
use_cubic_spline="False"
use_gripper_correction="False"
fixed_subtask=""
test_num=20

# ---------------------------------------------------------------------------
# Auto-resume: continue from the last completed seed if a table exists
# ---------------------------------------------------------------------------
_table="${eval_result_dir}/_episode_results_table.md"
resume_seed=""
if [ "${FRESH_START:-0}" != "1" ] && [ -f "$_table" ]; then
    _last_seed=$(grep "^|" "$_table" | grep -v "Episode\|---" | tail -1 | awk -F'|' '{gsub(/ /,"",$3); print $3}')
    if [ -n "$_last_seed" ]; then
        resume_seed="$_last_seed"
        echo -e "\033[33m[AUTO-RESUME] Found prior results — resuming from seed ${_last_seed}.\033[0m"
    fi
fi

# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------
export CUDA_VISIBLE_DEVICES=${gpu_id}
echo -e "\033[33mgpu: ${gpu_id}  |  task: ${task_name}  |  ckpt: ${ckpt}\033[0m"
echo -e "\033[33mstats: ${stats_path}\033[0m"
echo -e "\033[33mresults: ${eval_result_dir}\033[0m"

# PYTHONPATH includes the eval code dir so `import deploy_policy_behaviour_code` works.
export PYTHONPATH="${EVAL_CODE_DIR}:${PYTHONPATH}"

# Run from the RoboTwin_Evaluation repo root so script/eval_policy.py is found.
cd "${ROBOTWIN_ROOT}"

ROBOTWIN_RT_DENOISER=none \
PYTHONWARNINGS=ignore::UserWarning \
python script/eval_policy.py \
    --config "${EVAL_SCRIPT_DIR}/deploy_policy_behaviour_code.yml" \
    --overrides \
    --task_name "${task_name}" \
    --task_config "${task_config}" \
    --model_path "${model_path}" \
    --attn_layer "${attn_layer}" \
    --ckpt_setting "checkpoint_eval" \
    --seed "${seed}" \
    --gpu_id "${gpu_id}" \
    --policy_name "${policy_name}" \
    --model_used "${model_used}" \
    --ckpt "${ckpt}" \
    --run_id "${run_id}" \
    --eval_result_dir "${eval_result_dir}" \
    --extra_eval_info "${extra_eval_info}" \
    --use_soft_inpainting "${use_soft_inpainting}" \
    --use_cubic_spline "${use_cubic_spline}" \
    --use_gripper_correction "${use_gripper_correction}" \
    --stats_path "${stats_path}" \
    --test_num "${test_num}" \
    --action_expert_path "${action_expert_path}" \
    --mixed_transform_path "${mixed_transform_path}" \
    --fixed_subtask "${fixed_subtask}" \
    --resume_seed "${resume_seed}"
