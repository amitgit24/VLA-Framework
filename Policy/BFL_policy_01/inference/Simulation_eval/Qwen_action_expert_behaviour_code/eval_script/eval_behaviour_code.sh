#!/bin/bash
### Single-task evaluation — BFl_policy01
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
# Resolve the repo root from this script's location — name-agnostic, so it works
# in any clone (default clone folder: accenture_vla_framework) or location.
# Walk up until we find the dir containing Policy/ and RoboTwin_Evaluation/.
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
_d="$SCRIPT_DIR"
while { [ ! -d "$_d/Policy" ] || [ ! -d "$_d/RoboTwin_Evaluation" ]; } && [ "$_d" != "/" ]; do
    _d="$(dirname "$_d")"
done
if [ "$_d" = "/" ]; then
    echo "ERROR: Could not find repo root (a dir with Policy/ and RoboTwin_Evaluation/) above $SCRIPT_DIR" >&2
    exit 1
fi
ACCENTURE_VLA_FRAMEWORK="$_d"

SIMULATION_EVAL_DIR="${ACCENTURE_VLA_FRAMEWORK}/Policy/BFL_policy_01/inference/Simulation_eval"
EVAL_CODE_DIR="${SIMULATION_EVAL_DIR}/Qwen_action_expert_behaviour_code/eval_code"
EVAL_SCRIPT_DIR="${SIMULATION_EVAL_DIR}/Qwen_action_expert_behaviour_code/eval_script"
STATS_BASE="${SIMULATION_EVAL_DIR}/data_stats"
ROBOTWIN_ROOT="${ACCENTURE_VLA_FRAMEWORK}/RoboTwin_Evaluation"

export QWEN_PRETRAIN_ROOT="${ACCENTURE_VLA_FRAMEWORK}/Policy/BFL_policy_01"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.4

# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------
model_path=${1:-"/mnt/3466ADC766AD8A66/Accenture_Project/Policy/BFL_policy_01/checkpoints/temp_testing/checkpoint-6000-full"}                ## input the model path here
task_name=${2:-"handover_block"}   ## input the task name here
ckpt=${3:-"checkpoint-10000-full"}          ## input the ckpt label here
gpu_id=${4:-0}                   ## input the gpu id here

if [ -z "$model_path" ]; then
    echo -e "\033[31mERROR: model_path is required as \$1.\033[0m"
    echo "Usage: bash eval_behaviour_code.sh <model_path> [task_name] [ckpt_label] [gpu_id]"
    exit 1
fi

# ---------------------------------------------------------------------------
# Run configuration
# ---------------------------------------------------------------------------
policy_name="deploy_policy_behaviour_code"               ## 
model_used="BFL_policy_01"
run_id="Experiment_01"                                   ## model id
run_i="1_iteration"                                      ##  
task_config="demo_randomized"                            ## task config ( two option :demo_randomized ( this data is provided for training) , demo_clean)
test_num=20                                              ## number of episodes to evaluate your task.                  

seed=42                                                  ## seed for reproducibility
gpu_id=${4:-0}                                           ## gpu id
attn_layer=28                                            ## not to change the attn layer

action_expert_path="${model_path}/action_expert.pth"
mixed_transform_path="${model_path}/mixed_transform.pth"

# ---------------------------------------------------------------------------
# NOTE — custom instruction: if the checkpoint was trained on the custom
# instructions curated in Dataset/raw_data/task_instruction_map.txt (see
# Dataset/raw_data/README.md), set `custom_instruction` in
# deploy_policy_behaviour_code.yml by hand to match this run's task_name — it
# must match what the model saw during training. Leave it "" there to let
# RoboTwin decide the instruction itself instead of a custom one.
# ---------------------------------------------------------------------------

# Use per-task stats
if [ -d "${STATS_BASE}/Robotwin_stats/norm_stats_delta" ]; then
    stats_path="${STATS_BASE}/Robotwin_stats/norm_stats_delta"
else
    echo -e "\033[31mERROR: Task ${task_name} does not have per-task stats. Please run `generate_stats_per_task.py` first.\033[0m"
    exit 1
fi


## task results save directory
eval_result_dir="${SIMULATION_EVAL_DIR}/eval_result/${model_used}/${run_id}/${ckpt}/${task_name}/${run_i}"
extra_eval_info="Qwen Action Expert — frozen VLM + FM action expert. ckpt=${ckpt}, task=${task_name}"



## inference model configurations : they are for experimentation purpose, if you want to change them, you can change them in the config file
use_soft_inpainting="False"
use_cubic_spline="False"
use_gripper_correction="False"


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

# PYTHONPATH includes the eval_code dir so `import deploy_policy_behaviour_code` works.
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
