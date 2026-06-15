#!/bin/bash

export XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 # ensure GPU < 24G

policy_name=pi05
train_config_name=pi05_multi_task_full
model_name=full_training_10_task_50_episode_3
checkpoint_id=18000
seed=0
gpu_id=0

export CUDA_VISIBLE_DEVICES=${gpu_id}
echo -e "\033[33mgpu id (to use): ${gpu_id}\033[0m"

PYTHON=/home/user/RoboTwin/policy/pi05/.venv/bin/python
export PYTHONPATH="/home/user/RoboTwin/envs/curobo/src:${PYTHONPATH}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../.." # move to RoboTwin root

declare -A TASK_INSTRUCTIONS
TASK_INSTRUCTIONS["handover_block"]="Grasp the block in your left arm, pass it into the right, and place it onto the blue pad."
TASK_INSTRUCTIONS["adjust_bottle"]="Pick up the smooth bottle up from the table with the one arm and ensuring it stays head-up on the table."
TASK_INSTRUCTIONS["click_bell"]="Tap the top button on the bell with round base using one of the arm."
TASK_INSTRUCTIONS["grab_roller"]="Grasp the roller with smooth and shiny texture with both hand is kept on the table."
TASK_INSTRUCTIONS["lift_pot"]="Lift the round kitchen-pot with handles carefully using both the arms"
TASK_INSTRUCTIONS["open_laptop"]="Use one of the arm to open the laptop lid with foldable screen design"
TASK_INSTRUCTIONS["pick_diverse_bottles"]="Use both arms to pick up both the different bottles kept on the table."
TASK_INSTRUCTIONS["place_bread_skillet"]="Use the one arm to grab the bread and other to grab the handle of the skillet and put the bread into the skillet."
TASK_INSTRUCTIONS["place_burger_fries"]="Use left arms to place the hamburg with light brown top and use right arm to place the Golden fries into the tray."
TASK_INSTRUCTIONS["place_shoe"]="Grab the shoe with thick ribbed sole from the table with one of the arm and place it on the mat pointing leftward."

TASKS=(
    handover_block
    adjust_bottle
    click_bell
    grab_roller
    lift_pot
    open_laptop
    pick_diverse_bottles
    place_bread_skillet
    place_burger_fries
    place_shoe
)

task_config=demo_randomized
run_id="iteration_2"
results_base=/home/user/RoboTwin/policy/pi05/eval_results

for task_name in "${TASKS[@]}"; do
    instruction="${TASK_INSTRUCTIONS[$task_name]}"
    eval_dir="${results_base}/${train_config_name}/${checkpoint_id}/${task_name}/${run_id}"

    echo -e "\033[34m========================================\033[0m"
    echo -e "\033[34mTask: ${task_name}\033[0m"
    echo -e "\033[34mInstruction: ${instruction}\033[0m"
    echo -e "\033[34mSaving to: ${eval_dir}\033[0m"
    echo -e "\033[34m========================================\033[0m"

    ROBOTWIN_RT_DENOISER=none \
    PYTHONWARNINGS=ignore::UserWarning \
    "$PYTHON" script/eval_policy.py --config policy/$policy_name/deploy_policy.yml \
        --overrides \
        --task_name ${task_name} \
        --task_config ${task_config} \
        --train_config_name ${train_config_name} \
        --model_name ${model_name} \
        --ckpt_setting ${model_name} \
        --checkpoint_id ${checkpoint_id} \
        --seed ${seed} \
        --policy_name ${policy_name} \
        --custom_instruction "${instruction}" \
        --eval_result_dir "${eval_dir}"
done
