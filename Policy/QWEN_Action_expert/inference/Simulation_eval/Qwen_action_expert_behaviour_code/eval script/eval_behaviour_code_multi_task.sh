#!/bin/bash
### Multi-task evaluation — Qwen Action Expert (Behaviour-Code)
### Evaluates one checkpoint across all tasks sequentially, 20 runs each.
###
### Usage:
###   bash "eval_behaviour_code_multi_task.sh" <model_path> [ckpt_label] [gpu_id]
###
###   $1  model_path   path to checkpoint dir with model.safetensors,
###                    action_expert.pth, mixed_transform.pth
###   $2  ckpt_label   short label for result folder names (default: checkpoint)
###   $3  gpu_id       GPU index (default: 0)
###
### Resume timed-out task:  RESUME_SEED=<last_seed> bash eval_behaviour_code_multi_task.sh ...
### Override task timeout:  TASK_TIMEOUT=3600 bash eval_behaviour_code_multi_task.sh ...

# ---------------------------------------------------------------------------
# Resolve Accenture_Project root from this script's location.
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
ckpt=${2:-"checkpoint"}
gpu_id=${3:-0}

if [ -z "$model_path" ]; then
    echo -e "\033[31mERROR: model_path is required as \$1.\033[0m"
    echo "Usage: bash eval_behaviour_code_multi_task.sh <model_path> [ckpt_label] [gpu_id]"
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
attn_layer=28

action_expert_path="${model_path}/action_expert.pth"
mixed_transform_path="${model_path}/mixed_transform.pth"

use_soft_inpainting="True"
use_cubic_spline="False"
use_gripper_correction="True"
fixed_subtask=""
test_num=20

TASK_TIMEOUT=${TASK_TIMEOUT:-4800}
resume_seed=${RESUME_SEED:-""}

# ---------------------------------------------------------------------------
# Launch setup
# ---------------------------------------------------------------------------
export CUDA_VISIBLE_DEVICES=${gpu_id}
export PYTHONPATH="${EVAL_CODE_DIR}:${PYTHONPATH}"
cd "${ROBOTWIN_ROOT}"

# ---------------------------------------------------------------------------
# Task list
# ---------------------------------------------------------------------------
TASK_NAMES=(
    "adjust_bottle"
    "handover_block"
    "grab_roller"
    "lift_pot"
    "click_bell"
    "pick_diverse_bottles"
    "open_laptop"
    "place_shoe"
    "place_burger_fries"
    "place_bread_skillet"
    "beat_block_hammer"
    "blocks_ranking_rgb"
    "blocks_ranking_size"
    "click_alarmclock"
    "dump_bin_bigbin"
    "handover_mic"
    "hanging_mug"
    "move_can_pot"
    "move_pillbottle_pad"
    "move_playingcard_away"
    "move_stapler_pad"
    "open_microwave"
    "pick_dual_bottles"
    "place_bread_basket"
    "place_can_basket"
    "place_cans_plasticbox"
    "place_container_plate"
    "place_dual_shoes"
    "place_empty_cup"
    "place_fan"
    "place_mouse_pad"
    "place_object_basket"
    "place_object_scale"
    "place_object_stand"
    "place_phone_stand"
    "press_stapler"
    "put_bottles_dustbin"
    "put_object_cabinet"
    "rotate_qrcode"
    "scan_object"
    "shake_bottle"
    "shake_bottle_horizontally"
    "stack_blocks_three"
    "stack_blocks_two"
    "stack_bowls_three"
    "stack_bowls_two"
    "stamp_seal"
    "turn_switch"
)

# Per-task instructions (sourced from training parquet files)
INSTRS_adjust_bottle=("Pick up the smooth bottle up from the table with the one arm and ensuring it stays head-up on the table.")
INSTRS_beat_block_hammer=("Take the grippy handle of the hammer using the one of the arm, and hit the block.")
INSTRS_blocks_ranking_rgb=("Arrange red block, green block, and blue block side by side, starting with red block on the left, green in the middle and blue in the right.")
INSTRS_blocks_ranking_size=("Arrange the three blocks in the order of their size, from small size block to the right end, medium in the middle and the biggest size block on the left end.")
INSTRS_click_alarmclock=("Click the top center of the round square-shaped alarm clock")
INSTRS_click_bell=("Tap the top button on the bell with round base using one of the arm.")
INSTRS_dump_bin_bigbin=("Use arm to grab the small trash-bin on the table, and dump the content on the big bin on the left")
INSTRS_grab_roller=("Grasp the roller with smooth and shiny texture with both hand is kept on the table.")
INSTRS_handover_block=("Grasp the block in your left arm, pass it into the right, and place it onto the blue pad.")
INSTRS_handover_mic=("Use one arm to pick up the microphone with rounded mesh head and transfer it to the other.")
INSTRS_hanging_mug=("Pick the smooth ceramic mug using your left arm, turn it, set it on the table, and hang it on the metallic rack with smooth finish with the right arm.")
INSTRS_lift_pot=("Lift the round kitchen-pot with handles carefully using both the arms" "Use both the arms in coordination to grab the handles of the round kitchen-pot placed on the table and lift it up")
INSTRS_move_can_pot=("Lift the cylindrical container filled with sauce, and place it by the medium-sized kitchen-pot")
INSTRS_move_pillbottle_pad=("Use one of the hand to pick and place the cylindrical bottle onto the blue pad.")
INSTRS_move_playingcard_away=("Move the playing-cards box as seen on the table outward either left or right.")
INSTRS_move_stapler_pad=("Use one arm to lift the small handheld stapler and place it onto the mat")
INSTRS_open_laptop=("Use the right arm to open the laptop with foldable screen design.")
INSTRS_open_microwave=("Grab the handle and open the microwave gate/door.")
INSTRS_pick_diverse_bottles=("Use both arms to pick up both the different bottles kept on the table.")
INSTRS_pick_dual_bottles=("Use both arms to pick up both the bottles kept on the table.")
INSTRS_place_bread_basket=("Use one arm to grab the bread loaf and place it gently into the basket on the table.")
INSTRS_place_bread_skillet=("Use the one arm to grab the bread and other to grab the handle of the skillet and put the bread on to the skillet")
INSTRS_place_burger_fries=("Use left arms to place the hamburg with light brown top and use right arm to place the Golden fries in red carton box on the tray for carrying items.")
INSTRS_place_can_basket=("Grab the lightweight cylindrical metal can, drop it in the yellow rectangular basket with dual grips, and lift the yellow rectangular basket.")
INSTRS_place_cans_plasticbox=("Take both the red cylindrical can placed on left and right of plastic box and place them in the plastic box safely.")
INSTRS_place_container_plate=("Pick up the cup with round base and place it on to the round plate")
INSTRS_place_dual_shoes=("Arrange both the shoes inside the cardboard shoe box, such that their tips point leftward direction.")
INSTRS_place_empty_cup=("Pick up the cylindrical cup and drop it on the round coaster on the table.")
INSTRS_place_fan=("With the left arm, grab the rounded fan with central handle and position it on the olive mat facing the robot")
INSTRS_place_mouse_pad=("Hold the computer mouse and carefully place it on the cyan mat.")
INSTRS_place_object_basket=("Use one arm to grab the rectangular playing cards case with patterns on it, place it in the oval basket.")
INSTRS_place_object_scale=("Grab the object with one of the arm and put it on the electronic scale with digital screen")
INSTRS_place_object_stand=("Use one arm to pick up the object from the table and place it upright onto the stand.")
INSTRS_place_phone_stand=("Lift the compact rectangular phone and put it onto the light brown phone stand for holding phones.")
INSTRS_place_shoe=("Grab the shoe with thick ribbed sole from the table with one of the arm and place it on the mat pointing leftward." "Pick up the shoe from the table with one of the arm and rotate it to point left and place it on the mat.")
INSTRS_press_stapler=("Position the arm above the stapler and slowly press on the stapler")
INSTRS_put_bottles_dustbin=("Take all the bottles on the table sequentially and drop them in the dustbin with lid.")
INSTRS_put_object_cabinet=("Pull the light wood cabinet drawer open with one arm and transfer the object into it with the other arm.")
INSTRS_rotate_qrcode=("Take the rectangular plastic payment sign, raise it, and rotate the qr-code to face you.")
INSTRS_scan_object=("Take the black scanner with blue scanning area with one arm, grab and hold the object with the other arm, and scan it.")
INSTRS_shake_bottle=("Grab the bottle kept on the table, and then shake it.")
INSTRS_shake_bottle_horizontally=("Grab the horizontally lying bottle to lift it up and shake it horizontally.")
INSTRS_stack_blocks_three=("Grab red block, set it in the center, then bring the green block to stack over it and at last stack the blue block over the green block.")
INSTRS_stack_blocks_two=("Grab red block, set it in the center, then bring the green block and stack it on the red.")
INSTRS_stack_bowls_three=("Stack all the three bowls sequentially at the center of the table.")
INSTRS_stack_bowls_two=("Pick the ceramic bowl with earthy brown trim, position on the table, and place the second bowl over it.")
INSTRS_stamp_seal=("Pick up the seal carefully and press it onto the pink plate")
INSTRS_turn_switch=("Use one of the hand to turn on the switch carefully")

# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------
total_tasks=${#TASK_NAMES[@]}
echo -e "\033[36mEvaluating ${total_tasks} tasks | ckpt=${ckpt} | gpu=${gpu_id}\033[0m"

for i in "${!TASK_NAMES[@]}"; do
    task_name="${TASK_NAMES[$i]}"
    task_num=$((i + 1))

    instrs_var="INSTRS_${task_name}[@]"
    task_instrs=("${!instrs_var}")
    num_instrs=${#task_instrs[@]}
    rand_idx=$(( RANDOM % num_instrs ))
    custom_instruction="${task_instrs[$rand_idx]}"

    if [ -d "${STATS_BASE}/Robotwin_${task_name}/norm_stats_delta" ]; then
        stats_path="${STATS_BASE}/Robotwin_${task_name}/norm_stats_delta"
    else
        stats_path="${STATS_BASE}/Robotwin_handover_block/norm_stats_delta"
    fi

    eval_result_dir="${SIMULATION_EVAL_DIR}/eval_results/${model_used}/${run_id}/${ckpt}/${task_name}/${run_i}"
    extra_eval_info="Qwen Action Expert — frozen VLM + FM action expert. ckpt=${ckpt}, task=${task_name}"

    echo ""
    echo -e "\033[36m================================================================\033[0m"
    echo -e "\033[36m  Task ${task_num}/${total_tasks}: ${task_name}\033[0m"
    echo -e "\033[36m  Instruction [${rand_idx}]: ${custom_instruction}\033[0m"
    echo -e "\033[36m  Stats: ${stats_path}\033[0m"
    echo -e "\033[36m  Results: ${eval_result_dir}\033[0m"
    echo -e "\033[36m  Timeout: ${TASK_TIMEOUT}s\033[0m"
    echo -e "\033[36m================================================================\033[0m"

    _eval_args=(
        --task_name "${task_name}"
        --task_config "${task_config}"
        --model_path "${model_path}"
        --attn_layer "${attn_layer}"
        --ckpt_setting "checkpoint_eval"
        --seed "${seed}"
        --gpu_id "${gpu_id}"
        --policy_name "${policy_name}"
        --model_used "${model_used}"
        --ckpt "${ckpt}"
        --run_id "${run_id}"
        --eval_result_dir "${eval_result_dir}"
        --extra_eval_info "${extra_eval_info}"
        --use_soft_inpainting "${use_soft_inpainting}"
        --use_cubic_spline "${use_cubic_spline}"
        --use_gripper_correction "${use_gripper_correction}"
        --custom_instruction "${custom_instruction}"
        --stats_path "${stats_path}"
        --test_num "${test_num}"
        --action_expert_path "${action_expert_path}"
        --mixed_transform_path "${mixed_transform_path}"
        --fixed_subtask "${fixed_subtask}"
    )

    timeout --kill-after=30s "${TASK_TIMEOUT}s" \
    env ROBOTWIN_RT_DENOISER=none \
        PYTHONWARNINGS=ignore::UserWarning \
        EPISODE_TIMEOUT="${EPISODE_TIMEOUT:-600}" \
    python script/eval_policy.py \
        --config "${EVAL_SCRIPT_DIR}/deploy_policy_behaviour_code.yml" \
        --overrides "${_eval_args[@]}" --resume_seed "${resume_seed}"

    exit_code=$?

    if [ $exit_code -eq 124 ]; then
        echo -e "\033[31m[TIMEOUT] '${task_name}' killed after ${TASK_TIMEOUT}s — attempting auto-resume.\033[0m"
        _table="${eval_result_dir}/_episode_results_table.md"
        _last_seed=""
        if [ -f "$_table" ]; then
            _last_seed=$(grep "^|" "$_table" | grep -v "Episode\|---" | tail -1 | awk -F'|' '{gsub(/ /,"",$3); print $3}')
        fi
        if [ -n "$_last_seed" ]; then
            echo -e "\033[33m[AUTO-RESUME] Last seed: ${_last_seed}. Re-running '${task_name}'...\033[0m"
            timeout --kill-after=30s "${TASK_TIMEOUT}s" \
            env ROBOTWIN_RT_DENOISER=none \
                PYTHONWARNINGS=ignore::UserWarning \
                EPISODE_TIMEOUT="${EPISODE_TIMEOUT:-600}" \
            python script/eval_policy.py \
                --config "${EVAL_SCRIPT_DIR}/deploy_policy_behaviour_code.yml" \
                --overrides "${_eval_args[@]}" --resume_seed "${_last_seed}"
            exit_code=$?
        else
            echo -e "\033[31m[AUTO-RESUME] No results table — cannot resume '${task_name}'. Skipping.\033[0m"
        fi
    fi

    if [ $exit_code -eq 124 ]; then
        echo -e "\033[31m[TIMEOUT] '${task_name}' timed out again. Moving on.\033[0m"
    elif [ $exit_code -ne 0 ]; then
        echo -e "\033[31m[WARNING] '${task_name}' exited with code ${exit_code}. Continuing.\033[0m"
    else
        echo -e "\033[32m[DONE] '${task_name}' completed successfully.\033[0m"
    fi
done

echo ""
echo -e "\033[32m================================================================\033[0m"
echo -e "\033[32m  All ${total_tasks} tasks evaluated.\033[0m"
echo -e "\033[32m  Results: ${SIMULATION_EVAL_DIR}/eval_results/${model_used}/${run_id}/${ckpt}/\033[0m"
echo -e "\033[32m================================================================\033[0m"
