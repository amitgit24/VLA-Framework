#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# RoboTwin evaluation for the in-repo π0.5 policy (Policy/Pi_05).
#
# Eval is driven by the lane (Pi_05/robotwin_lanes.py): the active lane decides
# the state encoding + take_action control space, matching whatever the data was
# converted/trained with. The policy is loaded directly from THIS repo via
# Pi_05/inference/simualation_inference/deploy_policy.py (no external pi_model).
#
# RoboTwin imports the policy as `import Pi_05` (Policy/ is on its sys.path), so
# Pi_05/__init__.py re-exports get_model/eval/reset_model.
# ─────────────────────────────────────────────────────────────────────────────
set -e

export XLA_PYTHON_CLIENT_MEM_FRACTION=0.4   # keep JAX GPU mem < ~24G

# Repo root derived from this script's location — name-agnostic, works in any
# clone (default clone folder: accenture_vla_framework). Walk up to the dir
# containing Policy/ and RoboTwin_Evaluation/.
ACCENTURE_VLA_FRAMEWORK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
while { [ ! -d "$ACCENTURE_VLA_FRAMEWORK/Policy" ] || [ ! -d "$ACCENTURE_VLA_FRAMEWORK/RoboTwin_Evaluation" ]; } && [ "$ACCENTURE_VLA_FRAMEWORK" != "/" ]; do
    ACCENTURE_VLA_FRAMEWORK="$(dirname "$ACCENTURE_VLA_FRAMEWORK")"
done

# ── EDIT THESE ───────────────────────────────────────────────────────────────
ROBOTWIN_ROOT=${ACCENTURE_VLA_FRAMEWORK}/RoboTwin_Evaluation     # RoboTwin harness (has script/eval_policy.py)
PI05_DIR=${ACCENTURE_VLA_FRAMEWORK}/Policy/Pi_05                  # the policy used for eval

# Python env MUST have BOTH the RoboTwin sim (sapien) AND openpi + pi05 deps.
# `uv sync` (see Pi_05/README §1) builds Policy/Pi_05/.venv with both openpi and
# sapien. It does NOT include curobo — clone + `pip install -e` it into this same
# .venv per README §1.2 before running eval.
PYTHON=${PI05_DIR}/.venv/bin/python

# Checkpoint location — "up to the checkpoint": set the base, then pick model + step.
CHECKPOINT_ROOT=${PI05_DIR}/checkpoints                  # base dir holding <config>/<model>/<step>
train_config_name=pi05_multi_task_full
model_name=full_training_10_task_50_episode_3
checkpoint_id=18000                                      # ← choose the step to evaluate

policy_name=Pi_05
task_config=demo_randomized
run_id="iteration_1"
seed=0
gpu_id=0
# ─────────────────────────────────────────────────────────────────────────────

checkpoint_dir="${CHECKPOINT_ROOT}/${train_config_name}/${model_name}/${checkpoint_id}"
config_yml="${PI05_DIR}/inference/simualation_inference/deploy_policy.yml"
results_base="${PI05_DIR}/eval_results"

export CUDA_VISIBLE_DEVICES=${gpu_id}
echo -e "\033[33mgpu: ${gpu_id}\033[0m"
echo -e "\033[33mcheckpoint: ${checkpoint_dir}\033[0m"

cd "${ROBOTWIN_ROOT}"

# ── Custom per-task instructions ──────────────────────────────────────────────
# TASK_INSTRUCTIONS below is passed to eval_policy.py as --custom_instruction, which
# deploy_policy.py forwards as Pi05Policy's `default_instruction`. The text for each
# task here comes from the curated mapping in
#   Dataset/raw_data/task_instruction_map.txt
# (see Dataset/raw_data/README.md and Pi_05/README.md for how those instructions were
# curated). If a task has NO entry here, the intent is for its instruction to resolve
# to None so the policy falls back to RoboTwin's own auto-generated task instruction
# (TASK_ENV.get_instruction() in deploy_policy.py) instead of a custom one.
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

for task_name in "${TASKS[@]}"; do
    instruction="${TASK_INSTRUCTIONS[$task_name]}"
    eval_dir="${results_base}/${train_config_name}/${checkpoint_id}/${task_name}/${run_id}"

    echo -e "\033[34m======================================== ${task_name}\033[0m"
    echo -e "\033[34mInstruction: ${instruction}\033[0m"
    echo -e "\033[34mSaving to:   ${eval_dir}\033[0m"

    ROBOTWIN_RT_DENOISER=none \
    PYTHONWARNINGS=ignore::UserWarning \
    "$PYTHON" script/eval_policy.py --config "${config_yml}" \
        --overrides \
        --task_name ${task_name} \
        --task_config ${task_config} \
        --train_config_name ${train_config_name} \
        --model_name ${model_name} \
        --ckpt_setting ${model_name} \
        --checkpoint_id ${checkpoint_id} \
        --checkpoint_dir "${checkpoint_dir}" \
        --seed ${seed} \
        --policy_name ${policy_name} \
        --custom_instruction "${instruction}" \
        --eval_result_dir "${eval_dir}"
done
