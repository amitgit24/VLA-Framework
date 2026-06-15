#!/bin/bash
# Eval script for ABot on RoboTwin using single RoboTwin_ABot conda env (no server needed)
# Usage: bash run_eval_robotwin_abot.sh <task_name> [task_config] [seed] [gpu_id] [test_num]
# Example: bash run_eval_robotwin_abot.sh place_shoe demo_clean 0 0 10

ABOT_PATH=/mnt/3466ADC766AD8A66/ROBOTWIN/RoboTwin/policy/ABot-Manipulation
ROBOTWIN_PATH=/mnt/3466ADC766AD8A66/ROBOTWIN/RoboTwin
PYTHON=/home/rtx6000/miniconda3/envs/RoboTwin_ABot/bin/python

CHECKPOINT_PATH=$ABOT_PATH/checkpoint_robotwin/checkpoints/steps_125000_pytorch_model.pt
CKPT_NAME=steps_125000
RESULTS_DIR=/mnt/3466ADC766AD8A66/ROBOTWIN/RoboTwin/policy/ABot-Manipulation/eval_results/$CKPT_NAME
EVAL_FILES_PATH=$ABOT_PATH/examples/Robotwin/eval_files/parallel_eval
DEPLOY_POLICY_PATH=$EVAL_FILES_PATH/deploy_policy.yml

task_name=${1:-place_shoe}
task_config=${2:-demo_clean}
seed=${3:-0}
gpu_id=${4:-0}
test_num=${5:-10}

export CUDA_VISIBLE_DEVICES=${gpu_id}
export PYTHONPATH=$ROBOTWIN_PATH:$ABOT_PATH:$ABOT_PATH/vggt:$EVAL_FILES_PATH:${PYTHONPATH}
# Fix NVRTC library path so curobo JIT compilation works with CUDA 13.0
export LD_LIBRARY_PATH=/home/rtx6000/miniconda3/envs/RoboTwin_ABot/lib/python3.10/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH}

mkdir -p $RESULTS_DIR

echo "=== ABot RoboTwin Eval ==="
echo "Task:       $task_name"
echo "Config:     $task_config"
echo "Seed:       $seed"
echo "GPU:        $gpu_id"
echo "Test num:   $test_num"
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Results:    $RESULTS_DIR/$task_name/$task_config/"
echo "=========================="

cd $ROBOTWIN_PATH

PYTHONWARNINGS=ignore::UserWarning \
$PYTHON script/eval_policy.py --config $DEPLOY_POLICY_PATH \
    --overrides \
    --task_name ${task_name} \
    --task_config ${task_config} \
    --ckpt_setting ${CKPT_NAME} \
    --seed ${seed} \
    --policy_name model2robotwin_interface \
    --policy_ckpt_path ${CHECKPOINT_PATH} \
    --test_num ${test_num} \
    --eval_result_dir ${RESULTS_DIR}
