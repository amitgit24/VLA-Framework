#!/usr/bin/env python3
"""Real-robot inference for BFL_policy_01 (Qwen3-VL + flow-matching Action Expert).

This is the **Pipeline B** deployment runner: a finetuned checkpoint drives YOUR
real robot. It mirrors the tested RoboTwin simulation-eval loop
(`inference/Simulation_eval/.../deploy_policy_behaviour_code.py`) exactly — same
model class, same subtask generation, same flow-matching denoise, same
soft-inpainting / gripper-correction behaviour — with the simulator replaced by
your hardware.

You only fill in THREE hardware functions (marked `TODO` below):

    read_cameras() -> [head_rgb, left_wrist_rgb, right_wrist_rgb]  # each HWC uint8 RGB
    read_state()   -> np.ndarray, shape (14,), float32             # current joints + grippers
    send_action(a) -> None                                         # apply one 14-dim command

State / action layout (14-dim dual-arm, same as training):
    [ L_j1..L_j6, L_gripper,  R_j1..R_j6, R_gripper ]
Grippers are columns 6 and 13 (0.0 = closed, 1.0 = open after correction).

Run in the SAME conda env you trained in:  conda activate qwen3vl

Usage:
    python deploy_real_robot.py \
        --checkpoint /abs/path/to/checkpoints/qwen_action_expert_frozen_vlm/checkpoint-XXXXX \
        --stats-dir  /abs/path/to/<dataset>/norm_stats_delta \
        --instruction "pick up the block and hand it over"

The checkpoint dir must contain: model.safetensors, action_expert.pth,
mixed_transform.pth. `--stats-dir` is the dataset's norm_stats_delta/ folder
(action_correlation_cholesky.npy, delta_mu.npy, delta_sigma.npy); its parent
should hold dataset_stats.json. These are produced by data_conversion/ (step2).
"""

import argparse
import os
import sys
import time

import numpy as np

# ── Make the tested model class importable ────────────────────────────────────
# Reuse the exact model class the RoboTwin sim eval uses (in eval_code/), so
# on-robot behaviour matches what you validated in simulation.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EVAL_CODE_DIR = os.path.normpath(
    os.path.join(
        _THIS_DIR,
        "..",
        "Simulation_eval",
        "Qwen_action_expert_behaviour_code",
        "eval_code",
    )
)
if _EVAL_CODE_DIR not in sys.path:
    sys.path.insert(0, _EVAL_CODE_DIR)

from qwen_model_behaviour_code import QwenActionExpertBehaviourCode  # noqa: E402


# ── EDIT THESE: control-loop settings ─────────────────────────────────────────
CONTROL_HZ = 15.0          # how fast you stream commands to the robot (match training fps)
ACTION_DIM = 14            # dual-arm 6-DoF + gripper per arm
MAX_STEPS = 100_000        # safety cap on the number of inference cycles

# Inference knobs — defaults mirror deploy_policy_behaviour_code.yml. Keep
# attn_layer / action_horizon identical to what you trained with.
INFER_KWARGS = dict(
    num_denoise_steps=20,
    action_horizon=30,         # == training chunk_size
    action_step=30,
    action_type="delta",
    attn_layer=28,             # == training num_expert_layers
    use_soft_inpainting=False,
    use_cubic_spline=False,
    use_gripper_correction=False,
    actions_to_execute=26,
    execute_in_n_steps=20,
    actions_to_keep=4,
    time_threshold_inpaint=0.3,
    gripper_var_threshold=0.3,
    use_ema=False,
)
# ──────────────────────────────────────────────────────────────────────────────


# ============================================================================
# TODO 1/3 — read your three cameras.
#   Return a list of exactly three HWC uint8 RGB images, in this order:
#       [ head_camera, left_wrist_camera, right_wrist_camera ]
#   (These map to cam_high / cam_left_wrist / cam_right_wrist used in training.)
#   For USB cameras, cv2.VideoCapture + cv2.cvtColor(BGR2RGB) works.
# ============================================================================
def read_cameras() -> list[np.ndarray]:
    raise NotImplementedError("Fill in read_cameras() for your hardware")
    # Example (OpenCV):
    # ok, bgr = cap.read()
    # rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # return [head_rgb, left_wrist_rgb, right_wrist_rgb]


# ============================================================================
# TODO 2/3 — read the current robot state (proprioception).
#   Return np.float32 shape (14,): [L_j1..L_j6, L_grip, R_j1..R_j6, R_grip].
#   Use the SAME units/order your training data was collected in.
# ============================================================================
def read_state() -> np.ndarray:
    raise NotImplementedError("Fill in read_state() for your hardware")
    # return np.asarray(robot.read_joint_positions(), dtype=np.float32)  # (14,)


# ============================================================================
# TODO 3/3 — send ONE 14-dim action command to the robot.
#   `action` is an absolute joint+gripper target (grippers already corrected to
#   0/1 if use_gripper_correction=True). Command your arms to this target.
# ============================================================================
def send_action(action: np.ndarray) -> None:
    raise NotImplementedError("Fill in send_action() for your hardware")
    # robot.command_joint_positions(action[:7], action[7:])


def keep_running(step: int) -> bool:
    """Stop condition. Replace with your own (task success, e-stop, etc.)."""
    return step < MAX_STEPS


def build_model(args) -> QwenActionExpertBehaviourCode:
    ckpt = args.checkpoint
    action_expert_path = args.action_expert or os.path.join(ckpt, "action_expert.pth")
    mixed_transform_path = args.mixed_transform or os.path.join(ckpt, "mixed_transform.pth")
    stats_dir = args.stats_dir
    dataset_stats_path = args.dataset_stats
    if dataset_stats_path is None and stats_dir:
        # dataset_stats.json normally sits next to (the parent of) norm_stats_delta/
        for cand in (
            os.path.join(stats_dir, "dataset_stats.json"),
            os.path.join(os.path.dirname(stats_dir), "dataset_stats.json"),
        ):
            if os.path.exists(cand):
                dataset_stats_path = cand
                break

    model = QwenActionExpertBehaviourCode(
        checkpoint_path=ckpt,
        action_expert_path=action_expert_path,
        mixed_transform_path=mixed_transform_path,
        stats_dir=stats_dir,
        dataset_stats_path=dataset_stats_path,
        **INFER_KWARGS,
    )
    model.set_language(args.instruction)
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True,
                    help="checkpoint dir with model.safetensors + action_expert.pth + mixed_transform.pth")
    ap.add_argument("--stats-dir", required=True,
                    help="dataset norm_stats_delta/ dir (cholesky + delta_mu/sigma)")
    ap.add_argument("--instruction", required=True, help="natural-language task instruction")
    ap.add_argument("--action-expert", default=None, help="override path to action_expert.pth")
    ap.add_argument("--mixed-transform", default=None, help="override path to mixed_transform.pth")
    ap.add_argument("--dataset-stats", default=None, help="override path to dataset_stats.json")
    args = ap.parse_args()

    dt = 1.0 / CONTROL_HZ
    model = build_model(args)
    print(f"Model ready. Streaming actions at {CONTROL_HZ:.1f} Hz. Ctrl-C to stop.")

    step = 0
    try:
        # Prime the observation window before the first inference.
        model.update_observation_window(read_cameras(), read_state())
        while keep_running(step):
            actions = model.get_action()          # (N, 14) absolute joint+gripper targets
            for action in actions:
                send_action(np.asarray(action, dtype=np.float32))
                time.sleep(dt)                    # hold the control period
                # Refresh the observation window after each executed action so the
                # model's history / soft-inpainting stays in sync (mirrors sim eval).
                model.update_observation_window(read_cameras(), read_state())
                step += 1
                if not keep_running(step):
                    break
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        model.reset_obsrvationwindows()
        print("Done.")


if __name__ == "__main__":
    main()
