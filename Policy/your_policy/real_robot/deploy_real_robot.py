#!/usr/bin/env python3
"""Real-robot inference runner for your_policy (Pipeline B).

This is the real-hardware counterpart of `../Simulation_eval/deploy_policy.py`:
it loads your model with the SAME `get_model()` you implemented for simulation
eval (so on-robot behaviour matches what you validated in sim) and replaces the
simulator with your hardware.

You fill in THREE hardware functions (marked `TODO` below) — the same pattern
every framework policy uses (see the working references:
Policy/BFL_policy_01/inference/real_robot/deploy_real_robot.py and
Policy/ABot-Manipulation/deployment/real_robot/deploy_real_robot.py):

    read_cameras() -> [head_rgb, left_wrist_rgb, right_wrist_rgb]  # each HWC uint8 RGB
    read_state()   -> np.ndarray, shape (14,), float32             # current joints + grippers
    send_action(a) -> None                                         # apply one 14-dim command

State / action layout (14-dim dual-arm, same as training):
    [ L_j1..L_j6, L_gripper,  R_j1..R_j6, R_gripper ]
(For a single-arm policy, change ACTION_DIM and the layouts consistently with
your training data.)

Run in the SAME env you trained/evaluated in:

    python deploy_real_robot.py \
        --model_path /abs/path/to/checkpoints/<your_run>/<checkpoint-N> \
        --stats_path /abs/path/to/your/norm_stats \
        --instruction "pick up the block and hand it over"
"""

import argparse
import os
import sys
import time

import numpy as np

# ── Reuse the tested sim-eval module ──────────────────────────────────────────
# get_model() lives in ../Simulation_eval/deploy_policy.py — implement it once,
# use it for both simulation eval (Pipeline A) and real-robot deploy (Pipeline B).
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SIM_EVAL_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "Simulation_eval"))
if _SIM_EVAL_DIR not in sys.path:
    sys.path.insert(0, _SIM_EVAL_DIR)

from deploy_policy import get_model, reset_model  # noqa: E402


# ── EDIT THESE: control-loop settings ─────────────────────────────────────────
CONTROL_HZ = 15.0          # how fast you stream commands to the robot (match training fps)
ACTION_DIM = 14            # dual-arm 6-DoF + gripper per arm
MAX_STEPS = 100_000        # safety cap on the number of inference cycles
# ──────────────────────────────────────────────────────────────────────────────


# ============================================================================
# TODO 1/3 — read your three cameras.
#   Return a list of exactly three HWC uint8 RGB images, in this order:
#       [ head_camera, left_wrist_camera, right_wrist_camera ]
#   Order and channel order must match your training data.
#   For USB cameras, cv2.VideoCapture + cv2.cvtColor(BGR2RGB) works.
# ============================================================================
def read_cameras() -> list:
    raise NotImplementedError("Fill in read_cameras() for your hardware")
    # Example (OpenCV):
    # ok, bgr = cap.read()
    # rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # return [head_rgb, left_wrist_rgb, right_wrist_rgb]


# ============================================================================
# TODO 2/3 — read the current robot state (proprioception).
#   Return np.float32 shape (ACTION_DIM,): [L_j1..L_j6, L_grip, R_j1..R_j6, R_grip].
#   Use the SAME units/order your training data was collected in.
# ============================================================================
def read_state() -> np.ndarray:
    raise NotImplementedError("Fill in read_state() for your hardware")
    # return np.asarray(robot.read_joint_positions(), dtype=np.float32)  # (14,)


# ============================================================================
# TODO 3/3 — send ONE action command to the robot.
#   `action` is an absolute joint+gripper target, shape (ACTION_DIM,) — the same
#   post-processed (delta-inverted, de-normalized) actions your sim-eval
#   `eval()` passes to TASK_ENV.take_action(). Command your arms to this target.
# ============================================================================
def send_action(action: np.ndarray) -> None:
    raise NotImplementedError("Fill in send_action() for your hardware")
    # robot.command_joint_positions(action[:7], action[7:])


def keep_running(step: int) -> bool:
    """Stop condition. Replace with your own (task success, e-stop, etc.)."""
    return step < MAX_STEPS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", required=True,
                    help="checkpoint dir/file your get_model() loads (same as sim eval)")
    ap.add_argument("--stats_path", default=None,
                    help="normalization stats from data_conversion (same as sim eval)")
    ap.add_argument("--instruction", required=True, help="natural-language task instruction")
    args = ap.parse_args()

    # Same usr_args dict shape as deploy_policy.yml / eval.sh provide in sim eval.
    # [TODO] add any extra keys your get_model() reads (action_type, horizon, ...).
    usr_args = {
        "model_path": args.model_path,
        "stats_path": args.stats_path,
    }
    model = get_model(usr_args)
    reset_model(model)
    model.set_language(args.instruction)          # [TODO] adapt to your API (see eval())
    print(f"Model ready. Streaming actions at {CONTROL_HZ:.1f} Hz. Ctrl-C to stop.")

    dt = 1.0 / CONTROL_HZ
    step = 0
    try:
        # Prime the observation window before the first inference (mirrors sim eval).
        images = read_cameras()
        model.update_observation_window(            # [TODO] adapt to your API
            {"head": images[0], "left": images[1], "right": images[2]}, read_state()
        )
        while keep_running(step):
            actions = model.get_action()            # [TODO] your inference -> absolute actions
            for action in actions:
                send_action(np.asarray(action, dtype=np.float32))
                time.sleep(dt)                      # hold the control period
                # Refresh the observation window after each executed action so the
                # model's history stays in sync (mirrors the sim-eval loop).
                images = read_cameras()
                model.update_observation_window(    # [TODO] adapt to your API
                    {"head": images[0], "left": images[1], "right": images[2]}, read_state()
                )
                step += 1
                if not keep_running(step):
                    break
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        reset_model(model)
        print("Done.")


if __name__ == "__main__":
    main()
