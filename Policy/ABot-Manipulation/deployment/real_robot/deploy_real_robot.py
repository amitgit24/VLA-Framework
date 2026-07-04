#!/usr/bin/env python3
"""Real-robot inference client for ABot (Pipeline B).

ABot serves the policy over a websocket (deployment/model_server/server_policy.py);
this is the real-hardware CLIENT that drives YOUR robot from that server. It reuses
the SAME tested client (`ModelClient`) as the RoboTwin eval interface
(examples/Robotwin/eval_files/model2robotwin_interface.py), so on-robot behaviour
matches the simulation path — only the simulator/TASK_ENV is replaced by your robot.

Two processes (like RoboTwin eval):
  1) ABot env: start the policy server
       CUDA_VISIBLE_DEVICES=0 python deployment/model_server/server_policy.py \
           --ckpt_path <run_dir>/checkpoints/<step>.pt --port 5694 --use_bf16
  2) this client (can be a different machine on the same network):
       python deployment/real_robot/deploy_real_robot.py \
           --ckpt <run_dir>/checkpoints/<step>.pt --host 127.0.0.1 --port 5694 \
           --instruction "handover the block"

Fill in THREE hardware functions (marked TODO) for your dual-arm rig:
    read_cameras() -> [head_rgb, left_wrist_rgb, right_wrist_rgb]  # HWC uint8 RGB
    read_state()   -> np.ndarray shape (14,)  # [L_j1..6, L_grip, R_j1..6, R_grip]
    send_action(a) -> None                    # apply one 14-dim joint+gripper target

`--ckpt` is only used to read the norm-stats/config (read_mode_config); the weights
are loaded by the server. Run in the `ABot` conda env with the vendored vggt on
PYTHONPATH (see README_FRAMEWORK.md, Environment).
"""
import argparse
import os
import sys
import time

import numpy as np

# ABot repo root + vendored vggt on path (the external editable vggt lacks models.vggt).
_ABOT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (_ABOT_ROOT, os.path.join(_ABOT_ROOT, "vggt"),
           os.path.join(_ABOT_ROOT, "examples", "Robotwin", "eval_files")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model2robotwin_interface import ModelClient  # noqa: E402  (the tested websocket client)


CONTROL_HZ = 15.0
MAX_STEPS = 100_000


# ============================================================================
# TODO 1/3 — read your three cameras. Return [head, left_wrist, right_wrist],
#   each HWC uint8 RGB (the client resizes to 224x224). Order must match training.
# ============================================================================
def read_cameras() -> list:
    raise NotImplementedError("Fill in read_cameras() for your hardware")


# ============================================================================
# TODO 2/3 — read current 14-dim state: [L_j1..6, L_grip, R_j1..6, R_grip].
# ============================================================================
def read_state() -> np.ndarray:
    raise NotImplementedError("Fill in read_state() for your hardware")


# ============================================================================
# TODO 3/3 — apply one 14-dim absolute joint+gripper action to the robot.
# ============================================================================
def send_action(action: np.ndarray) -> None:
    raise NotImplementedError("Fill in send_action() for your hardware")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="<run_dir>/checkpoints/<step>.pt (for norm stats/config)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5694)
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--unnorm-key", default="robotwin")
    ap.add_argument("--action-mode", default="abs", choices=["abs", "delta", "rel"])
    args = ap.parse_args()

    model = ModelClient(
        policy_ckpt_path=args.ckpt, host=args.host, port=args.port,
        unnorm_key=args.unnorm_key, action_mode=args.action_mode,
    )
    model.reset(task_description=args.instruction)
    print(f"Connected to ABot server {args.host}:{args.port}. Streaming at {CONTROL_HZ} Hz. Ctrl-C to stop.")

    dt = 1.0 / CONTROL_HZ
    step = 0
    try:
        while step < MAX_STEPS:
            example = {
                "lang": args.instruction,
                "image": read_cameras(),                       # [head, left, right]
                "state": np.asarray(read_state(), np.float32),  # (14,)
            }
            action = model.step(example, step=step)             # server infers; client un-normalizes
            send_action(np.asarray(action, np.float32))
            time.sleep(dt)
            step += 1
    except KeyboardInterrupt:
        print("\nStopped by user.")


if __name__ == "__main__":
    main()
