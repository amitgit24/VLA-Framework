#!/usr/bin/env python3
"""Real-robot inference for a single-arm pi05 policy (7-dim: 6 joints + 1 gripper).

This is the **Pipeline B** deployment runner for pi05: a finetuned single-arm
checkpoint drives YOUR real robot. (The RoboTwin `eval.sh` is the dual-arm
*simulator* and does NOT apply to a real single-arm robot — this script is the
real-robot path.)

It loads the trained policy exactly the way the framework does everywhere else
(`openpi.policies.policy_config.create_trained_policy`) and calls
`policy.infer(obs)`. You only fill in THREE hardware functions (`TODO` below):

    read_cameras() -> {"base": hwc_uint8_rgb, "wrist": hwc_uint8_rgb}  # "wrist" optional
    read_state()   -> np.ndarray, shape (7,), float32                 # [j1..j6, gripper]
    send_action(a) -> None                                            # apply one 7-dim target

The single-arm policy uses the JOINT action space: both state and action are
absolute joint angles + gripper (no delta). The obs dict fed to `infer` must be
in the post-repack shape the policy expects (matches
`single_arm_policy.make_single_arm_example`):

    {"state": (7,), "images": {"base": img, "wrist": img}, "prompt": "<instruction>"}

Run in the Pi_05 uv env:  cd Policy/Pi_05 && GIT_LFS_SKIP_SMUDGE=1 uv sync
then:  .venv/bin/python inference/real_robot_inference/deploy_real_robot.py \
           --train-config pi05_single_arm_full \
           --checkpoint checkpoints/pi05_single_arm_full/my_run_001/20000 \
           --instruction "pick up the bottle and keep it upright"
"""

import argparse
import os
import sys
import time

import numpy as np

# ── Make the in-repo openpi modules importable ────────────────────────────────
#   inference/real_robot_inference/deploy_real_robot.py → parents[2] == Pi_05/
_THIS = os.path.abspath(__file__)
PI05_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS)))
for _p in (PI05_ROOT, os.path.join(PI05_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from openpi.policies import policy_config as _policy_config  # noqa: E402
from openpi.training import config as _config  # noqa: E402


# ── EDIT THESE: control-loop settings ─────────────────────────────────────────
CONTROL_HZ = 30.0        # command streaming rate (match your dataset's fps)
ACTION_DIM = 7           # 6-DoF arm + gripper. Set to 6 for a 5-joint arm, etc.
EXECUTE_N = 25           # actions to execute from each predicted chunk before re-inferring
MAX_STEPS = 100_000      # safety cap on total executed actions
# ──────────────────────────────────────────────────────────────────────────────


# ============================================================================
# TODO 1/3 — read your camera(s).
#   Return a dict with at least "base" (3rd-person). Add "wrist" if you have a
#   wrist camera (drop it otherwise — the model pads+masks that slot). Each image
#   is HWC uint8 RGB; the policy transform accepts HWC or CHW, uint8 or float.
# ============================================================================
def read_cameras() -> dict:
    raise NotImplementedError("Fill in read_cameras() for your hardware")
    # ok, bgr = cap.read()
    # rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # return {"base": head_rgb, "wrist": wrist_rgb}


# ============================================================================
# TODO 2/3 — read the current robot state (proprioception).
#   Return np.float32 shape (7,): [j1, j2, j3, j4, j5, j6, gripper], absolute
#   joint values in the SAME units/order your training data used.
# ============================================================================
def read_state() -> np.ndarray:
    raise NotImplementedError("Fill in read_state() for your hardware")
    # return np.asarray(robot.read_joint_positions(), dtype=np.float32)  # (7,)


# ============================================================================
# TODO 3/3 — send ONE 7-dim absolute joint+gripper target to the robot.
# ============================================================================
def send_action(action: np.ndarray) -> None:
    raise NotImplementedError("Fill in send_action() for your hardware")
    # robot.command_joint_positions(action[:6], gripper=action[6])


def keep_running(step: int) -> bool:
    """Stop condition. Replace with your own (task success, e-stop, etc.)."""
    return step < MAX_STEPS


def _detect_asset_id(checkpoint_dir: str) -> str | None:
    """Norm stats are saved under <checkpoint>/assets/<repo_id>/; the folder name
    may differ from the config repo_id, so auto-detect it (mirrors deploy_policy.py)."""
    assets_dir = os.path.join(checkpoint_dir, "assets")
    if os.path.isdir(assets_dir):
        subdirs = [e for e in os.listdir(assets_dir) if os.path.isdir(os.path.join(assets_dir, e))]
        if subdirs:
            return subdirs[0]
    return None


def build_policy(args):
    checkpoint_dir = args.checkpoint
    if not os.path.isabs(checkpoint_dir):
        checkpoint_dir = os.path.join(PI05_ROOT, checkpoint_dir)
    if not os.path.exists(checkpoint_dir):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_dir}")

    train_config = _config.get_config(args.train_config)
    asset_id = _detect_asset_id(checkpoint_dir)
    return _policy_config.create_trained_policy(
        train_config, checkpoint_dir, robotwin_repo_id=asset_id
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-config", default="pi05_single_arm_full",
                    help="training config name used for this checkpoint")
    ap.add_argument("--checkpoint", required=True,
                    help="checkpoint step dir (abs, or relative to Pi_05/), e.g. "
                         "checkpoints/pi05_single_arm_full/my_run_001/20000")
    ap.add_argument("--instruction", required=True, help="natural-language task instruction")
    args = ap.parse_args()

    dt = 1.0 / CONTROL_HZ
    policy = build_policy(args)
    print(f"Policy ready. Streaming actions at {CONTROL_HZ:.1f} Hz. Ctrl-C to stop.")

    step = 0
    try:
        while keep_running(step):
            obs = {
                "state": np.asarray(read_state(), dtype=np.float32),
                "images": read_cameras(),
                "prompt": args.instruction,
            }
            actions = np.asarray(policy.infer(obs)["actions"])  # (action_horizon, 7)
            for action in actions[:EXECUTE_N]:
                send_action(np.asarray(action, dtype=np.float32))
                time.sleep(dt)
                step += 1
                if not keep_running(step):
                    break
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        print("Done.")


if __name__ == "__main__":
    main()
