"""Single source of truth for the RoboTwin state/action representation ("lane").

A *lane* defines, in ONE place, how proprioceptive state and actions are
represented end-to-end so that data conversion, normalization, training, and
RoboTwin evaluation all agree. Two lanes are supported:

  "joint"   — 14-dim joint space
              [L arm(6) + L gripper] + [R arm(6) + R gripper]
  "endpose" — 16-dim end-effector pose
              [L (x,y,z,qw,qx,qy,qz) + gripper] + [R (...) + gripper]

ACTIVE_LANE is the switch. It is imported by:
  - examples/convert_robotwin/config.py   (offline HDF5 → LeRobot conversion: dims/keys/motors/fps)
  - inference/simualation_inference/deploy_policy.py  (eval: live state encoding + action_type)

Change ACTIVE_LANE here → rebuild the dataset + norm stats → retrain → eval, and
every stage stays consistent. Do NOT hand-edit dims in the consumers; read them
from here via lane().
"""

from __future__ import annotations

import dataclasses

import numpy as np

# ── THE SWITCH ───────────────────────────────────────────────────────────────
ACTIVE_LANE = "endpose"   # "joint" | "endpose"


@dataclasses.dataclass(frozen=True)
class Lane:
    name: str
    state_dim: int
    motors: list[str]
    # HDF5 dataset paths concatenated (axis 1) to form the state during offline
    # conversion (a 1-D (T,) key such as a gripper becomes (T,1)).
    hdf5_state_keys: list[str]
    # take_action(action, action_type=...) used during RoboTwin eval.
    action_type: str
    # Default fps written into the LeRobot dataset for this lane.
    fps: int


_JOINT_MOTORS = [
    "left_joint1", "left_joint2", "left_joint3", "left_joint4", "left_joint5", "left_joint6",
    "left_gripper",
    "right_joint1", "right_joint2", "right_joint3", "right_joint4", "right_joint5", "right_joint6",
    "right_gripper",
]
_ENDPOSE_MOTORS = [
    "left_x", "left_y", "left_z", "left_qw", "left_qx", "left_qy", "left_qz", "left_gripper",
    "right_x", "right_y", "right_z", "right_qw", "right_qx", "right_qy", "right_qz", "right_gripper",
]

LANES: dict[str, Lane] = {
    "joint": Lane(
        name="joint",
        state_dim=14,
        motors=_JOINT_MOTORS,
        hdf5_state_keys=["/joint_action/vector"],
        action_type="qpos",      # RoboTwin joint-space control — CONFIRM with your RoboTwin take_action API
        fps=25,
    ),
    "endpose": Lane(
        name="endpose",
        state_dim=16,
        motors=_ENDPOSE_MOTORS,
        hdf5_state_keys=[
            "/endpose/left_endpose", "/endpose/left_gripper",
            "/endpose/right_endpose", "/endpose/right_gripper",
        ],
        action_type="ee",        # end-effector control (matches existing deploy_policy)
        fps=25,
    ),
}


def lane(name: str | None = None) -> Lane:
    """Return the active lane (or a named one)."""
    key = name or ACTIVE_LANE
    if key not in LANES:
        raise ValueError(f"Unknown lane {key!r}. Known: {list(LANES)}")
    return LANES[key]


# ── Live RoboTwin observation → state vector (used in eval) ──────────────────
def state_from_live_obs(observation: dict, name: str | None = None) -> np.ndarray:
    """Build the proprioceptive state vector for the active lane from a live
    RoboTwin observation dict (as returned by TASK_ENV.get_obs()).

    endpose: observation["endpose"]{left_endpose(7), left_gripper, right_endpose(7), right_gripper}
    joint:   observation["joint_action"]{vector(14)}  (falls back to the per-arm components)
    """
    ln = lane(name)

    if ln.name == "endpose":
        ep = observation["endpose"]
        vec = (list(ep["left_endpose"]) + [float(ep["left_gripper"])]
               + list(ep["right_endpose"]) + [float(ep["right_gripper"])])
        return np.asarray(vec, dtype=np.float32)

    if ln.name == "joint":
        ja = observation.get("joint_action")
        if ja is None:
            raise KeyError(
                "joint lane expects observation['joint_action'] in the live RoboTwin obs. "
                "Confirm the key your RoboTwin build uses for joint state and update state_from_live_obs."
            )
        if "vector" in ja:
            return np.asarray(ja["vector"], dtype=np.float32)
        vec = (list(ja["left_arm"]) + [float(ja["left_gripper"])]
               + list(ja["right_arm"]) + [float(ja["right_gripper"])])
        return np.asarray(vec, dtype=np.float32)

    raise ValueError(f"Unhandled lane {ln.name!r}")
