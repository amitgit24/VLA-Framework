"""Per-dataset action-source + gripper-sign canonicalisation for KI training.

Canonical convention used everywhere downstream (FM target, FAST tokenizer,
state binning, action expert, denormalize_actions):

    action / state vector layout (14 dims):
        [ left_arm_joint_0..5  (6 dims) ,
          left_gripper         (1 dim, idx 6)  ,
          right_arm_joint_0..5 (6 dims) ,
          right_gripper        (1 dim, idx 13) ]

    Gripper canonical convention:
        0.0 = CLOSED
        1.0 = OPEN

Per-dataset raw conventions observed on disk (sampled 2026-05-08):
    - RoboTwin            : 14-dim action col, gripper already 0=closed/1=open
    - Cobot_magic_dataset : 14-dim action col, gripper FLIPPED (1=closed/0=open)
                            → must apply  g_canonical = 1.0 - g_raw
    - Split_aloha_dataset : 26-dim action col (NOT 14)
                            → use observation.state column instead (14-dim)
                            → gripper FLIPPED (1=closed/0=open)
                            → must apply  g_canonical = 1.0 - g_raw

This module is the single source of truth. Every code path that consumes raw
parquet — runtime loader, Cholesky generator, FAST tokenizer trainer — calls
`canonicalise_frame()` immediately after parsing so that everything downstream
sees the same canonical 14-dim layout with 0=closed/1=open grippers.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

# Per-canonical-vector constants.
ACTION_DIM = 14
GRIPPER_DIMS = (6, 13)

# Datasets where the raw gripper sign is the opposite of the canonical convention
# (raw 1 = closed / 0 = open). Names are matched case-insensitively.
_GRIPPER_FLIP_DATASETS = frozenset({
    "cobot_magic_dataset",
    "split_aloha_dataset",
})

# Datasets whose `action` column is NOT the canonical 14-dim representation we
# train on. For these we pull both the proprioception state at time t AND the
# future "action" trajectory at t+1..t+chunk_size from `observation.state`,
# which IS shaped (14,) on disk. (Split_aloha's action col is 26-dim with extra
# pose channels we do not use.)
_STATE_AS_ACTION_DATASETS = frozenset({
    "split_aloha_dataset",
})


def _norm(name: str) -> str:
    return (name or "").strip().lower()


def should_flip_gripper(dataset_name: str) -> bool:
    return _norm(dataset_name) in _GRIPPER_FLIP_DATASETS


def should_use_state_as_action(dataset_name: str) -> bool:
    """True iff the future-action trajectory must be sourced from
    `observation.state[t+1..t+H]` instead of the `action` column.
    """
    return _norm(dataset_name) in _STATE_AS_ACTION_DATASETS


def action_column_name(dataset_name: str) -> str:
    """Parquet column to read for the future-action trajectory."""
    return "observation.state" if should_use_state_as_action(dataset_name) else "action"


def state_column_name(dataset_name: str) -> str:
    """Parquet column to read for the current-frame proprioception state(t)."""
    # state(t) is always observation.state — even for datasets where action
    # is fine (RoboTwin, Cobot), the prompt state and the delta base both come
    # from observation.state.
    return "observation.state"


def canonicalise(vec: Optional[np.ndarray], dataset_name: str) -> Optional[np.ndarray]:
    """Apply gripper-sign flip (0=closed/1=open) on a 14-dim vector if the
    dataset uses the inverted raw convention. Validates dim==14.

    Returns a fresh array (does not mutate input). Returns None if input is
    None or the wrong shape — caller treats that as "drop this row".
    """
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 0 or arr.shape[-1] != ACTION_DIM:
        return None
    if not should_flip_gripper(dataset_name):
        return arr
    out = arr.copy()
    # Canonicalise: raw 1=closed/0=open  →  canonical 0=closed/1=open.
    out[..., list(GRIPPER_DIMS)] = 1.0 - out[..., list(GRIPPER_DIMS)]
    return out
