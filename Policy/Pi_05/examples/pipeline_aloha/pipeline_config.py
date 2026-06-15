"""Central configuration for the ALOHA → LeRobot pipeline.

Edit this file to change paths, robot schema, or dataset settings.
All other step scripts import from here.
"""

from pathlib import Path

# ── Directory paths ────────────────────────────────────────────────────────────
# Root folder containing raw ALOHA HDF5 episodes (episode_0.hdf5, episode_1.hdf5, …)
RAW_DATA_ROOT = Path("../../data")

# LeRobot cache directory (LeRobot v2.0 standard location)
LEROBOT_HOME = Path.home() / ".cache/huggingface/lerobot"

# Norm stats + assets output directory (relative to project root)
ASSETS_DIR = Path("assets")

# ── Dataset identity ───────────────────────────────────────────────────────────
# Default repo_id used when none is passed on the CLI
DEFAULT_REPO_ID = "my_org/aloha_dataset"

# Default task instruction string (shown during training as the language prompt)
DEFAULT_TASK_INSTRUCTION = "Perform the manipulation task"

# ── Robot schema ───────────────────────────────────────────────────────────────
# Standard ALOHA: 7 joints (6 arm + 1 gripper) × 2 arms = 14 DOF
MOTORS: list[str] = [
    "right_waist", "right_shoulder", "right_elbow",
    "right_forearm_roll", "right_wrist_angle", "right_wrist_rotate", "right_gripper",
    "left_waist",  "left_shoulder",  "left_elbow",
    "left_forearm_roll",  "left_wrist_angle",  "left_wrist_rotate",  "left_gripper",
]

# Camera names as stored in the raw HDF5 /observations/images/{cam}
CAMERAS: list[str] = [
    "cam_high",
    "cam_low",
    "cam_left_wrist",
    "cam_right_wrist",
]

FPS = 50

# ── ALOHA hardware gripper constants ──────────────────────────────────────────
PUPPET_GRIPPER_JOINT_OPEN  =  1.4910
PUPPET_GRIPPER_JOINT_CLOSE = -0.6213

# ── LeRobot dataset creation settings ─────────────────────────────────────────
USE_VIDEOS              = True
IMAGE_WRITER_PROCESSES  = 10
IMAGE_WRITER_THREADS    = 5
TOLERANCE_S             = 0.0001

# ── Norm stats settings ────────────────────────────────────────────────────────
NORM_STATS_CONFIG_NAME = "pi05_base_aloha_lora"
