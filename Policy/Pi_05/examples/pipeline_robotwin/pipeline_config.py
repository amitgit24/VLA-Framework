"""Central configuration for the RoboTwin → LeRobot pipeline.

Edit this file to change paths, task lists, robot schema, or dataset settings.
All other step scripts import from here — you only need to touch one file.
"""

from pathlib import Path

# ── Directory paths ────────────────────────────────────────────────────────────
# Raw RoboTwin HDF5 data root (contains one sub-folder per task)
RAW_DATA_ROOT = Path("../../data")

# Intermediate output after step1 (ALOHA-style HDF5 per episode)
INTERMEDIATE_ROOT = Path("processed_data")

# LeRobot cache directory (LeRobot v2.0 standard location)
LEROBOT_HOME = Path.home() / ".cache/huggingface/lerobot"

# Norm stats output directory (relative to project root)
ASSETS_DIR = Path("assets")

# ── Task registry ──────────────────────────────────────────────────────────────
# Each entry: (raw_task_name, lerobot_repo_id)
TASKS: list[tuple[str, str]] = [
    ("handover_block",         "handover_block_robotwin"),
    ("adjust_bottle",          "adjust_bottle_robotwin"),
    ("click_bell",             "click_bell_robotwin"),
    ("grab_roller",            "grab_roller_robotwin"),
    ("lift_pot",               "lift_pot_robotwin"),
    ("open_laptop",            "open_laptop_robotwin"),
    ("pick_diverse_bottles",   "pick_diverse_bottles_robotwin"),
    ("place_bread_skillet",    "place_bread_skillet_robotwin"),
    ("place_burger_fries",     "place_burger_fries_robotwin"),
    ("place_shoe",             "place_shoe_robotwin"),
]

# Merged multi-task dataset repo id
MERGED_REPO_ID = "all_tasks_robotwin"

# ── Episode counts ─────────────────────────────────────────────────────────────
EPISODES_PER_TASK = 50
VAL_PER_TASK = 5
TRAIN_PER_TASK = EPISODES_PER_TASK - VAL_PER_TASK  # 45

# ── Robot schema ───────────────────────────────────────────────────────────────
# 16-DOF: 7 cartesian DOF + gripper for each arm
MOTORS: list[str] = [
    "left_x",  "left_y",  "left_z",
    "left_qw", "left_qx", "left_qy", "left_qz",
    "left_gripper",
    "right_x",  "right_y",  "right_z",
    "right_qw", "right_qx", "right_qy", "right_qz",
    "right_gripper",
]

# Camera names in the raw HDF5 → LeRobot column name mapping
CAMERA_MAP: dict[str, str] = {
    "head_camera":  "cam_high",
    "left_camera":  "cam_left_wrist",
    "right_camera": "cam_right_wrist",
}

FPS = 25

# ── LeRobot dataset creation settings ─────────────────────────────────────────
USE_VIDEOS = True
IMAGE_WRITER_PROCESSES = 10
IMAGE_WRITER_THREADS = 5
TOLERANCE_S = 0.0001

# ── Norm stats settings ────────────────────────────────────────────────────────
NORM_STATS_CONFIG_NAME = "pi05_multi_task_lora"
NORM_STATS_KEYS = ["observation.state", "action"]
