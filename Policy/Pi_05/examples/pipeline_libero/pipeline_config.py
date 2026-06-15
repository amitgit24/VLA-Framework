"""Central configuration for the LIBERO → LeRobot pipeline.

Edit this file to change dataset names, paths, or robot schema.
All other step scripts import from here.
"""

from pathlib import Path

# ── Directory paths ────────────────────────────────────────────────────────────
# Path where tensorflow_datasets will look for / download LIBERO data
LIBERO_DATA_DIR = Path("/data/libero")

# LeRobot cache directory (LeRobot v2.0 standard location)
LEROBOT_HOME = Path.home() / ".cache/huggingface/lerobot"

# Norm stats + assets output directory (relative to project root)
ASSETS_DIR = Path("assets")

# ── Dataset identity ───────────────────────────────────────────────────────────
# HuggingFace-style repo id for the merged output dataset
REPO_ID = "your_hf_username/libero"

# LIBERO RLDS sub-datasets to merge (all 4 suites combined = ~500 demos)
# Source: https://huggingface.co/datasets/openvla/modified_libero_rlds
RAW_DATASET_NAMES: list[str] = [
    "libero_10_no_noops",
    "libero_goal_no_noops",
    "libero_object_no_noops",
    "libero_spatial_no_noops",
]

# ── Robot schema ───────────────────────────────────────────────────────────────
# Franka Panda 7-DOF arm
ROBOT_TYPE = "panda"
FPS        = 10

# State features from RLDS observation dict
STATE_KEY       = "state"       # (8,)  — 7 joint angles + 1 gripper
ACTION_KEY      = "action"      # (7,)  — delta joint commands
IMAGE_KEY       = "image"       # (256, 256, 3)  — scene camera
WRIST_IMAGE_KEY = "wrist_image" # (256, 256, 3)  — wrist camera

STATE_DIM      = 8
ACTION_DIM     = 7
IMAGE_H, IMAGE_W = 256, 256

# ── LeRobot dataset creation settings ─────────────────────────────────────────
IMAGE_WRITER_THREADS    = 10
IMAGE_WRITER_PROCESSES  = 5

# ── Norm stats settings ────────────────────────────────────────────────────────
NORM_STATS_CONFIG_NAME = "pi05_base_libero_lora"
