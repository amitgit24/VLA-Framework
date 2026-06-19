"""Central configuration for converting YOUR dataset → LeRobot (QWEN training format).

This is a GENERIC TEMPLATE.  To convert a new dataset you normally edit only:
    1. this file  (paths, cameras, dims, task list, conventions)
    2. step1_convert_to_lerobot.py  (how to READ your raw files)
Steps 2a / 2b / 3 / 4 and run_pipeline.sh are format-agnostic — leave them as-is.

The output format is identical to data_conversion/robotwin_data_lerobot (the latest
format used for training).  See README.md for the full layout and the action/state
delta convention.

Pipeline (run in order):
    step1_convert_to_lerobot.py   your raw files     → per-subset LeRobot dataset (+subtask, mp4)
    step3_merge_datasets.py       per-subset sets    → one merged multi-task dataset
    step2a_compute_norm_stats.py  merged             → <merged>/dataset_stats.json
    step2b_compute_delta_stats.py merged             → <merged>/norm_stats_delta/ (+cholesky)
    step4_validate_dataset.py     sanity-check videos, schema & subtask column
"""

from pathlib import Path

# ── Directory paths ──────────────────────────────────────────────────────────
QWEN_ROOT = Path(__file__).resolve().parents[2]   # …/BFL_policy_01

# EDIT: root of your raw dataset (whatever its layout — see step1 for how it's read).
RAW_DATA_ROOT = Path("/path/to/your/raw_dataset")

# Where converted LeRobot datasets are written (one sub-folder per repo_id).
# Derived from the repo root (two levels above BFL_policy_01) so it works in any
# clone without editing; the default clone folder is accenture_vla_framework.
TRAINING_DATA_ROOT = QWEN_ROOT.parents[1] / "Dataset/converted_data/Training_data"

ASSETS_DIR = QWEN_ROOT / "assets"

# ── State / action ───────────────────────────────────────────────────────────
# Label only (printed by run_pipeline.sh). Describe your source, e.g. "joint" / "eef".
STATE_ACTION_SOURCE = "custom"

# How step1 turns your raw (state, action) into stored (observation.state, action):
#   "as_is"      → store the state AND action you provide, unchanged.  USE THIS when
#                  you have a genuine action distinct from the observed state.
#   "same_frame" → store action := state.copy() (action == observation.state per
#                  frame).  Use when your "action" is just the joint/eef position
#                  (matches the RoboTwin dataset).
#   "next_frame" → derive action[t] = state[t+1] (length T-1).  Rarely needed here.
# See README "Action / state alignment" — the loader always computes the training
# target as  delta = action(t+1+i) − observation.state(t), so storing a genuine
# action with "as_is" is fully supported.
ACTION_CONVENTION = "as_is"

# Per-dimension names for observation.state and action.  state and action MUST have
# the SAME dimensionality D (the model's delta uses one mask over D dims).
# Replace with your robot's layout. Example below: 14-dim dual-arm (6 arm + 1 gripper)x2.
MOTORS = [
    "left_joint1", "left_joint2", "left_joint3", "left_joint4", "left_joint5", "left_joint6",
    "left_gripper",
    "right_joint1", "right_joint2", "right_joint3", "right_joint4", "right_joint5", "right_joint6",
    "right_gripper",
]
STATE_DIM = len(MOTORS)   # == ACTION_DIM

# ── Cameras ──────────────────────────────────────────────────────────────────
# EDIT: map YOUR raw camera id → the LeRobot column suffix the trainer expects.
# The trainer's prompt/vision path uses these suffixes; keep the names if you can.
CAMERA_MAP: dict[str, str] = {
    "head":  "cam_high",
    "left":  "cam_left_wrist",
    "right": "cam_right_wrist",
}
CAMERAS = list(CAMERA_MAP.values())

# ── Task registry ────────────────────────────────────────────────────────────
# Each entry = (raw_subset_identifier, lerobot_repo_id).  A "subset" is whatever
# step1.list_episodes() groups episodes by (e.g. a task folder, a scene, or a single
# flat dataset).  raw_subset_identifier is passed to step1 as `task_name`.
TASKS: list[tuple[str, str]] = [
    ("my_subset_a", "my_subset_a_lerobot"),
    # ("my_subset_b", "my_subset_b_lerobot"),
]

# Merged multi-task dataset repo id (output of step3) — the folder the trainer reads.
MERGED_REPO_ID = "Your_Dataset_Subtask"

# ── Episode counts / split ───────────────────────────────────────────────────
EPISODES_PER_TASK: int | None = None   # None → convert all episodes found per subset
VAL_PER_TASK = 5                        # last N episodes of each subset → val split

# ── Subtask annotation ───────────────────────────────────────────────────────
# step1 expands per-episode subtask intervals into a per-timestep string column.
# Subtasks are MANDATORY: every episode must provide non-empty intervals (step1 aborts
# otherwise), and every timestep is filled from those intervals — there is no fallback.
# Point these at however your raw subtasks are stored (see step1.load_subtask_intervals).
SUBTASK_DIRNAME = "subtask"
SUBTASK_FILE_TEMPLATE = "episode{idx}_subtasks.json"
SUBTASK_COLUMN = "subtask_annotation"

# ── LeRobot dataset creation settings ────────────────────────────────────────
FPS = 25
ROBOT_TYPE = "aloha"
USE_VIDEOS = True            # store mp4 videos (the trainer is video-native)
WRITE_RGB = True             # convert frames to true RGB before encoding (no R↔B swap at load)
VIDEO_CODEC = "h264"         # decord/OpenCV-decodable; NOT lerobot's AV1 default
IMAGE_WRITER_PROCESSES = 10
IMAGE_WRITER_THREADS = 5
TOLERANCE_S = 1.0            # loose: synthetic timestamps from frame index

# ── Action-chunk / delta-normalization settings (step2b) ─────────────────────
CHUNK_SIZE = 30
# True = dimension is trained as a DELTA from state (arm); False = ABSOLUTE (gripper).
# Length MUST equal STATE_DIM. Example: 6 arm + 1 gripper, twice (14-dim).
DELTA_MASK = [True] * 6 + [False] + [True] * 6 + [False]

# ── Norm-stats settings ──────────────────────────────────────────────────────
NORM_STATS_CONFIG_NAME = "qwen_action_expert"
