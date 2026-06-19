"""Central configuration for the RoboTwin → LeRobot conversion pipeline (QWEN action expert).

Edit ONLY this file to change paths, task list, the state/action source, cameras,
fps, or split sizes.  Every step script imports from here.

This mirrors examples/convert_robotwin (Pi_05) with two deliberate differences:
  1. Output goes to a project-local folder (TRAINING_DATA_ROOT) instead of the
     HuggingFace cache (~/.cache/huggingface/lerobot).
  2. Each episode parquet gets an extra per-timestep ``subtask_annotation`` string
     column, expanded from the raw ``<task>/subtask/episode{i}_subtasks.json`` files.

Pipeline (run in order):
    step1_convert_to_lerobot.py   raw RoboTwin HDF5  → per-task LeRobot dataset (+subtask)
    step2_compute_norm_stats.py   parquet            → assets/<cfg>/<repo>/norm_stats.json
    step3_merge_datasets.py       per-task datasets  → one merged multi-task dataset
    step4_validate_dataset.py     sanity-check images, schema & subtask column
"""

from pathlib import Path

# ── Directory paths ──────────────────────────────────────────────────────────
# BFL_policy_01 root, derived from this file's location:
#   data_conversion/robotwin_data_lerobot/config.py → parents[2] == BFL_policy_01/
QWEN_ROOT = Path(__file__).resolve().parents[2]

# Raw RoboTwin data root (one sub-folder per task; each has data/episodeN.hdf5,
# instruction.json and subtask/episodeN_subtasks.json).
# Derived from the repo root (two levels above BFL_policy_01) so it works in any
# clone without editing; the default clone folder is accenture_vla_framework.
RAW_DATA_ROOT = QWEN_ROOT.parents[1] / "Dataset/raw_data/RAW ROBOTWIN DATA"

# Where converted LeRobot datasets are written. UNLIKE the Pi_05 pipeline, we do
# NOT use the HuggingFace cache — datasets live here, one sub-folder per repo_id.
TRAINING_DATA_ROOT = QWEN_ROOT.parents[1] / "Dataset/converted_data/Training_data"

# Where norm_stats.json is written.  The trainer looks for it under
#   <QWEN_ROOT>/assets/<config_name>/<repo_id>/norm_stats.json
ASSETS_DIR = QWEN_ROOT / "assets"

# ── State / action source ────────────────────────────────────────────────────
# "joint"   → 14-dim: joint_action/vector  [L arm(6) + L gripper + R arm(6) + R gripper]
# "endpose" → 16-dim: endpose  [L (x,y,z,qw,qx,qy,qz,gripper) + R (...)]
STATE_ACTION_SOURCE = "joint"   # "joint" | "endpose"

# Action convention relative to state.
#   "next_frame" → action[t] = state[t+1]   (length T-1)
#   "same_frame" → action[t] = state[t]      (length T)
# The QWEN dataset uses "same_frame": action == observation.state per frame (both
# hold the absolute joint vector q_t), matching the old Post-Training RoboTwin
# dataset. The loaders compute the action delta themselves (action[start_t+1:] −
# observation.state[start_t]), so storing next_frame here would introduce an
# off-by-one in that delta and break consistency with the Cholesky stats.
ACTION_CONVENTION = "same_frame"

_MOTORS_JOINT = [
    "left_joint1", "left_joint2", "left_joint3", "left_joint4", "left_joint5", "left_joint6",
    "left_gripper",
    "right_joint1", "right_joint2", "right_joint3", "right_joint4", "right_joint5", "right_joint6",
    "right_gripper",
]
_MOTORS_ENDPOSE = [
    "left_x", "left_y", "left_z", "left_qw", "left_qx", "left_qy", "left_qz", "left_gripper",
    "right_x", "right_y", "right_z", "right_qw", "right_qx", "right_qy", "right_qz", "right_gripper",
]

MOTORS = _MOTORS_JOINT if STATE_ACTION_SOURCE == "joint" else _MOTORS_ENDPOSE
STATE_DIM = len(MOTORS)   # 14 (joint) or 16 (endpose)

# ── Subtask annotation ───────────────────────────────────────────────────────
# Raw per-episode subtask files:  <task>/subtask/episode{i}_subtasks.json
#   [{"subtask": "...", "start_frame": int, "end_frame": int, ...}, ...]
# Each timestep gets the subtask whose [start_frame, end_frame) interval contains it.
SUBTASK_DIRNAME = "subtask"
SUBTASK_FILE_TEMPLATE = "episode{idx}_subtasks.json"
# Parquet column name for the per-timestep subtask (matches the Post-Training format).
SUBTASK_COLUMN = "subtask_annotation"
# Value used for frames not covered by any subtask interval / when the file is missing.
# "instruction" → fall back to the episode language instruction; or set a literal string.
SUBTASK_FALLBACK = "instruction"

# ── Cameras ──────────────────────────────────────────────────────────────────
# Raw HDF5 camera group  →  LeRobot column suffix.
CAMERA_MAP: dict[str, str] = {
    "head_camera":  "cam_high",
    "left_camera":  "cam_left_wrist",
    "right_camera": "cam_right_wrist",
}
CAMERAS = list(CAMERA_MAP.values())   # ["cam_high", "cam_left_wrist", "cam_right_wrist"]

# ── Task registry ────────────────────────────────────────────────────────────
# Each entry is (raw_task_folder_name, lerobot_repo_id).
# raw_task_folder_name must exist directly under RAW_DATA_ROOT.
TASKS: list[tuple[str, str]] = [
    ("adjust_bottle",             "adjust_bottle_robotwin"),
    ("assemble_battery",          "assemble_battery_robotwin"),
    ("beet_block_hammer",         "beet_block_hammer_robotwin"),
    ("blocks_ranking_rgb",        "blocks_ranking_rgb_robotwin"),
    ("blocks_ranking_size",       "blocks_ranking_size_robotwin"),
    ("click_alaramclock",         "click_alaramclock_robotwin"),
    ("click_bell",                "click_bell_robotwin"),
    ("dumb_bin_bigbin",           "dumb_bin_bigbin_robotwin"),
    ("grab_roller",               "grab_roller_robotwin"),
    ("handover_block",            "handover_block_robotwin"),
    ("handover_mic",              "handover_mic_robotwin"),
    ("hanging_mug",               "hanging_mug_robotwin"),
    ("lift_pot",                  "lift_pot_robotwin"),
    ("move_can_pot",              "move_can_pot_robotwin"),
    ("move_pillbottle_pad",       "move_pillbottle_pad_robotwin"),
    ("move_playingcard_away",     "move_playingcard_away_robotwin"),
    ("move_stapler_pad",          "move_stapler_pad_robotwin"),
    ("open_laptop",               "open_laptop_robotwin"),
    ("open_microwave",            "open_microwave_robotwin"),
    ("pick_diverse_bottles",      "pick_diverse_bottles_robotwin"),
    ("pick_dual_bottles",         "pick_dual_bottles_robotwin"),
    ("place_bread_basket",        "place_bread_basket_robotwin"),
    ("place_bread_skillet",       "place_bread_skillet_robotwin"),
    ("place_burger_fries",        "place_burger_fries_robotwin"),
    ("place_can_basket",          "place_can_basket_robotwin"),
    ("place_cans_plasticbox",     "place_cans_plasticbox_robotwin"),
    ("place_container_plate",     "place_container_plate_robotwin"),
    ("place_dual_shoes",          "place_dual_shoes_robotwin"),
    ("place_empty_cup",           "place_empty_cup_robotwin"),
    ("place_fan",                 "place_fan_robotwin"),
    ("place_mouse_pad",           "place_mouse_pad_robotwin"),
    ("place_object_basket",       "place_object_basket_robotwin"),
    ("place_object_scale",        "place_object_scale_robotwin"),
    ("place_object_stand",        "place_object_stand_robotwin"),
    ("place_phone_stand",         "place_phone_stand_robotwin"),
    ("place_shoe",                "place_shoe_robotwin"),
    ("press_stapler",             "press_stapler_robotwin"),
    ("put_bottles_dustbin",       "put_bottles_dustbin_robotwin"),
    ("put_object_cabinet",        "put_object_cabinet_robotwin"),
    ("rotate_qrcode",             "rotate_qrcode_robotwin"),
    ("scan_object",               "scan_object_robotwin"),
    ("shake_bottle",              "shake_bottle_robotwin"),
    ("shake_bottle_horizontally", "shake_bottle_horizontally_robotwin"),
    ("stack_blocks_three",        "stack_blocks_three_robotwin"),
    ("stack_blocks_two",          "stack_blocks_two_robotwin"),
    ("stack_bowls_three",         "stack_bowls_three_robotwin"),
    ("stack_bowls_two",           "stack_bowls_two_robotwin"),
    ("stamp_seal",                "stamp_seal_robotwin"),
    ("turn_switch",               "turn_switch_robotwin"),
]

# Merged multi-task dataset repo id (output of step3).
# This is the directory the QWEN trainers point at:
#   Dataset/converted_data/Training_data/Dataset_Robotwin_Subtask/
MERGED_REPO_ID = "Dataset_Robotwin_Subtask"

# ── Episode counts / split ───────────────────────────────────────────────────
# Cap on episodes converted per task in step1 (None → convert all found).
EPISODES_PER_TASK: int | None = 50
# Episodes reserved for the val split (last VAL_PER_TASK episodes of each task).
VAL_PER_TASK = 5

# ── LeRobot dataset creation settings ────────────────────────────────────────
FPS = 25
ROBOT_TYPE = "aloha"
# Store frames as LeRobot-native mp4 videos under videos/ (NOT inline in parquet).
# The QWEN action- and full-training loaders are video-native (decord VideoReader),
# so this is the format they consume.  step3 copies the mp4 files when merging.
USE_VIDEOS = True
IMAGE_WRITER_PROCESSES = 10
IMAGE_WRITER_THREADS = 5
TOLERANCE_S = 1.0   # loose: RoboTwin timestamps are synthesized from frame index

# Video colour convention.
# RoboTwin's HDF5 frames were saved with cv2.imencode (which expects BGR), so a
# normal cv2.imdecode ROUND-TRIPS them back to correct RGB already. Applying an extra
# BGR→RGB swap here double-swaps and produces wrong colours (red↔blue). Therefore do
# NOT swap — store cv2.imdecode output directly (it is already RGB). Verified against
# RoboTwin's own video/ render (matches direct, not swapped).
WRITE_RGB = False

# Video codec.  LeRobot defaults to "libsvtav1" (AV1), which decord/OpenCV on this
# machine cannot decode.  Use "h264" — broadly decodable and matches the existing
# QWEN video pipeline.  Options (this lerobot build): "h264" | "hevc" | "libsvtav1".
VIDEO_CODEC = "h264"

# ── Action-chunk / delta-normalization settings (for step2b) ──────────────────
# Action chunk length the trainers use; delta stats are computed per timestep over
# a chunk of this length, giving delta_mu / delta_sigma of shape (CHUNK_SIZE, STATE_DIM).
CHUNK_SIZE = 30
# Delta convention (matches the trainers): arm joints are normalized RELATIVE to the
# state at the chunk start (delta), grippers are ABSOLUTE.  True = arm (relative).
# For the 14-dim joint layout: 6 arm + 1 gripper, twice.
DELTA_MASK = [True] * 6 + [False] + [True] * 6 + [False]

# ── Norm-stats settings ──────────────────────────────────────────────────────
# assets/ sub-folder name (used only if you also export openpi-style norm_stats).
NORM_STATS_CONFIG_NAME = "qwen_action_expert"
