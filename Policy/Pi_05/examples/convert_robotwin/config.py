"""Central configuration for the RoboTwin → LeRobot conversion pipeline.

Edit ONLY this file to change paths, task list, the state/action source, cameras,
fps, or split sizes.  Every step script imports from here.

Pipeline (run in order):
    step1_convert_to_lerobot.py   raw RoboTwin HDF5  → per-task LeRobot dataset
    step2_compute_norm_stats.py   parquet            → assets/<cfg>/<repo>/norm_stats.json
    step3_merge_datasets.py       per-task datasets  → one merged multi-task dataset
    step4_validate_dataset.py     sanity-check images & schema
"""

import sys
from pathlib import Path

# ── Directory paths ──────────────────────────────────────────────────────────
# Pi_05 project root, derived from this file's location:
#   examples/convert_robotwin/config.py → parents[2] == Pi_05/
PI05_ROOT = Path(__file__).resolve().parents[2]

# Make project-root modules importable (robotwin_lanes is the single source of truth
# for the state/action representation, shared with eval / deploy_policy.py).
if str(PI05_ROOT) not in sys.path:
    sys.path.insert(0, str(PI05_ROOT))
from robotwin_lanes import ACTIVE_LANE, lane  # noqa: E402

# Raw RoboTwin data root (one sub-folder per task, each with data/episodeN.hdf5).
# Derived from the repo root (two levels above Pi_05) so it works in any clone
# without editing; the default clone folder is accenture_vla_framework.
RAW_DATA_ROOT = PI05_ROOT.parents[1] / "Dataset/raw_data/RAW ROBOTWIN DATA"

# LeRobot cache directory (LeRobot v2.x standard location — do not change).
LEROBOT_HOME = Path.home() / ".cache/huggingface/lerobot"

# Where norm_stats.json is written.  The trainer looks for it under
#   <PI05_ROOT>/assets/<TrainConfig.name>/<repo_id>/norm_stats.json
# so ASSETS_DIR must be the project-level assets/ folder and NORM_STATS_CONFIG_NAME
# must equal the TrainConfig name you launch training with.
ASSETS_DIR = PI05_ROOT / "assets"

# ── State / action source — driven by the active lane (single source of truth) ─
# The lane ("joint" 14-dim | "endpose" 16-dim) is defined ONCE in
# Pi_05/robotwin_lanes.py and shared with eval (deploy_policy.py). To switch the
# whole pipeline, change ACTIVE_LANE there — never hardcode dims here.
_LANE = lane()                       # the active Lane object
STATE_ACTION_SOURCE = _LANE.name     # "joint" | "endpose"
MOTORS = list(_LANE.motors)
STATE_DIM = _LANE.state_dim          # 14 (joint) or 16 (endpose)
STATE_KEYS = list(_LANE.hdf5_state_keys)   # HDF5 keys to concat for state/action

# Action convention relative to state.
#   "next_frame" → action[t] = state[t+1]   (length T-1)  ← matches existing pipeline
#   "same_frame" → action[t] = state[t]      (length T)
ACTION_CONVENTION = "next_frame"

# ── Cameras ──────────────────────────────────────────────────────────────────
# Raw HDF5 camera group  →  LeRobot column suffix.
CAMERA_MAP: dict[str, str] = {
    "head_camera":  "cam_high",
    "left_camera":  "cam_left_wrist",
    "right_camera": "cam_right_wrist",
}
CAMERAS = list(CAMERA_MAP.values())   # ["cam_high", "cam_left_wrist", "cam_right_wrist"]

# ── Task registry ────────────────────────────────────────────────────────────
# EDIT THIS: each entry is (raw_task_folder_name, lerobot_repo_id).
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
MERGED_REPO_ID = "all_tasks_robotwin"

# ── Episode counts / split ───────────────────────────────────────────────────
# Cap on episodes converted per task in step1 (None → convert all found).
EPISODES_PER_TASK: int | None = 50
# Episodes reserved for the val split (last VAL_PER_TASK episodes of each task).
VAL_PER_TASK = 5

# ── LeRobot dataset creation settings ────────────────────────────────────────
FPS = _LANE.fps
ROBOT_TYPE = "aloha"
# Store decoded frames as images inline in parquet (NOT mp4 videos).
# Required: step3 merges by copying parquet only — it does not copy video files.
USE_VIDEOS = False
IMAGE_WRITER_PROCESSES = 10
IMAGE_WRITER_THREADS = 5
TOLERANCE_S = 1.0   # loose: RoboTwin timestamps are synthesized from frame index

# ── Norm-stats settings ──────────────────────────────────────────────────────
# Must equal the TrainConfig.name you train with (e.g. "pi05_multi_task_lora").
NORM_STATS_CONFIG_NAME = "pi05_multi_task_lora"
