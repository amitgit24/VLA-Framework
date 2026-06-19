"""Configuration for the raw RoboTwin -> your-format converter.

Edit the values marked [TODO]. Paths resolve relative to the repo root, found
name-agnostically, so this works in any clone.
"""
from pathlib import Path


def find_repo_root(start: Path) -> Path:
    d = start.resolve()
    while d != d.parent:
        if (d / "Policy").is_dir() and (d / "Dataset").is_dir():
            return d
        d = d.parent
    raise SystemExit("Could not locate repo root (a dir with Policy/ and Dataset/).")


REPO_ROOT = find_repo_root(Path(__file__))

# --- Inputs ---------------------------------------------------------------
RAW_ROOT = REPO_ROOT / "Dataset" / "raw_data" / "RAW ROBOTWIN DATA"

# [TODO] tasks to convert. None -> every task dir under RAW_ROOT.
TASKS: list[str] | None = [
    "handover_block",
    "move_stapler_pad",
]

# [TODO] cap episodes per task while iterating (None = all).
EPISODES_PER_TASK: int | None = None

# --- Observation / action spec -------------------------------------------
# Cameras to extract. The RoboTwin eval feeds head/left/right; match what you train on.
CAMERAS = ["head_camera", "left_camera", "right_camera"]

# joint_action/vector is [L_arm(6) | L_gripper(1) | R_arm(6) | R_gripper(1)] = 14 dims.
STATE_DIM = 14
ACTION_DIM = 14

# [TODO] action target: "absolute" (predict next qpos) or "delta" (predict qpos change).
# Whatever you choose, the eval side must invert it back to absolute qpos. See data_conversion/README.md.
ACTION_TYPE = "delta"

# Store images as RGB (True) or BGR (False). Must match the channel order the eval feeds the model.
WRITE_RGB = True

# --- Output ---------------------------------------------------------------
# [TODO] where the converted dataset goes. Keep it out of git (large).
OUTPUT_ROOT = REPO_ROOT / "Dataset" / "converted_data" / "your_format"
