"""Make a framework RoboTwin LeRobot dataset ABot-ready by writing meta/modality.json.

ABot's gr00t dataloader (robot_type "robotwin" = AgilexDataConfig) reads a standard
LeRobot v2.1 **video-mode** dual-arm dataset PLUS a `meta/modality.json` that maps the
LeRobot columns onto ABot's semantic groups. The framework's converted RoboTwin data
(e.g. Dataset/converted_data/Training_data/Dataset_Robotwin_Subtask, or a Pi_05
`--source joint` / BFL video-mode conversion) already has the right columns:

    observation.state  float32[14]   # [L_j1..6, L_grip, R_j1..6, R_grip]
    action             float32[14]   # same layout (absolute joint qpos)
    observation.images.cam_high / .cam_left_wrist / .cam_right_wrist   (video, h264)

...so the ONLY thing missing is meta/modality.json — this script writes it.

Usage:
    python prepare_robotwin_for_abot.py /path/to/<lerobot_dataset_dir>

It validates the expected columns/cameras, then writes <dir>/meta/modality.json.
After this, point ABot's dataloader at the dataset with robot_type="robotwin"
(lerobot_version="v2.0"). See README_FRAMEWORK.md (Pipeline A).
"""
import argparse
import json
import sys
from pathlib import Path

# The AgilexDataConfig mapping ABot's "robotwin" robot_type expects (dual-arm, 14-dim).
MODALITY = {
    "action": {
        "left_joints":   {"start": 0,  "end": 6,  "original_key": "action"},
        "left_gripper":  {"start": 6,  "end": 7,  "original_key": "action"},
        "right_joints":  {"start": 7,  "end": 13, "original_key": "action"},
        "right_gripper": {"start": 13, "end": 14, "original_key": "action"},
    },
    "state": {
        "left_joints":   {"start": 0,  "end": 6,  "original_key": "observation.state"},
        "left_gripper":  {"start": 6,  "end": 7,  "original_key": "observation.state"},
        "right_joints":  {"start": 7,  "end": 13, "original_key": "observation.state"},
        "right_gripper": {"start": 13, "end": 14, "original_key": "observation.state"},
    },
    "video": {
        "cam_high":        {"original_key": "observation.images.cam_high"},
        "cam_left_wrist":  {"original_key": "observation.images.cam_left_wrist"},
        "cam_right_wrist": {"original_key": "observation.images.cam_right_wrist"},
    },
    "annotation": {"human.action.task_description": {"original_key": "task_index"}},
}

REQUIRED_CAMS = ["observation.images.cam_high",
                 "observation.images.cam_left_wrist",
                 "observation.images.cam_right_wrist"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset_dir", help="LeRobot v2.1 dataset dir (has data/ videos/ meta/)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing meta/modality.json")
    args = ap.parse_args()

    ds = Path(args.dataset_dir)
    info_path = ds / "meta" / "info.json"
    if not info_path.exists():
        sys.exit(f"Not a LeRobot dataset (missing {info_path})")

    info = json.loads(info_path.read_text())
    feats = info.get("features", {})

    # Validate 14-dim state/action + the three cameras.
    for key in ("observation.state", "action"):
        shape = feats.get(key, {}).get("shape")
        if shape != [14] and tuple(shape or ()) != (14,):
            sys.exit(f"{key} shape is {shape}, expected [14] (dual-arm joint). "
                     "Convert RoboTwin with the JOINT lane (14-dim), not endpose (16-dim).")
    missing = [c for c in REQUIRED_CAMS if c not in feats]
    if missing:
        sys.exit(f"Missing camera columns {missing}. ABot's robotwin config needs "
                 "cam_high + cam_left_wrist + cam_right_wrist (video mode).")

    out = ds / "meta" / "modality.json"
    if out.exists() and not args.force:
        sys.exit(f"{out} already exists (use --force to overwrite)")
    out.write_text(json.dumps(MODALITY, indent=2))
    print(f"Wrote {out}")
    print("Dataset is now ABot-ready. Load with robot_type='robotwin', lerobot_version='v2.0'.")


if __name__ == "__main__":
    main()
