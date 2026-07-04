"""Create a tiny ABot-format RoboTwin dataset (dual-arm, 14-dim, 3 video cams) +
meta/modality.json, so ABot's gr00t LeRobotSingleDataset can load/train on it.

Layout produced: ~/.cache/huggingface/lerobot/<REPO_ID>/  (LeRobot v2.1, video mode)
Then meta/modality.json is written (the AgilexDataConfig mapping ABot expects).
Run in an env with lerobot (git) — e.g. lerobot_collect_test2.
"""
import json, os
import numpy as np
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

REPO_ID = os.environ.get("REPO_ID", "abot_smoke_robotwin")
FPS, D, H, W = 30, 14, 180, 240
NUM_EPISODES, FRAMES_PER_EP = 2, 70   # >= action_horizon (50)
CAMERAS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
# 14-dim dual-arm joint layout: [L_j1..6, L_grip, R_j1..6, R_grip]
MOTORS = [f"l_joint{i}" for i in range(1,7)] + ["l_gripper"] + \
         [f"r_joint{i}" for i in range(1,7)] + ["r_gripper"]
INSTRUCTION = "handover the block from left arm to right arm"

features = {
    "observation.state": {"dtype": "float32", "shape": (D,), "names": MOTORS},
    "action":            {"dtype": "float32", "shape": (D,), "names": MOTORS},
}
for cam in CAMERAS:
    features[f"observation.images.{cam}"] = {
        "dtype": "video", "shape": (3, H, W), "names": ["channels", "height", "width"],
    }

ds = LeRobotDataset.create(repo_id=REPO_ID, fps=FPS, robot_type="aloha",
                           features=features, use_videos=True)
rng = np.random.default_rng(0)
for ep in range(NUM_EPISODES):
    for _ in range(FRAMES_PER_EP):
        frame = {
            "observation.state": rng.standard_normal(D).astype(np.float32),
            "action":            rng.standard_normal(D).astype(np.float32),
            "task":              INSTRUCTION,
        }
        for c in CAMERAS:
            frame[f"observation.images.{c}"] = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
        ds.add_frame(frame)
    ds.save_episode()
    print(f"[abot-ds] saved episode {ep}")

# --- write meta/modality.json (the AgilexDataConfig mapping ABot's robotwin robot_type uses) ---
modality = {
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
meta_path = os.path.join(str(ds.root), "meta", "modality.json")
with open(meta_path, "w") as f:
    json.dump(modality, f, indent=2)
print(f"[abot-ds] wrote {meta_path}")
print(f"[abot-ds] DONE -> {ds.root}")
print("[abot-ds] ALL PASS")
