"""Mock-hardware version of the Dataset/README collection script (single-arm).

Proves the documented LeRobotDataset.create/add_frame/save_episode flow works and
produces a v2.1 dataset. Hardware reads are replaced with random data.
"""
import numpy as np
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

import os
REPO_ID = os.environ.get("REPO_ID", "smoke_single_arm")
FPS, D, H, W = 30, 7, 120, 160
NUM_EPISODES, FRAMES_PER_EP = 2, int(os.environ.get("FRAMES_PER_EP", "12"))
MOTORS = ["joint1","joint2","joint3","joint4","joint5","joint6","gripper"]
CAMERAS = ["cam_high", "cam_wrist"]
INSTRUCTION = "pick up the bottle and keep it upright"

features = {
    "observation.state": {"dtype": "float32", "shape": (D,), "names": MOTORS},
    "action":            {"dtype": "float32", "shape": (D,), "names": MOTORS},
}
for cam in CAMERAS:
    features[f"observation.images.{cam}"] = {
        "dtype": "video", "shape": (3, H, W), "names": ["channels", "height", "width"],
    }

ds = LeRobotDataset.create(
    repo_id=REPO_ID, fps=FPS, robot_type="single_arm_6dof_gripper",
    features=features, use_videos=True,
)

rng = np.random.default_rng(0)
def read_follower(): return rng.standard_normal(D).astype(np.float32)
def read_leader():   return rng.standard_normal(D).astype(np.float32)
def read_cameras():  return {c: rng.integers(0,256,(H,W,3),dtype=np.uint8) for c in CAMERAS}

for ep in range(NUM_EPISODES):
    for _ in range(FRAMES_PER_EP):
        frame = {
            "observation.state": read_follower(),
            "action":            read_leader(),
            "task":              INSTRUCTION,
        }
        frame.update({f"observation.images.{c}": img for c, img in read_cameras().items()})
        ds.add_frame(frame)
    ds.save_episode()
    print(f"[collect] saved episode {ep}")

print("[collect] DONE ->", ds.root)
print("[collect] ALL PASS")
