"""
Convert RoboTwin HDF5 episodes directly to LeRobot dataset format for pi05 training.

- Reads joint_action/vector [14-dim] for state and action (action[i] = state[i+1])
- Camera mapping: head_camera -> cam_high, left_camera -> cam_left_wrist, right_camera -> cam_right_wrist
- Instructions loaded from a flat text file (one per task)

Usage (from policy/pi05/):
    uv run scripts/convert_robotwin_to_lerobot.py \
        --data-dir /mnt/3466ADC766AD8A66/ROBOTWIN/RoboTwin/data \
        --repo-id all_tasks_robotwin \
        --instruction-file /mnt/3466ADC766AD8A66/ROBOTWIN/RoboTwin/data/task_instruction_selected.txt
"""

import re
import shutil
from pathlib import Path

import cv2
import h5py
import numpy as np
import tqdm
import tyro
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset


MOTORS = [
    "left_waist", "left_shoulder", "left_elbow",
    "left_forearm_roll", "left_wrist_angle", "left_wrist_rotate", "left_gripper",
    "right_waist", "right_shoulder", "right_elbow",
    "right_forearm_roll", "right_wrist_angle", "right_wrist_rotate", "right_gripper",
]

# RoboTwin HDF5 camera key  ->  LeRobot feature key
CAMERA_MAP = {
    "head_camera":  "cam_high",
    "left_camera":  "cam_left_wrist",
    "right_camera": "cam_right_wrist",
}


def parse_instructions(instruction_file: Path) -> dict[str, str]:
    """Parse task->instruction mapping from the provided text file."""
    text = instruction_file.read_text()
    result = {}
    for block in re.split(r"-{10,}", text):
        task_m  = re.search(r"Task\s*:\s*(\S+)", block)
        instr_m = re.search(r'Instruction\s*:\s*"(.+?)"', block, re.DOTALL)
        if task_m and instr_m:
            result[task_m.group(1).strip()] = instr_m.group(1).strip()
    return result


def create_dataset(repo_id: str, image_shape: tuple[int, int, int]) -> LeRobotDataset:
    c, h, w = image_shape
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(MOTORS),),
            "names": [MOTORS],
        },
        "action": {
            "dtype": "float32",
            "shape": (len(MOTORS),),
            "names": [MOTORS],
        },
    }
    for lerobot_key in CAMERA_MAP.values():
        features[f"observation.images.{lerobot_key}"] = {
            "dtype": "image",
            "shape": (c, h, w),
            "names": ["channels", "height", "width"],
        }

    dest = HF_LEROBOT_HOME / repo_id
    if dest.exists():
        shutil.rmtree(dest)

    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=50,
        robot_type="aloha",
        features=features,
        use_videos=False,
    )


def decode_image(raw_bytes: bytes) -> np.ndarray:
    """JPEG bytes -> CHW uint8 RGB numpy array."""
    img = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.transpose(2, 0, 1)  # HWC -> CHW


def load_episode(ep_path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, list[np.ndarray]]]:
    """
    Load one HDF5 episode.

    Returns:
        state  : float32 [N-1, 14]  — joint_action at frames 0..N-2
        action : float32 [N-1, 14]  — joint_action at frames 1..N-1 (next-frame target)
        images : {lerobot_key: list of CHW uint8 arrays, length N-1}
    """
    with h5py.File(ep_path, "r") as ep:
        joints = ep["/joint_action/vector"][:]  # [N, 14]
        N = joints.shape[0]

        images: dict[str, list[np.ndarray]] = {lk: [] for lk in CAMERA_MAP.values()}
        for cam_key, lerobot_key in CAMERA_MAP.items():
            for i in range(N - 1):  # frames 0..N-2 only
                images[lerobot_key].append(decode_image(ep[f"/observation/{cam_key}/rgb"][i]))

    state  = joints[:N - 1].astype(np.float32)
    action = joints[1:N].astype(np.float32)
    return state, action, images


def main(
    data_dir: Path,
    repo_id: str,
    instruction_file: Path,
) -> None:
    instructions = parse_instructions(instruction_file)
    print(f"Tasks found: {list(instructions.keys())}")

    # Probe image shape from first available episode
    first_task = next(iter(instructions))
    first_ep = sorted((data_dir / first_task / "data").glob("episode*.hdf5"))[0]
    with h5py.File(first_ep, "r") as ep:
        sample = decode_image(ep["/observation/head_camera/rgb"][0])
    image_shape = sample.shape  # (C, H, W)
    print(f"Image shape (CHW): {image_shape}")

    dataset = create_dataset(repo_id, image_shape)

    for task_name, instruction in instructions.items():
        ep_paths = sorted((data_dir / task_name / "data").glob("episode*.hdf5"))
        print(f"\n[{task_name}]  {len(ep_paths)} episodes  |  '{instruction}'")

        for ep_path in tqdm.tqdm(ep_paths, desc=task_name):
            state, action, images = load_episode(ep_path)

            for i in range(len(state)):
                frame = {
                    "observation.state": state[i],
                    "action": action[i],
                    "task": instruction,
                }
                for lerobot_key in CAMERA_MAP.values():
                    frame[f"observation.images.{lerobot_key}"] = images[lerobot_key][i]
                dataset.add_frame(frame)

            dataset.save_episode()

    print(f"\nDone. Saved to: {HF_LEROBOT_HOME / repo_id}")
    print(f"Total episodes : {dataset.num_episodes}")
    print(f"Total frames   : {dataset.num_frames}")
    print(f"Total tasks    : {dataset.meta.total_tasks}")


if __name__ == "__main__":
    tyro.cli(main)
