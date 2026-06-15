"""Step 2 — Intermediate ALOHA-style HDF5 → LeRobot v2.0 Dataset.

Reads the output of step1 (one HDF5 + instructions.json per episode) and writes
a LeRobot dataset to ~/.cache/huggingface/lerobot/<repo_id>/.

Input layout (step1 output):
  processed_data/{task_name}-{N}/episode_{i}/
    episode_{i}.hdf5
      /action              (T, 16)
      /observations/qpos   (T, 16)
      /observations/images/cam_high        JPEG bytes
      /observations/images/cam_left_wrist  JPEG bytes
      /observations/images/cam_right_wrist JPEG bytes
    instructions.json      {"instructions": [...]}

Output:
  ~/.cache/huggingface/lerobot/<repo_id>/
    data/chunk-000/episode_XXXXXX.parquet
    meta/info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl
    videos/  (if use_videos=True)

Usage:
  python step2_convert_to_lerobot.py handover_block handover_block_robotwin
  python step2_convert_to_lerobot.py handover_block handover_block_robotwin --num-episodes 50
"""

import argparse
import dataclasses
import json
import random
import shutil
from pathlib import Path
from typing import Literal

import cv2
import h5py
import numpy as np
import torch
import tqdm

from pipeline_config import (
    CAMERAS,
    EPISODES_PER_TASK,
    FPS,
    IMAGE_WRITER_PROCESSES,
    IMAGE_WRITER_THREADS,
    INTERMEDIATE_ROOT,
    LEROBOT_HOME,
    MOTORS,
    TOLERANCE_S,
    USE_VIDEOS,
)

# LeRobot imports — must have lerobot installed
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

# CAMERA_MAP values in the intermediate HDF5 match the CAMERAS list
CAMERAS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = USE_VIDEOS
    tolerance_s: float = TOLERANCE_S
    image_writer_processes: int = IMAGE_WRITER_PROCESSES
    image_writer_threads: int = IMAGE_WRITER_THREADS
    video_backend: str | None = None


DEFAULT_CONFIG = DatasetConfig()


def probe_image_shape(hdf5_path: Path) -> tuple[int, int, int]:
    """Return (C, H, W) by decoding the first cam_high frame."""
    with h5py.File(hdf5_path, "r") as f:
        raw = f["/observations/images/cam_high"][0]
        bits = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(bits, cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    return (3, h, w)


def has_velocity(hdf5_path: Path) -> bool:
    with h5py.File(hdf5_path, "r") as f:
        return "/observations/qvel" in f


def has_effort(hdf5_path: Path) -> bool:
    with h5py.File(hdf5_path, "r") as f:
        return "/observations/effort" in f


def create_empty_dataset(
    repo_id: str,
    image_shape: tuple[int, int, int],
    *,
    with_velocity: bool = False,
    with_effort: bool = False,
    mode: Literal["video", "image"] = "video",
    cfg: DatasetConfig = DEFAULT_CONFIG,
) -> LeRobotDataset:
    features: dict = {
        "observation.state": {"dtype": "float32", "shape": (len(MOTORS),), "names": [MOTORS]},
        "action":            {"dtype": "float32", "shape": (len(MOTORS),), "names": [MOTORS]},
    }
    if with_velocity:
        features["observation.velocity"] = {"dtype": "float32", "shape": (len(MOTORS),), "names": [MOTORS]}
    if with_effort:
        features["observation.effort"] = {"dtype": "float32", "shape": (len(MOTORS),), "names": [MOTORS]}

    for cam in CAMERAS:
        features[f"observation.images.{cam}"] = {
            "dtype": mode,
            "shape": image_shape,
            "names": ["channels", "height", "width"],
        }

    dest = LEROBOT_HOME / repo_id
    if dest.exists():
        shutil.rmtree(dest)

    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=FPS,
        robot_type="aloha",
        features=features,
        use_videos=cfg.use_videos,
        tolerance_s=cfg.tolerance_s,
        image_writer_processes=cfg.image_writer_processes,
        image_writer_threads=cfg.image_writer_threads,
        video_backend=cfg.video_backend,
    )


def load_episode(ep_dir: Path) -> tuple[torch.Tensor, torch.Tensor, dict[str, np.ndarray], str]:
    """Load one intermediate episode. Returns state, action, images, instruction."""
    ep_idx = int(ep_dir.name.split("_")[-1])
    hdf5_path = ep_dir / f"episode_{ep_idx}.hdf5"
    instr_path = ep_dir / "instructions.json"

    instruction = ep_dir.parent.name.replace("_", " ")
    if instr_path.exists():
        data = json.loads(instr_path.read_text())
        options = data.get("instructions", [instruction])
        instruction = random.choice(options) if options else instruction

    with h5py.File(hdf5_path, "r") as f:
        state  = torch.from_numpy(f["/observations/qpos"][()])
        action = torch.from_numpy(f["/action"][()])

        imgs: dict[str, np.ndarray] = {}
        for cam in CAMERAS:
            raw_frames = f[f"/observations/images/{cam}"][()]
            if raw_frames.ndim == 1 or raw_frames.dtype.kind in ("S", "O"):
                decoded = []
                for raw in raw_frames:
                    bits = np.frombuffer(raw, np.uint8)
                    decoded.append(cv2.imdecode(bits, cv2.IMREAD_COLOR))
                imgs[cam] = np.array(decoded)
            else:
                imgs[cam] = raw_frames

    return state, action, imgs, instruction


def populate_dataset(
    dataset: LeRobotDataset,
    episode_dirs: list[Path],
) -> LeRobotDataset:
    for ep_dir in tqdm.tqdm(episode_dirs, desc="Converting episodes"):
        state, action, imgs, instruction = load_episode(ep_dir)
        n_frames = state.shape[0]

        for i in range(n_frames):
            frame: dict = {
                "observation.state": state[i],
                "action":            action[i],
                "task":              instruction,
            }
            for cam, arr in imgs.items():
                frame[f"observation.images.{cam}"] = arr[i]
            dataset.add_frame(frame)

        dataset.save_episode()

    return dataset


def convert_task(
    task_name: str,
    repo_id: str,
    num_episodes: int = EPISODES_PER_TASK,
    intermediate_root: Path = INTERMEDIATE_ROOT,
    mode: Literal["video", "image"] = "video",
    cfg: DatasetConfig = DEFAULT_CONFIG,
    push_to_hub: bool = False,
) -> None:
    task_dir = intermediate_root / f"{task_name}-{num_episodes}"
    if not task_dir.exists():
        raise FileNotFoundError(
            f"Intermediate data not found: {task_dir}\n"
            "Run step1_process_raw.py first."
        )

    episode_dirs = sorted(task_dir.glob("episode_*"))
    if not episode_dirs:
        raise RuntimeError(f"No episode_* directories found in {task_dir}")

    first_hdf5 = episode_dirs[0] / f"{episode_dirs[0].name}.hdf5"
    image_shape = probe_image_shape(first_hdf5)
    print(f"Detected image shape: {image_shape}  ({len(episode_dirs)} episodes)")

    dataset = create_empty_dataset(
        repo_id,
        image_shape,
        with_velocity=has_velocity(first_hdf5),
        with_effort=has_effort(first_hdf5),
        mode=mode,
        cfg=cfg,
    )
    dataset = populate_dataset(dataset, episode_dirs)

    if push_to_hub:
        dataset.push_to_hub()

    print(f"Saved → {LEROBOT_HOME / repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Intermediate HDF5 → LeRobot dataset")
    parser.add_argument("task_name", help="Task name (e.g. handover_block)")
    parser.add_argument("repo_id",   help="LeRobot repo id (e.g. handover_block_robotwin)")
    parser.add_argument("--num-episodes", type=int, default=EPISODES_PER_TASK)
    parser.add_argument("--intermediate-root", type=Path, default=INTERMEDIATE_ROOT)
    parser.add_argument("--mode", choices=["video", "image"], default="video")
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args()

    convert_task(
        task_name=args.task_name,
        repo_id=args.repo_id,
        num_episodes=args.num_episodes,
        intermediate_root=args.intermediate_root,
        mode=args.mode,
        push_to_hub=args.push_to_hub,
    )


if __name__ == "__main__":
    main()
