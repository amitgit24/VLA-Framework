"""Step 1 — Raw ALOHA HDF5 → LeRobot v2.0 Dataset.

Raw ALOHA episode layout:
  {raw_dir}/episode_0.hdf5
    /observations/qpos     (N, 14)   joint angles
    /observations/qvel     (N, 14)   joint velocities  [optional]
    /observations/effort   (N, 14)   joint efforts     [optional]
    /observations/images/
        cam_high           (N,)      JPEG bytes  OR  (N, H, W, 3) uint8
        cam_low            (N,)      JPEG bytes  OR  (N, H, W, 3) uint8
        cam_left_wrist     (N,)      JPEG bytes  OR  (N, H, W, 3) uint8
        cam_right_wrist    (N,)      JPEG bytes  OR  (N, H, W, 3) uint8
    /action                (N, 14)

Output:
  ~/.cache/huggingface/lerobot/<repo_id>/
    data/chunk-000/episode_XXXXXX.parquet
    meta/info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl
    videos/  (if use_videos=True)

Usage:
  python step1_convert_to_lerobot.py \
      --raw-dir /path/to/aloha/episodes \
      --repo-id my_org/my_aloha_task \
      --task "Pick up the red block"

  # Skip push to hub (default — local only):
  python step1_convert_to_lerobot.py --raw-dir /data/aloha --repo-id org/ds --task "task desc"

  # Mobile ALOHA variant:
  python step1_convert_to_lerobot.py --raw-dir /data --repo-id org/mobile --task "..." --mobile
"""

import dataclasses
import os
import shutil
from pathlib import Path
from typing import Literal

import cv2
import h5py
import numpy as np
import torch
import tqdm
import tyro

from pipeline_config import (
    CAMERAS,
    DEFAULT_REPO_ID,
    DEFAULT_TASK_INSTRUCTION,
    FPS,
    IMAGE_WRITER_PROCESSES,
    IMAGE_WRITER_THREADS,
    LEROBOT_HOME,
    MOTORS,
    TOLERANCE_S,
    USE_VIDEOS,
)

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos:             bool       = USE_VIDEOS
    tolerance_s:            float      = TOLERANCE_S
    image_writer_processes: int        = IMAGE_WRITER_PROCESSES
    image_writer_threads:   int        = IMAGE_WRITER_THREADS
    video_backend:          str | None = None


DEFAULT_CFG = DatasetConfig()


# ── Schema introspection ───────────────────────────────────────────────────────

def probe_cameras(hdf5_files: list[Path]) -> list[str]:
    """Return camera names present in the first HDF5 file, excluding depth channels."""
    with h5py.File(hdf5_files[0], "r") as ep:
        return [k for k in ep["/observations/images"].keys() if "depth" not in k]


def probe_image_shape(hdf5_files: list[Path], camera: str) -> tuple[int, int, int]:
    """Return (C, H, W) from the first frame of the given camera."""
    with h5py.File(hdf5_files[0], "r") as ep:
        raw = ep[f"/observations/images/{camera}"]
        if raw.ndim == 4:
            h, w = raw.shape[1], raw.shape[2]
        else:
            bits = np.frombuffer(raw[0], np.uint8)
            img  = cv2.imdecode(bits, cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
    return (3, h, w)


def has_velocity(hdf5_files: list[Path]) -> bool:
    with h5py.File(hdf5_files[0], "r") as ep:
        return "/observations/qvel" in ep


def has_effort(hdf5_files: list[Path]) -> bool:
    with h5py.File(hdf5_files[0], "r") as ep:
        return "/observations/effort" in ep


# ── Dataset creation ───────────────────────────────────────────────────────────

def create_empty_dataset(
    repo_id:       str,
    cameras:       list[str],
    image_shape:   tuple[int, int, int],
    *,
    with_velocity: bool = False,
    with_effort:   bool = False,
    is_mobile:     bool = False,
    mode:          Literal["video", "image"] = "video",
    cfg:           DatasetConfig = DEFAULT_CFG,
) -> LeRobotDataset:
    features: dict = {
        "observation.state": {"dtype": "float32", "shape": (len(MOTORS),), "names": [MOTORS]},
        "action":            {"dtype": "float32", "shape": (len(MOTORS),), "names": [MOTORS]},
    }
    if with_velocity:
        features["observation.velocity"] = {
            "dtype": "float32", "shape": (len(MOTORS),), "names": [MOTORS]
        }
    if with_effort:
        features["observation.effort"] = {
            "dtype": "float32", "shape": (len(MOTORS),), "names": [MOTORS]
        }
    for cam in cameras:
        features[f"observation.images.{cam}"] = {
            "dtype":  mode,
            "shape":  image_shape,
            "names":  ["channels", "height", "width"],
        }

    dest = LEROBOT_HOME / repo_id
    if dest.exists():
        shutil.rmtree(dest)

    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=FPS,
        robot_type="mobile_aloha" if is_mobile else "aloha",
        features=features,
        use_videos=cfg.use_videos,
        tolerance_s=cfg.tolerance_s,
        image_writer_processes=cfg.image_writer_processes,
        image_writer_threads=cfg.image_writer_threads,
        video_backend=cfg.video_backend,
    )


# ── Data loading ───────────────────────────────────────────────────────────────

def decode_images(raw_dataset) -> np.ndarray:
    """Decode a h5py dataset of JPEG bytes or raw uint8 frames into (N, H, W, 3)."""
    if raw_dataset.ndim == 4:
        return raw_dataset[:]

    decoded = []
    for raw in raw_dataset:
        bits = np.frombuffer(raw, np.uint8)
        decoded.append(cv2.imdecode(bits, cv2.IMREAD_COLOR))
    return np.array(decoded)


def load_episode(
    ep_path: Path,
    cameras: list[str],
) -> tuple[torch.Tensor, torch.Tensor, dict[str, np.ndarray], torch.Tensor | None, torch.Tensor | None]:
    with h5py.File(ep_path, "r") as ep:
        state  = torch.from_numpy(ep["/observations/qpos"][:])
        action = torch.from_numpy(ep["/action"][:])

        velocity = torch.from_numpy(ep["/observations/qvel"][:])  \
            if "/observations/qvel" in ep else None
        effort = torch.from_numpy(ep["/observations/effort"][:]) \
            if "/observations/effort" in ep else None

        imgs = {cam: decode_images(ep[f"/observations/images/{cam}"]) for cam in cameras}

    return state, action, imgs, velocity, effort


# ── Dataset population ─────────────────────────────────────────────────────────

def populate_dataset(
    dataset:    LeRobotDataset,
    hdf5_files: list[Path],
    cameras:    list[str],
    task:       str,
    episodes:   list[int] | None = None,
) -> LeRobotDataset:
    indices = episodes if episodes is not None else range(len(hdf5_files))

    for ep_idx in tqdm.tqdm(indices, desc="Converting episodes"):
        state, action, imgs, velocity, effort = load_episode(hdf5_files[ep_idx], cameras)
        n_frames = state.shape[0]

        for i in range(n_frames):
            frame: dict = {
                "observation.state": state[i],
                "action":            action[i],
                "task":              task,
            }
            for cam, arr in imgs.items():
                frame[f"observation.images.{cam}"] = arr[i]
            if velocity is not None:
                frame["observation.velocity"] = velocity[i]
            if effort is not None:
                frame["observation.effort"] = effort[i]
            dataset.add_frame(frame)

        dataset.save_episode()

    return dataset


# ── Main entry point ───────────────────────────────────────────────────────────

def convert_aloha(
    raw_dir:     Path,
    repo_id:     str   = DEFAULT_REPO_ID,
    task:        str   = DEFAULT_TASK_INSTRUCTION,
    episodes:    list[int] | None = None,
    mode:        Literal["video", "image"] = "video",
    mobile:      bool  = False,
    push_to_hub: bool  = False,
    dataset_cfg: DatasetConfig = DEFAULT_CFG,
) -> None:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    hdf5_files = sorted(raw_dir.glob("episode_*.hdf5"))
    if not hdf5_files:
        # also search subdirectories (one episode per sub-folder)
        hdf5_files = sorted(raw_dir.rglob("episode_*.hdf5"))
    if not hdf5_files:
        raise RuntimeError(f"No episode_*.hdf5 files found under {raw_dir}")

    cameras     = probe_cameras(hdf5_files)
    image_shape = probe_image_shape(hdf5_files, cameras[0])
    print(f"Found {len(hdf5_files)} episodes | cameras: {cameras} | shape: {image_shape}")

    dataset = create_empty_dataset(
        repo_id,
        cameras,
        image_shape,
        with_velocity=has_velocity(hdf5_files),
        with_effort=has_effort(hdf5_files),
        is_mobile=mobile,
        mode=mode,
        cfg=dataset_cfg,
    )
    dataset = populate_dataset(dataset, hdf5_files, cameras, task, episodes)

    if push_to_hub:
        dataset.push_to_hub()

    print(f"Saved → {LEROBOT_HOME / repo_id}")


if __name__ == "__main__":
    tyro.cli(convert_aloha)
