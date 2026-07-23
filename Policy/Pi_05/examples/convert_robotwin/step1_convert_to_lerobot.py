"""Step 1 — Raw RoboTwin HDF5 → LeRobot v2.x dataset (direct, no intermediate).

Reads RoboTwin episodes for ONE task and writes a LeRobot dataset to
    ~/.cache/huggingface/lerobot/<repo_id>/

Raw RoboTwin layout (per episode):
  <RAW_DATA_ROOT>/<task>/
    data/episode{i}.hdf5
      /joint_action/vector   (T, 14)   L arm(6)+L grip+R arm(6)+R grip   ← "joint" source
      /endpose/left_endpose  (T, 7)    [x,y,z,qw,qx,qy,qz]               ┐
      /endpose/left_gripper  (T,)                                        ├ "endpose" source (16)
      /endpose/right_endpose (T, 7)                                      │
      /endpose/right_gripper (T,)                                        ┘
      /observation/head_camera/rgb   (T,)  JPEG bytes
      /observation/left_camera/rgb   (T,)  JPEG bytes
      /observation/right_camera/rgb  (T,)  JPEG bytes
    instruction.json   {"task": ..., "instructions": {"episode_0": "...", ...}}

Output (written by the LeRobot library):
  ~/.cache/huggingface/lerobot/<repo_id>/
    data/chunk-000/episode_XXXXXX.parquet
    meta/info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl

Usage:
  python step1_convert_to_lerobot.py handover_block handover_block_robotwin
  python step1_convert_to_lerobot.py handover_block handover_block_robotwin --num-episodes 50
  python step1_convert_to_lerobot.py handover_block handover_block_robotwin --source endpose
"""

import argparse
import dataclasses
import json
import random
import re
import shutil
from pathlib import Path
from typing import Literal

import cv2
import h5py
import numpy as np
import torch
import tqdm

from config import (
    ACTION_CONVENTION,
    CAMERA_MAP,
    EPISODES_PER_TASK,
    FPS,
    IMAGE_WRITER_PROCESSES,
    IMAGE_WRITER_THREADS,
    LEROBOT_HOME,
    MOTORS,
    RAW_DATA_ROOT,
    ROBOT_TYPE,
    STATE_ACTION_SOURCE,
    STATE_KEYS,
    TOLERANCE_S,
    USE_VIDEOS,
)

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = USE_VIDEOS
    tolerance_s: float = TOLERANCE_S
    image_writer_processes: int = IMAGE_WRITER_PROCESSES
    image_writer_threads: int = IMAGE_WRITER_THREADS
    video_backend: str | None = None


DEFAULT_CONFIG = DatasetConfig()


# ── Raw readers ───────────────────────────────────────────────────────────────
def _decode_rgb(raw_frames: np.ndarray) -> np.ndarray:
    """Decode a (T,) array of JPEG byte-strings → (T, H, W, 3) uint8 (BGR)."""
    decoded = []
    for raw in raw_frames:
        bits = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(bits, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("JPEG decode failed for a frame")
        decoded.append(img)
    return np.asarray(decoded)


def load_state_action(f: h5py.File, source: str) -> np.ndarray:
    """Return the full (T, D) state array by concatenating the active lane's
    HDF5 keys (STATE_KEYS, from robotwin_lanes). A 1-D (T,) key (e.g. a gripper)
    becomes (T, 1). `source` is kept for messaging/back-compat only."""
    parts = []
    for key in STATE_KEYS:
        arr = np.asarray(f[key][()])
        if arr.ndim == 1:
            arr = arr[:, None]
        parts.append(arr.astype(np.float32))
    return np.concatenate(parts, axis=1)


def load_episode(hdf5_path: Path, source: str):
    """Load one raw episode → (state, action, images, n_frames)."""
    with h5py.File(hdf5_path, "r") as f:
        full = load_state_action(f, source)                            # (T, D)

        if ACTION_CONVENTION == "next_frame":
            state = full[:-1]
            action = full[1:]
        elif ACTION_CONVENTION == "same_frame":
            state = full
            action = full.copy()
        else:
            raise ValueError(f"Unknown ACTION_CONVENTION: {ACTION_CONVENTION!r}")

        n_frames = state.shape[0]

        images: dict[str, np.ndarray] = {}
        for raw_cam, lerobot_cam in CAMERA_MAP.items():
            frames = _decode_rgb(f[f"/observation/{raw_cam}/rgb"][()])  # (T, H, W, 3)
            images[lerobot_cam] = frames[:n_frames]                     # align to state length

    return torch.from_numpy(state), torch.from_numpy(action), images, n_frames


def probe_image_shape(hdf5_path: Path) -> tuple[int, int, int]:
    """Return (C, H, W) by decoding the first head_camera frame."""
    head_cam = next(iter(CAMERA_MAP))
    with h5py.File(hdf5_path, "r") as f:
        raw = f[f"/observation/{head_cam}/rgb"][0]
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    return (3, h, w)


# ── Instructions ────────────────────────────────────────────────────────────
def load_instruction(raw_task_dir: Path, episode_idx: int) -> str:
    """Resolve the language instruction for one episode.

    Handles the canonical RoboTwin form and several "little difference" variants:
      {"task": ..., "instructions": {"episode_0": "..."}}        ← canonical, custom-curated
                                                                     (see Dataset/raw_data/README.md
                                                                     and task_instruction_map.txt)
      {"instructions": {"0": "..."}}                              ← bare index keys
      {"instructions": ["...", "..."]}                            ← flat list (use first)
      {"instructions": "..."}                                     ← single string
      instructions/episode{i}.json  with {"seen": [...]}          ← RoboTwin2.0 HF download format
    Falls back to the task folder name.

    The RoboTwin2.0 HF dataset (huggingface.co/datasets/TianxingChen/RoboTwin2.0) ships
    per-task `instructions/episode{i}.json` files, but typically only ~100 of them even
    when a task has more episodes than that. So when the exact per-episode file is
    missing, we randomly pick one of the available instruction files for that task (and
    randomly pick a string from its "seen" pool) instead of falling back to the bare
    task name. The pick is seeded by (task, episode) so re-running the conversion is
    reproducible.
    """
    fallback = raw_task_dir.name.replace("_", " ")

    canonical = raw_task_dir / "instruction.json"
    if canonical.exists():
        instr = json.loads(canonical.read_text()).get("instructions")
        if isinstance(instr, dict):
            for key in (f"episode_{episode_idx}", f"episode{episode_idx}", str(episode_idx)):
                if key in instr and instr[key]:
                    return instr[key]
        elif isinstance(instr, list) and instr:
            return instr[0]
        elif isinstance(instr, str) and instr:
            return instr

    instructions_dir = raw_task_dir / "instructions"

    def _pick(pool_path: Path) -> str | None:
        data = json.loads(pool_path.read_text())
        pool = data.get("seen") or data.get("instructions")
        if isinstance(pool, list) and pool:
            return random.Random((raw_task_dir.name, episode_idx, pool_path.name)).choice(pool)
        if isinstance(pool, str) and pool:
            return pool
        return None

    exact = instructions_dir / f"episode{episode_idx}.json"
    if exact.exists():
        picked = _pick(exact)
        if picked:
            return picked

    if instructions_dir.is_dir():
        available = sorted(instructions_dir.glob("episode*.json"))
        if available:
            chosen = random.Random((raw_task_dir.name, episode_idx)).choice(available)
            picked = _pick(chosen)
            if picked:
                return picked

    return fallback


def _episode_index(hdf5_path: Path) -> int:
    m = re.search(r"episode(\d+)\.hdf5$", hdf5_path.name)
    return int(m.group(1)) if m else -1


def list_episodes(raw_task_dir: Path) -> list[Path]:
    """Return episodeN.hdf5 paths sorted by numeric index."""
    data_dir = raw_task_dir / "data"
    files = list(data_dir.glob("episode*.hdf5"))
    return sorted(files, key=_episode_index)


# ── LeRobot dataset construction ──────────────────────────────────────────────
def create_empty_dataset(
    repo_id: str,
    image_shape: tuple[int, int, int],
    cfg: DatasetConfig = DEFAULT_CONFIG,
) -> LeRobotDataset:
    features: dict = {
        "observation.state": {"dtype": "float32", "shape": (len(MOTORS),), "names": [MOTORS]},
        "action":            {"dtype": "float32", "shape": (len(MOTORS),), "names": [MOTORS]},
    }
    mode = "video" if cfg.use_videos else "image"
    for cam in CAMERA_MAP.values():
        features[f"observation.images.{cam}"] = {
            "dtype": mode,
            "shape": image_shape,
            "names": ["channels", "height", "width"],
        }

    dest = LEROBOT_HOME / repo_id
    if dest.exists():
        print(f"Removing existing dataset at {dest}")
        shutil.rmtree(dest)

    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=FPS,
        robot_type=ROBOT_TYPE,
        features=features,
        use_videos=cfg.use_videos,
        tolerance_s=cfg.tolerance_s,
        image_writer_processes=cfg.image_writer_processes,
        image_writer_threads=cfg.image_writer_threads,
        video_backend=cfg.video_backend,
    )


def convert_task(
    task_name: str,
    repo_id: str,
    num_episodes: int | None = EPISODES_PER_TASK,
    source: str = STATE_ACTION_SOURCE,
    raw_data_root: Path = RAW_DATA_ROOT,
    push_to_hub: bool = False,
) -> None:
    raw_task_dir = raw_data_root / task_name
    if not raw_task_dir.exists():
        raise FileNotFoundError(f"Raw task directory not found: {raw_task_dir}")

    episode_files = list_episodes(raw_task_dir)
    if not episode_files:
        raise RuntimeError(f"No episode*.hdf5 files found in {raw_task_dir / 'data'}")
    if num_episodes is not None:
        episode_files = episode_files[:num_episodes]

    image_shape = probe_image_shape(episode_files[0])
    print(f"Task '{task_name}' → repo '{repo_id}'")
    print(f"  source={source} ({len(MOTORS)}-dim) | episodes={len(episode_files)} | image={image_shape}")

    dataset = create_empty_dataset(repo_id, image_shape)

    for ep_path in tqdm.tqdm(episode_files, desc="Converting episodes"):
        ep_idx = _episode_index(ep_path)
        state, action, images, n_frames = load_episode(ep_path, source)
        instruction = load_instruction(raw_task_dir, ep_idx)

        for i in range(n_frames):
            frame: dict = {
                "observation.state": state[i],
                "action":            action[i],
                "task":              instruction,
            }
            for cam, arr in images.items():
                frame[f"observation.images.{cam}"] = arr[i]
            dataset.add_frame(frame)

        dataset.save_episode()

    if push_to_hub:
        dataset.push_to_hub()

    print(f"Saved → {LEROBOT_HOME / repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: Raw RoboTwin HDF5 → LeRobot dataset")
    parser.add_argument("task_name", help="Raw task folder under RAW_DATA_ROOT (e.g. handover_block)")
    parser.add_argument("repo_id", help="LeRobot repo id (e.g. handover_block_robotwin)")
    parser.add_argument("--num-episodes", type=int, default=EPISODES_PER_TASK,
                        help="Cap on episodes to convert (default from config; omit/-1 for all)")
    parser.add_argument("--source", choices=["joint", "endpose"], default=STATE_ACTION_SOURCE,
                        help="State/action source (default from config)")
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args()

    num_episodes = None if (args.num_episodes is not None and args.num_episodes < 0) else args.num_episodes

    if args.source != STATE_ACTION_SOURCE:
        raise SystemExit(
            f"--source={args.source} differs from config STATE_ACTION_SOURCE={STATE_ACTION_SOURCE!r}.\n"
            "MOTORS/STATE_DIM are derived in config.py; edit STATE_ACTION_SOURCE there so the whole "
            "pipeline (norm stats, feature shapes) stays consistent."
        )

    convert_task(
        task_name=args.task_name,
        repo_id=args.repo_id,
        num_episodes=num_episodes,
        source=args.source,
        push_to_hub=args.push_to_hub,
    )


if __name__ == "__main__":
    main()
