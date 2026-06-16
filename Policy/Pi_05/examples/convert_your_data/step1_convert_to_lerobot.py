"""Step 1 — Any source (via adapter) → per-task LeRobot dataset(s).

Format-agnostic: it instantiates the adapter named by config.source_format,
streams EpisodeData, applies the action convention, and writes a LeRobot dataset
per task to ~/.cache/huggingface/lerobot/<repo_id>/.

Images are stored inline in parquet (image mode) so step3 can merge by copying
parquet only.

Usage:
  python step1_convert_to_lerobot.py --config my_dataset_config.json
  python step1_convert_to_lerobot.py --config my_dataset_config.json --only handover_block
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch
import tqdm

from adapters import get_adapter
from config_schema import DatasetConfig

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

LEROBOT_HOME = Path.home() / ".cache/huggingface/lerobot"


def apply_convention(state: np.ndarray, action: np.ndarray, convention: str):
    """Align state/action per the chosen convention. Returns (state, action, n_frames)."""
    if convention == "next_frame":
        state_out = state[:-1]
        action_out = state[1:]
    elif convention == "same_frame":
        n = min(len(state), len(action))
        state_out, action_out = state[:n], action[:n]
    else:
        raise ValueError(f"Unknown action_convention: {convention!r}")
    return state_out.astype(np.float32), action_out.astype(np.float32), len(state_out)


def make_features(cfg: DatasetConfig, image_shape: tuple[int, int, int]) -> dict:
    motors = cfg.motors()
    features: dict = {
        "observation.state": {"dtype": "float32", "shape": (cfg.state_dim,), "names": [motors]},
        "action":            {"dtype": "float32", "shape": (cfg.action_dim,), "names": [motors]},
    }
    for cam in cfg.cameras:
        features[f"observation.images.{cam.lerobot_name}"] = {
            "dtype": "image",
            "shape": list(image_shape),
            "names": ["channels", "height", "width"],
        }
    return features


def create_dataset(cfg: DatasetConfig, repo_id: str, image_shape) -> LeRobotDataset:
    dest = LEROBOT_HOME / repo_id
    if dest.exists():
        print(f"Removing existing dataset at {dest}")
        shutil.rmtree(dest)
    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=cfg.fps,
        robot_type=cfg.robot_type,
        features=make_features(cfg, image_shape),
        use_videos=False,                 # image mode → inline parquet (merge-friendly)
        image_writer_processes=10,
        image_writer_threads=5,
    )


def convert_one_task(cfg: DatasetConfig, adapter, raw_task: str, repo_id: str) -> None:
    episodes = adapter.list_episodes(raw_task)
    image_shape = tuple(cfg.image_shape) if cfg.image_shape else adapter.probe_image_shape(raw_task, episodes[0])
    print(f"\nTask '{raw_task}' → '{repo_id}'  | episodes={len(episodes)} | image={image_shape}")

    dataset = create_dataset(cfg, repo_id, image_shape)

    for handle in tqdm.tqdm(episodes, desc="Converting episodes"):
        ep = adapter.load_episode(raw_task, handle)
        state, action, n_frames = apply_convention(ep.state, ep.action, cfg.action_convention)

        if state.shape[1] != cfg.state_dim:
            raise ValueError(f"{raw_task}: state dim {state.shape[1]} != config state_dim {cfg.state_dim}")

        for i in range(n_frames):
            frame: dict = {
                "observation.state": torch.from_numpy(state[i]),
                "action":            torch.from_numpy(action[i]),
                "task":              ep.instruction,
            }
            for cam in cfg.cameras:
                frame[f"observation.images.{cam.lerobot_name}"] = ep.images[cam.lerobot_name][i]
            dataset.add_frame(frame)

        dataset.save_episode()

    print(f"Saved → {LEROBOT_HOME / repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: any source → LeRobot dataset(s)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--only", default=None, help="convert just this raw task name")
    args = parser.parse_args()

    cfg = DatasetConfig.load(args.config)
    adapter = get_adapter(cfg)

    tasks = adapter.list_tasks()
    if args.only:
        tasks = [(r, p) for r, p in tasks if r == args.only]
        if not tasks:
            raise SystemExit(f"--only {args.only!r} not found in config tasks")

    print(f"Source format: {cfg.source_format} | tasks: {len(tasks)} | "
          f"state/action dim: {cfg.state_dim}/{cfg.action_dim} ({cfg.action_convention})")
    for raw_task, repo_id in tasks:
        convert_one_task(cfg, adapter, raw_task, repo_id)


if __name__ == "__main__":
    main()
