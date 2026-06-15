"""
Compute combined normalization statistics across all 10 RoboTwin tasks.

Reads observation.state and action columns directly from each dataset's parquet
files (no image loading), computes global mean/std/q01/q99, and saves to:
  assets/<config_name>/all_tasks_robotwin/norm_stats.json

Override the LeRobot cache location with the LEROBOT_HOME environment variable.
Override the output directory with --assets-dir.
"""

import argparse
import json
import os
import numpy as np
import pandas as pd
from pathlib import Path

DATASETS = [
    "handover_block_robotwin",
    "adjust_bottle_robotwin",
    "click_bell_robotwin",
    "grab_roller_robotwin",
    "lift_pot_robotwin",
    "open_laptop_robotwin",
    "pick_diverse_bottles_robotwin",
    "place_bread_skillet_robotwin",
    "place_burger_fries_robotwin",
    "place_shoe_robotwin",
]

CONFIG_NAME = "pi05_multi_task_lora"
REPO_ID = "all_tasks_robotwin"


def _default_lerobot_home() -> Path:
    env = os.environ.get("LEROBOT_HOME")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "huggingface" / "lerobot"


def load_states_actions(datasets: list[str], lerobot_home: Path) -> tuple[np.ndarray, np.ndarray]:
    all_states, all_actions = [], []

    for name in datasets:
        chunk_dir = lerobot_home / name / "data" / "chunk-000"
        parquet_files = sorted(chunk_dir.glob("*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found in {chunk_dir}")

        print(f"  {name}: {len(parquet_files)} episodes")
        for pf in parquet_files:
            df = pd.read_parquet(pf, columns=["observation.state", "action"])
            states = np.vstack(df["observation.state"].values).astype(np.float32)
            actions = np.vstack(df["action"].values).astype(np.float32)
            all_states.append(states)
            all_actions.append(actions)

    return np.vstack(all_states), np.vstack(all_actions)


def compute_stats(arr: np.ndarray) -> dict:
    return {
        "mean": arr.mean(axis=0).tolist(),
        "std": arr.std(axis=0).tolist(),
        "q01": np.percentile(arr, 1, axis=0).tolist(),
        "q99": np.percentile(arr, 99, axis=0).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="Compute multitask normalization statistics.")
    parser.add_argument(
        "--lerobot-home",
        type=Path,
        default=_default_lerobot_home(),
        help="Root directory of LeRobot cached datasets. Defaults to LEROBOT_HOME env var, "
             "or ~/.cache/huggingface/lerobot.",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=None,
        help="Output directory for norm_stats.json. Defaults to assets/<config>/<repo_id> "
             "relative to the current working directory.",
    )
    args = parser.parse_args()

    lerobot_home: Path = args.lerobot_home
    print(f"Using LeRobot home: {lerobot_home}")

    print("Loading states and actions from all datasets...")
    states, actions = load_states_actions(DATASETS, lerobot_home)
    print(f"\nTotal frames: {len(states)}")
    print(f"State dim: {states.shape[1]}  |  Action dim: {actions.shape[1]}")

    print("\nComputing statistics...")
    norm_stats = {
        "norm_stats": {
            "state": compute_stats(states),
            "actions": compute_stats(actions),
        }
    }

    out_dir: Path = args.assets_dir or (Path("assets") / CONFIG_NAME / REPO_ID)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "norm_stats.json"
    out_path.write_text(json.dumps(norm_stats, indent=2))
    print(f"\nSaved: {out_path}")

    for key in ("state", "actions"):
        m = np.array(norm_stats["norm_stats"][key]["mean"])
        s = np.array(norm_stats["norm_stats"][key]["std"])
        print(f"  {key}: mean range [{m.min():.3f}, {m.max():.3f}]  std range [{s.min():.3f}, {s.max():.3f}]")


if __name__ == "__main__":
    main()
