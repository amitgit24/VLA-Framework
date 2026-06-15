"""Step 3 — Compute Normalization Statistics from LeRobot Parquet Files.

Reads observation.state and action columns directly from each dataset's parquet
files (no image loading), computes mean / std / q01 / q99 for each key, and
saves a norm_stats.json used by the training pipeline.

Supports both:
  - Single-task: reads one repo_id
  - Multi-task:  reads all TASKS from pipeline_config (default)

Output:
  assets/{NORM_STATS_CONFIG_NAME}/{repo_id}/norm_stats.json

Usage:
  # Multi-task stats (over all 10 RoboTwin datasets):
  python step3_compute_norm_stats.py

  # Single-task stats:
  python step3_compute_norm_stats.py --repo-id handover_block_robotwin
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline_config import (
    ASSETS_DIR,
    LEROBOT_HOME,
    MERGED_REPO_ID,
    NORM_STATS_CONFIG_NAME,
    NORM_STATS_KEYS,
    TASKS,
)

PARQUET_COLUMNS = ["observation.state", "action"]


def load_arrays_from_dataset(repo_id: str) -> dict[str, np.ndarray]:
    """Load all frames from a single LeRobot dataset as stacked numpy arrays."""
    chunk_dir = LEROBOT_HOME / repo_id / "data" / "chunk-000"
    parquet_files = sorted(chunk_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {chunk_dir}")

    cols: dict[str, list[np.ndarray]] = {k: [] for k in PARQUET_COLUMNS}
    for pf in parquet_files:
        df = pd.read_parquet(pf, columns=PARQUET_COLUMNS)
        for col in PARQUET_COLUMNS:
            cols[col].append(np.vstack(df[col].values).astype(np.float32))

    return {col: np.vstack(arrs) for col, arrs in cols.items()}


def compute_stats(arr: np.ndarray) -> dict:
    return {
        "mean": arr.mean(axis=0).tolist(),
        "std":  arr.std(axis=0).tolist(),
        "q01":  np.percentile(arr, 1,  axis=0).tolist(),
        "q99":  np.percentile(arr, 99, axis=0).tolist(),
    }


def compute_for_datasets(repo_ids: list[str]) -> dict:
    """Aggregate stats over one or more LeRobot datasets."""
    all_states, all_actions = [], []

    for repo_id in repo_ids:
        print(f"  Loading {repo_id} …")
        arrays = load_arrays_from_dataset(repo_id)
        all_states.append(arrays["observation.state"])
        all_actions.append(arrays["action"])

    states  = np.vstack(all_states)
    actions = np.vstack(all_actions)

    print(f"\nTotal frames : {len(states)}")
    print(f"State dim    : {states.shape[1]}")
    print(f"Action dim   : {actions.shape[1]}")

    return {
        "norm_stats": {
            "state":   compute_stats(states),
            "actions": compute_stats(actions),
        }
    }


def save_norm_stats(norm_stats: dict, config_name: str, repo_id: str) -> Path:
    out_dir = ASSETS_DIR / config_name / repo_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "norm_stats.json"
    out_path.write_text(json.dumps(norm_stats, indent=2))
    return out_path


def print_summary(norm_stats: dict) -> None:
    for key in ("state", "actions"):
        m = np.array(norm_stats["norm_stats"][key]["mean"])
        s = np.array(norm_stats["norm_stats"][key]["std"])
        print(f"  {key:10s}  mean [{m.min():.4f}, {m.max():.4f}]  "
              f"std [{s.min():.4f}, {s.max():.4f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: Compute normalization statistics")
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Single repo_id to compute stats for. Omit for multi-task stats over all TASKS.",
    )
    parser.add_argument(
        "--config-name",
        default=NORM_STATS_CONFIG_NAME,
        help=f"Sub-folder under assets/ (default: {NORM_STATS_CONFIG_NAME})",
    )
    args = parser.parse_args()

    if args.repo_id:
        repo_ids = [args.repo_id]
        output_repo_id = args.repo_id
    else:
        repo_ids = [repo_id for _, repo_id in TASKS]
        output_repo_id = MERGED_REPO_ID

    print(f"Computing norm stats over {len(repo_ids)} dataset(s)…")
    norm_stats = compute_for_datasets(repo_ids)
    out_path = save_norm_stats(norm_stats, args.config_name, output_repo_id)

    print(f"\nSaved → {out_path}")
    print_summary(norm_stats)


if __name__ == "__main__":
    main()
