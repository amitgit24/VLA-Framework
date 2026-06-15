"""Step 2 — Compute Normalization Statistics for the LIBERO LeRobot Dataset.

Reads state and action columns from all parquet files in the dataset (no image
loading) and computes mean / std / q01 / q99 per dimension.

LIBERO column names differ from ALOHA — uses "state" and "actions" (not "action").

Output:
  assets/{NORM_STATS_CONFIG_NAME}/{repo_id}/norm_stats.json

Usage:
  python step2_compute_norm_stats.py
  python step2_compute_norm_stats.py --repo-id your_hf_username/libero
  python step2_compute_norm_stats.py --repo-id org/libero --config-name my_config
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline_config import ASSETS_DIR, LEROBOT_HOME, NORM_STATS_CONFIG_NAME, REPO_ID

# LIBERO uses "state" + "actions" (plural) — different from ALOHA's "action"
PARQUET_COLUMNS = ["state", "actions"]


def load_arrays(repo_id: str) -> dict[str, np.ndarray]:
    chunk_dir = LEROBOT_HOME / repo_id / "data" / "chunk-000"
    parquet_files = sorted(chunk_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {chunk_dir}")

    buckets: dict[str, list[np.ndarray]] = {k: [] for k in PARQUET_COLUMNS}
    for pf in parquet_files:
        df = pd.read_parquet(pf, columns=PARQUET_COLUMNS)
        for col in PARQUET_COLUMNS:
            buckets[col].append(np.vstack(df[col].values).astype(np.float32))

    return {col: np.vstack(arrs) for col, arrs in buckets.items()}


def compute_stats(arr: np.ndarray) -> dict:
    return {
        "mean": arr.mean(axis=0).tolist(),
        "std":  arr.std(axis=0).tolist(),
        "q01":  np.percentile(arr, 1,  axis=0).tolist(),
        "q99":  np.percentile(arr, 99, axis=0).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Compute LIBERO normalization stats")
    parser.add_argument("--repo-id",     default=REPO_ID)
    parser.add_argument("--config-name", default=NORM_STATS_CONFIG_NAME)
    args = parser.parse_args()

    print(f"Loading data from {args.repo_id} …")
    arrays = load_arrays(args.repo_id)

    states  = arrays["state"]
    actions = arrays["actions"]
    print(f"Total frames: {len(states)}  |  state dim: {states.shape[1]}  |  action dim: {actions.shape[1]}")

    norm_stats = {
        "norm_stats": {
            "state":   compute_stats(states),
            "actions": compute_stats(actions),
        }
    }

    out_dir  = ASSETS_DIR / args.config_name / args.repo_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "norm_stats.json"
    out_path.write_text(json.dumps(norm_stats, indent=2))
    print(f"Saved → {out_path}")

    for key in ("state", "actions"):
        m = np.array(norm_stats["norm_stats"][key]["mean"])
        s = np.array(norm_stats["norm_stats"][key]["std"])
        print(f"  {key:10s}  mean [{m.min():.4f}, {m.max():.4f}]  std [{s.min():.4f}, {s.max():.4f}]")


if __name__ == "__main__":
    main()
