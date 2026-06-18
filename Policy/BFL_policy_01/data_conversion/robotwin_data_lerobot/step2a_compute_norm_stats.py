"""Step 2a — Compute state/action normalization stats → dataset_stats.json.

Reads observation.state and action columns from the dataset's parquet files and
writes a ``dataset_stats.json`` *inside the dataset root* in the format the QWEN
trainers expect:

    <TRAINING_DATA_ROOT>/<repo_id>/dataset_stats.json
    {
      "<repo_id>": {
        "state":  {"p01": [...], "p99": [...], "min": [...], "max": [...],
                    "mean": [...], "std": [...]},
        "action": { ... same keys ... }
      }
    }

The loaders read ``dataset_stats[<basename(root_dir)>]["state"]["p01"/"p99"]`` to
min-max normalize the proprioceptive state to [-1, 1].  The top-level key therefore
MUST equal the dataset folder name (== repo_id).

Run AFTER step3 (stats are computed over the merged dataset).

Usage:
  python step2a_compute_norm_stats.py                          # merged dataset (MERGED_REPO_ID)
  python step2a_compute_norm_stats.py --repo-id some_other_repo
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import MERGED_REPO_ID, TRAINING_DATA_ROOT

PARQUET_COLUMNS = ["observation.state", "action"]


def load_arrays(repo_id: str) -> dict[str, np.ndarray]:
    chunk_dir = TRAINING_DATA_ROOT / repo_id / "data" / "chunk-000"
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
        "p01":  np.percentile(arr, 1,  axis=0).tolist(),
        "p99":  np.percentile(arr, 99, axis=0).tolist(),
        "min":  arr.min(axis=0).tolist(),
        "max":  arr.max(axis=0).tolist(),
        "mean": arr.mean(axis=0).tolist(),
        "std":  arr.std(axis=0).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2a: state/action stats → dataset_stats.json")
    parser.add_argument("--repo-id", default=MERGED_REPO_ID,
                        help=f"Dataset folder under TRAINING_DATA_ROOT (default: {MERGED_REPO_ID})")
    args = parser.parse_args()

    print(f"Computing dataset_stats for {args.repo_id} …")
    arrays = load_arrays(args.repo_id)
    states, actions = arrays["observation.state"], arrays["action"]
    print(f"  frames={len(states)}  state_dim={states.shape[1]}  action_dim={actions.shape[1]}")

    payload = {args.repo_id: {"state": compute_stats(states), "action": compute_stats(actions)}}

    out_path = TRAINING_DATA_ROOT / args.repo_id / "dataset_stats.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved → {out_path}")
    st = payload[args.repo_id]["state"]
    print(f"  state p01 [{min(st['p01']):.4f}, {max(st['p01']):.4f}]  "
          f"p99 [{min(st['p99']):.4f}, {max(st['p99']):.4f}]")


if __name__ == "__main__":
    main()
