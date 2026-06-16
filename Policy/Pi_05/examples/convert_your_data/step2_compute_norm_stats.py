"""Step 2 — Compute state/action normalization statistics.

Reads observation.state and action from parquet, computes mean/std/q01/q99, and
writes (schema the pi05 trainer expects):

    <PI05_ROOT>/assets/<norm_stats_config_name>/<repo_id>/norm_stats.json
    { "norm_stats": { "state": {...}, "actions": {...} } }

norm_stats_config_name (in the config) MUST equal the TrainConfig.name you train
with — the trainer looks up <assets_base_dir>/<TrainConfig.name>/<repo_id>/.

For output_mode == "combined" it computes over the merged dataset; for
"individual" it computes one norm_stats.json per task.

Usage:
  python step2_compute_norm_stats.py --config my_dataset_config.json
  python step2_compute_norm_stats.py --config my_dataset_config.json --repo-id some_repo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config_schema import DatasetConfig

LEROBOT_HOME = Path.home() / ".cache/huggingface/lerobot"
PI05_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = PI05_ROOT / "assets"
COLUMNS = ["observation.state", "action"]


def load_arrays(repo_id: str) -> dict[str, np.ndarray]:
    chunk_dir = LEROBOT_HOME / repo_id / "data" / "chunk-000"
    files = sorted(chunk_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files in {chunk_dir}")
    cols: dict[str, list] = {c: [] for c in COLUMNS}
    for pf in files:
        df = pd.read_parquet(pf, columns=COLUMNS)
        for c in COLUMNS:
            cols[c].append(np.vstack(df[c].values).astype(np.float32))
    return {c: np.vstack(v) for c, v in cols.items()}


def stats(arr: np.ndarray) -> dict:
    return {
        "mean": arr.mean(axis=0).tolist(),
        "std":  arr.std(axis=0).tolist(),
        "q01":  np.percentile(arr, 1, axis=0).tolist(),
        "q99":  np.percentile(arr, 99, axis=0).tolist(),
    }


def compute(repo_ids: list[str]) -> dict:
    states, actions = [], []
    for repo_id in repo_ids:
        print(f"  Loading {repo_id} …")
        a = load_arrays(repo_id)
        states.append(a["observation.state"])
        actions.append(a["action"])
    s = np.vstack(states)
    act = np.vstack(actions)
    print(f"  frames={len(s)}  state_dim={s.shape[1]}  action_dim={act.shape[1]}")
    return {"norm_stats": {"state": stats(s), "actions": stats(act)}}


def save(norm_stats: dict, config_name: str, repo_id: str) -> Path:
    out_dir = ASSETS_DIR / config_name / repo_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "norm_stats.json"
    out_path.write_text(json.dumps(norm_stats, indent=2))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: compute norm stats")
    parser.add_argument("--config", required=True)
    parser.add_argument("--repo-id", default=None, help="override target repo_id")
    args = parser.parse_args()
    cfg = DatasetConfig.load(args.config)

    if args.repo_id:
        jobs = [(args.repo_id, [args.repo_id])]
    elif cfg.output_mode == "combined":
        jobs = [(cfg.merged_repo_id, [cfg.merged_repo_id])]
    else:
        jobs = [(repo, [repo]) for _, repo in cfg.tasks]   # one per task

    for out_repo, src_repos in jobs:
        print(f"\nNorm stats → {out_repo}")
        ns = compute(src_repos)
        path = save(ns, cfg.norm_stats_config_name, out_repo)
        print(f"  saved → {path}")


if __name__ == "__main__":
    main()
