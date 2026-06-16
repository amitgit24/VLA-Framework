"""Step 3 — Merge per-task LeRobot datasets into one multi-task dataset.

Only runs when output_mode == "combined".  Combines the per-task datasets from
step1 into a single dataset with consistent global episode_index / index /
task_index, splitting the last val_per_task episodes of each task into val.
Parquet-only (no image re-encoding) — works because step1 uses image mode.

Usage:
  python step3_merge_datasets.py --config my_dataset_config.json
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from config_schema import DatasetConfig

LEROBOT_HOME = Path.home() / ".cache/huggingface/lerobot"


def load_meta(repo_id: str) -> dict:
    base = LEROBOT_HOME / repo_id / "meta"
    return {
        "info":     json.loads((base / "info.json").read_text()),
        "tasks":    [json.loads(l) for l in (base / "tasks.jsonl").read_text().strip().splitlines()],
        "episodes": [json.loads(l) for l in (base / "episodes.jsonl").read_text().strip().splitlines()],
        "ep_stats": [json.loads(l) for l in (base / "episodes_stats.jsonl").read_text().strip().splitlines()],
    }


def merge(cfg: DatasetConfig) -> None:
    out_dir = LEROBOT_HOME / cfg.merged_repo_id
    out_data = out_dir / "data" / "chunk-000"
    out_meta = out_dir / "meta"
    if out_dir.exists():
        print(f"Removing existing {cfg.merged_repo_id} …")
        shutil.rmtree(out_dir)
    out_data.mkdir(parents=True)
    out_meta.mkdir(parents=True)

    merged_tasks: list[dict] = []
    train_rows: list[tuple] = []
    val_rows: list[tuple] = []
    info_template = None

    for task_idx, (_, repo_id) in enumerate(cfg.tasks):
        meta = load_meta(repo_id)
        assert len(meta["tasks"]) == 1, f"{repo_id}: expected 1 task, got {len(meta['tasks'])}"
        merged_tasks.append({"task_index": task_idx, "task": meta["tasks"][0]["task"]})

        parquets = sorted((LEROBOT_HOME / repo_id / "data" / "chunk-000").glob("*.parquet"))
        n_eps = len(parquets)
        n_train = max(0, n_eps - cfg.val_per_task)
        ep_map = {e["episode_index"]: e for e in meta["episodes"]}
        stats_map = {s["episode_index"]: s for s in meta["ep_stats"]}

        for local_ep, pf in enumerate(parquets):
            df = pd.read_parquet(pf)
            df["task_index"] = task_idx
            row = (df, ep_map[local_ep], stats_map[local_ep])
            (train_rows if local_ep < n_train else val_rows).append(row)

        if info_template is None:
            info_template = meta["info"]
        print(f"[{task_idx:02d}] {repo_id:35s} eps={n_eps:4d} (train={n_train}, val={n_eps - n_train})")

    out_episodes: list[dict] = []
    out_ep_stats: list[dict] = []
    global_frame = new_ep = 0
    for rows in (train_rows, val_rows):
        for df, orig_ep, orig_stats in rows:
            df = df.copy()
            df["episode_index"] = new_ep
            df["index"] = df["index"] - df["index"].min() + global_frame
            df.to_parquet(out_data / f"episode_{new_ep:06d}.parquet", index=False)
            global_frame += len(df)
            out_episodes.append({"episode_index": new_ep, "tasks": orig_ep["tasks"], "length": orig_ep["length"]})
            entry = {k: v for k, v in orig_stats.items() if k != "episode_index"}
            entry["episode_index"] = new_ep
            out_ep_stats.append(entry)
            new_ep += 1

    total, n_train_all, n_val_all = new_ep, len(train_rows), len(val_rows)
    merged_info = dict(info_template)
    merged_info.update({
        "total_episodes": total,
        "total_frames": global_frame,
        "total_tasks": len(cfg.tasks),
        "total_chunks": 1,
        "splits": {"train": f"0:{n_train_all}", "val": f"{n_train_all}:{total}"},
    })
    (out_meta / "info.json").write_text(json.dumps(merged_info, indent=4))
    (out_meta / "tasks.jsonl").write_text("\n".join(json.dumps(t) for t in merged_tasks) + "\n")
    (out_meta / "episodes.jsonl").write_text("\n".join(json.dumps(e) for e in out_episodes) + "\n")
    (out_meta / "episodes_stats.jsonl").write_text("\n".join(json.dumps(s) for s in out_ep_stats) + "\n")

    print(f"\n{'='*55}\nMerged → {out_dir}")
    print(f"tasks={len(cfg.tasks)} episodes={total} (train={n_train_all}, val={n_val_all}) frames={global_frame}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: merge per-task datasets")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = DatasetConfig.load(args.config)
    if cfg.output_mode != "combined":
        raise SystemExit("output_mode is 'individual' — nothing to merge. Skip step3.")
    merge(cfg)


if __name__ == "__main__":
    main()
