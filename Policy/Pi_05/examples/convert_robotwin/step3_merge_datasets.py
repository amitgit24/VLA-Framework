"""Step 3 — Merge per-task LeRobot datasets into one multi-task dataset.

Combines the per-task datasets produced by step1 into a single dataset with
consistent global episode_index / index / task_index.  Only parquet files are
touched (no image re-encoding) — this is why step1 must use image mode, not
video mode (there are no mp4 files to copy).

Robust to a different episode count per task: for each task the LAST VAL_PER_TASK
episodes go to val, the rest to train.  Train episodes are written first (global
indices 0..n_train-1), then val episodes, and info.json["splits"] is set to match.

Output:
  ~/.cache/huggingface/lerobot/<MERGED_REPO_ID>/
    data/chunk-000/episode_XXXXXX.parquet
    meta/info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl

Usage:
  python step3_merge_datasets.py
  python step3_merge_datasets.py --output-repo-id my_merged --val-per-task 5
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from config import (
    LEROBOT_HOME,
    MERGED_REPO_ID,
    TASKS,
    VAL_PER_TASK,
)


def load_meta(repo_id: str) -> dict:
    base = LEROBOT_HOME / repo_id / "meta"
    return {
        "info":     json.loads((base / "info.json").read_text()),
        "tasks":    [json.loads(l) for l in (base / "tasks.jsonl").read_text().strip().splitlines()],
        "episodes": [json.loads(l) for l in (base / "episodes.jsonl").read_text().strip().splitlines()],
        "ep_stats": [json.loads(l) for l in (base / "episodes_stats.jsonl").read_text().strip().splitlines()],
    }


def merge_datasets(
    task_pairs: list[tuple[str, str]] = TASKS,
    output_repo_id: str = MERGED_REPO_ID,
    val_per_task: int = VAL_PER_TASK,
) -> None:
    out_dir = LEROBOT_HOME / output_repo_id
    out_data = out_dir / "data" / "chunk-000"
    out_meta = out_dir / "meta"

    if out_dir.exists():
        print(f"Removing existing {output_repo_id} …")
        shutil.rmtree(out_dir)
    out_data.mkdir(parents=True)
    out_meta.mkdir(parents=True)

    merged_tasks: list[dict] = []
    train_rows: list[tuple] = []   # (df, orig_ep_meta, orig_ep_stats)
    val_rows: list[tuple] = []
    info_template = None

    for task_idx, (_, repo_id) in enumerate(task_pairs):
        meta = load_meta(repo_id)
        assert len(meta["tasks"]) == 1, f"Expected 1 task in {repo_id}, got {len(meta['tasks'])}"
        merged_tasks.append({"task_index": task_idx, "task": meta["tasks"][0]["task"]})

        parquet_files = sorted((LEROBOT_HOME / repo_id / "data" / "chunk-000").glob("*.parquet"))
        n_eps = len(parquet_files)
        n_train = max(0, n_eps - val_per_task)

        ep_map = {e["episode_index"]: e for e in meta["episodes"]}
        stats_map = {s["episode_index"]: s for s in meta["ep_stats"]}

        for local_ep, pf in enumerate(parquet_files):
            df = pd.read_parquet(pf)
            df["task_index"] = task_idx
            row = (df, ep_map[local_ep], stats_map[local_ep])
            (train_rows if local_ep < n_train else val_rows).append(row)

        if info_template is None:
            info_template = meta["info"]
        print(f"[{task_idx:02d}] {repo_id:35s} eps={n_eps:4d} (train={n_train}, val={n_eps-n_train})")

    # ── Write parquet: all train first, then all val ──────────────────────────
    out_episodes: list[dict] = []
    out_ep_stats: list[dict] = []
    global_frame = 0
    new_ep = 0

    for rows in (train_rows, val_rows):
        for df, orig_ep, orig_stats in rows:
            df = df.copy()
            df["episode_index"] = new_ep
            df["index"] = df["index"] - df["index"].min() + global_frame

            df.to_parquet(out_data / f"episode_{new_ep:06d}.parquet", index=False)
            global_frame += len(df)

            out_episodes.append({
                "episode_index": new_ep,
                "tasks": orig_ep["tasks"],
                "length": orig_ep["length"],
            })
            stats_entry = {k: v for k, v in orig_stats.items() if k != "episode_index"}
            stats_entry["episode_index"] = new_ep
            out_ep_stats.append(stats_entry)
            new_ep += 1

    total_episodes = new_ep
    total_train = len(train_rows)
    total_val = len(val_rows)

    merged_info = dict(info_template)
    merged_info.update({
        "total_episodes": total_episodes,
        "total_frames": global_frame,
        "total_tasks": len(task_pairs),
        "total_chunks": 1,
        "splits": {
            "train": f"0:{total_train}",
            "val":   f"{total_train}:{total_episodes}",
        },
    })

    (out_meta / "info.json").write_text(json.dumps(merged_info, indent=4))
    (out_meta / "tasks.jsonl").write_text("\n".join(json.dumps(t) for t in merged_tasks) + "\n")
    (out_meta / "episodes.jsonl").write_text("\n".join(json.dumps(e) for e in out_episodes) + "\n")
    (out_meta / "episodes_stats.jsonl").write_text("\n".join(json.dumps(s) for s in out_ep_stats) + "\n")

    print(f"\n{'='*55}")
    print(f"Merged dataset : {out_dir}")
    print(f"Total tasks    : {len(task_pairs)}")
    print(f"Total episodes : {total_episodes}  (train={total_train}, val={total_val})")
    print(f"Total frames   : {global_frame}")
    print(f"Splits         : train 0:{total_train}  val {total_train}:{total_episodes}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: Merge per-task datasets into one")
    parser.add_argument("--output-repo-id", default=MERGED_REPO_ID)
    parser.add_argument("--val-per-task", type=int, default=VAL_PER_TASK)
    args = parser.parse_args()
    merge_datasets(output_repo_id=args.output_repo_id, val_per_task=args.val_per_task)


if __name__ == "__main__":
    main()
