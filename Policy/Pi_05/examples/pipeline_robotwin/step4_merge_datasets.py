"""Step 4 — Merge Per-Task LeRobot Datasets into One Multi-Task Dataset.

Takes the 10 (or N) individual per-task LeRobot datasets produced by step2 and
combines them into a single dataset with consistent global episode_index, index,
and task_index columns.  No image re-encoding — only parquet files are touched.

Episode split layout (500 total for default 10 tasks × 50 episodes):
  train : episodes 0 .. 449   (first TRAIN_PER_TASK episodes from each task)
  val   : episodes 450 .. 499 (last  VAL_PER_TASK   episodes from each task)

Output:
  ~/.cache/huggingface/lerobot/all_tasks_robotwin/
    data/chunk-000/episode_XXXXXX.parquet
    meta/info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl

Usage:
  python step4_merge_datasets.py
  python step4_merge_datasets.py --output-repo-id my_merged_dataset
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from pipeline_config import (
    EPISODES_PER_TASK,
    LEROBOT_HOME,
    MERGED_REPO_ID,
    TASKS,
    TRAIN_PER_TASK,
    VAL_PER_TASK,
)


def load_meta(repo_id: str) -> dict:
    base = LEROBOT_HOME / repo_id / "meta"
    info     = json.loads((base / "info.json").read_text())
    tasks    = [(json.loads(l)) for l in (base / "tasks.jsonl").read_text().strip().splitlines()]
    episodes = [(json.loads(l)) for l in (base / "episodes.jsonl").read_text().strip().splitlines()]
    ep_stats = [(json.loads(l)) for l in (base / "episodes_stats.jsonl").read_text().strip().splitlines()]
    return {"info": info, "tasks": tasks, "episodes": episodes, "ep_stats": ep_stats}


def merge_datasets(
    task_pairs: list[tuple[str, str]] = TASKS,
    output_repo_id: str = MERGED_REPO_ID,
    episodes_per_task: int = EPISODES_PER_TASK,
    train_per_task: int = TRAIN_PER_TASK,
    val_per_task: int = VAL_PER_TASK,
) -> None:
    out_dir  = LEROBOT_HOME / output_repo_id
    out_data = out_dir / "data" / "chunk-000"
    out_meta = out_dir / "meta"

    if out_dir.exists():
        print(f"Removing existing {output_repo_id} …")
        shutil.rmtree(out_dir)

    out_data.mkdir(parents=True)
    out_meta.mkdir(parents=True)

    merged_tasks: list[dict]   = []
    train_parquets: list[tuple] = []  # (df, task_idx, local_ep, orig_ep_meta, orig_ep_stats)
    val_parquets:   list[tuple] = []
    info_template = None

    for task_idx, (_, repo_id) in enumerate(task_pairs):
        print(f"\n[{task_idx:02d}] {repo_id}")
        meta = load_meta(repo_id)

        assert len(meta["tasks"]) == 1, f"Expected 1 task in {repo_id}, got {len(meta['tasks'])}"
        merged_tasks.append({"task_index": task_idx, "task": meta["tasks"][0]["task"]})

        chunk_dir     = LEROBOT_HOME / repo_id / "data" / "chunk-000"
        parquet_files = sorted(chunk_dir.glob("*.parquet"))
        assert len(parquet_files) == episodes_per_task, (
            f"{repo_id}: expected {episodes_per_task} parquet files, got {len(parquet_files)}"
        )

        ep_map    = {e["episode_index"]: e  for e in meta["episodes"]}
        stats_map = {s["episode_index"]: s  for s in meta["ep_stats"]}

        for local_ep, pf in enumerate(parquet_files):
            df = pd.read_parquet(pf)
            df["task_index"] = task_idx
            row = (df, task_idx, local_ep, ep_map[local_ep], stats_map[local_ep])
            if local_ep < train_per_task:
                train_parquets.append(row)
            else:
                val_parquets.append(row)

        if info_template is None:
            info_template = meta["info"]

        print(f"  train {train_per_task} | val {val_per_task} | "
              f"task: \"{meta['tasks'][0]['task'][:60]}\"")

    # ── Write parquet files: train first, then val ─────────────────────────────
    out_episodes:  list[dict] = []
    out_ep_stats:  list[dict] = []
    global_frame  = 0
    new_ep        = 0

    for _, parquets in [("train", train_parquets), ("val", val_parquets)]:
        for df, task_idx, local_ep, orig_ep, orig_stats in parquets:
            df = df.copy()
            df["episode_index"] = new_ep
            df["index"]         = df["index"] - df["index"].min() + global_frame

            out_file = out_data / f"episode_{new_ep:06d}.parquet"
            df.to_parquet(out_file, index=False)
            global_frame += len(df)

            out_episodes.append({
                "episode_index": new_ep,
                "tasks":  orig_ep["tasks"],
                "length": orig_ep["length"],
            })
            stats_entry = {k: v for k, v in orig_stats.items() if k != "episode_index"}
            stats_entry["episode_index"] = new_ep
            out_ep_stats.append(stats_entry)
            new_ep += 1

    total_episodes = new_ep
    total_train    = len(train_parquets)
    total_val      = len(val_parquets)

    # ── Write meta files ───────────────────────────────────────────────────────
    merged_info = dict(info_template)
    merged_info.update({
        "total_episodes": total_episodes,
        "total_frames":   global_frame,
        "total_tasks":    len(task_pairs),
        "splits": {
            "train": f"0:{total_train}",
            "val":   f"{total_train}:{total_episodes}",
        },
    })

    (out_meta / "info.json").write_text(json.dumps(merged_info, indent=4))
    (out_meta / "tasks.jsonl").write_text(
        "\n".join(json.dumps(t) for t in merged_tasks) + "\n"
    )
    (out_meta / "episodes.jsonl").write_text(
        "\n".join(json.dumps(e) for e in out_episodes) + "\n"
    )
    (out_meta / "episodes_stats.jsonl").write_text(
        "\n".join(json.dumps(s) for s in out_ep_stats) + "\n"
    )

    print(f"\n{'='*55}")
    print(f"Merged dataset : {out_dir}")
    print(f"Total tasks    : {len(task_pairs)}")
    print(f"Total episodes : {total_episodes}  (train={total_train}, val={total_val})")
    print(f"Total frames   : {global_frame}")
    print(f"Splits         : train 0:{total_train}  val {total_train}:{total_episodes}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4: Merge per-task datasets into one")
    parser.add_argument("--output-repo-id", default=MERGED_REPO_ID)
    parser.add_argument("--episodes-per-task", type=int, default=EPISODES_PER_TASK)
    parser.add_argument("--val-per-task", type=int, default=VAL_PER_TASK)
    args = parser.parse_args()

    merge_datasets(
        output_repo_id=args.output_repo_id,
        episodes_per_task=args.episodes_per_task,
        train_per_task=args.episodes_per_task - args.val_per_task,
        val_per_task=args.val_per_task,
    )


if __name__ == "__main__":
    main()
