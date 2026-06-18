"""Step 3 — Merge per-task LeRobot datasets into one multi-task dataset.

Combines the per-task datasets produced by step1 into a single dataset with
consistent global episode_index / index / task_index.  Only parquet files are
touched (no image re-encoding) — this is why step1 must use image mode, not
video mode (there are no mp4 files to copy).  The per-timestep
``subtask_annotation`` column added by step1 is carried through unchanged.

Unlike the Pi_05 version, this does NOT assume one instruction per task: a raw
task whose episodes carry different language instructions produces several tasks
in its tasks.jsonl.  All instructions are de-duplicated into a single global task
registry and each episode's task_index is remapped accordingly.

Robust to a different episode count per task: for each task the LAST VAL_PER_TASK
episodes go to val, the rest to train.  Train episodes are written first (global
indices 0..n_train-1), then val episodes, and info.json["splits"] is set to match.

Output:
  <TRAINING_DATA_ROOT>/<MERGED_REPO_ID>/
    data/chunk-000/episode_XXXXXX.parquet   (+ subtask_annotation column)
    meta/info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl

Usage:
  python step3_merge_datasets.py
  python step3_merge_datasets.py --output-repo-id my_merged --val-per-task 5
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import pandas as pd

from config import (
    CAMERAS,
    MERGED_REPO_ID,
    TASKS,
    TRAINING_DATA_ROOT,
    USE_VIDEOS,
    VAL_PER_TASK,
)

DEFAULT_VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def video_keys_from_info(info: dict) -> list[str]:
    """LeRobot video feature keys (observation.images.*), from info.json or config."""
    feats = info.get("features", {})
    keys = [k for k, v in feats.items() if isinstance(v, dict) and v.get("dtype") == "video"]
    return keys or [f"observation.images.{c}" for c in CAMERAS]


def copy_episode_videos(
    src_repo: str, src_ep: int, dst_dir: Path, dst_ep: int,
    video_keys: list[str], template: str,
) -> None:
    """Copy (hardlink when possible) one episode's mp4s, renumbered to dst_ep."""
    for vk in video_keys:
        src = TRAINING_DATA_ROOT / src_repo / template.format(
            episode_chunk=0, video_key=vk, episode_index=src_ep)
        dst = dst_dir / template.format(episode_chunk=0, video_key=vk, episode_index=dst_ep)
        if not src.exists():
            raise FileNotFoundError(f"Expected video not found: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)            # hardlink: no extra disk, same filesystem
        except OSError:
            shutil.copy2(src, dst)       # fallback: cross-filesystem copy


def load_meta(repo_id: str) -> dict:
    base = TRAINING_DATA_ROOT / repo_id / "meta"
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
    out_dir = TRAINING_DATA_ROOT / output_repo_id
    out_data = out_dir / "data" / "chunk-000"
    out_meta = out_dir / "meta"

    if out_dir.exists():
        print(f"Removing existing {output_repo_id} …")
        shutil.rmtree(out_dir)
    out_data.mkdir(parents=True)
    out_meta.mkdir(parents=True)

    # Global registry of unique instruction strings → global task_index.
    global_task_to_index: dict[str, int] = {}

    def task_index_for(instruction: str) -> int:
        if instruction not in global_task_to_index:
            global_task_to_index[instruction] = len(global_task_to_index)
        return global_task_to_index[instruction]

    train_rows: list[tuple] = []   # (df, orig_ep_meta, orig_ep_stats, repo_id, local_ep)
    val_rows: list[tuple] = []
    info_template = None

    for repo_idx, (_, repo_id) in enumerate(task_pairs):
        meta = load_meta(repo_id)
        # local task_index (within this repo) → instruction string
        local_task_str = {t["task_index"]: t["task"] for t in meta["tasks"]}
        # ensure every instruction is registered globally
        for instr in local_task_str.values():
            task_index_for(instr)

        parquet_files = sorted((TRAINING_DATA_ROOT / repo_id / "data" / "chunk-000").glob("*.parquet"))
        n_eps = len(parquet_files)
        n_train = max(0, n_eps - val_per_task)

        ep_map = {e["episode_index"]: e for e in meta["episodes"]}
        stats_map = {s["episode_index"]: s for s in meta["ep_stats"]}

        for local_ep, pf in enumerate(parquet_files):
            df = pd.read_parquet(pf)
            # Remap local task_index → global task_index via the instruction string.
            df["task_index"] = df["task_index"].map(
                lambda li: task_index_for(local_task_str[int(li)])
            )
            row = (df, ep_map[local_ep], stats_map[local_ep], repo_id, local_ep)
            (train_rows if local_ep < n_train else val_rows).append(row)

        if info_template is None:
            info_template = meta["info"]
        print(f"[{repo_idx:02d}] {repo_id:35s} eps={n_eps:4d} "
              f"(train={n_train}, val={n_eps-n_train}) tasks={len(local_task_str)}")

    # Video layout (from the first dataset's info.json, falling back to the default).
    video_template = info_template.get("video_path", DEFAULT_VIDEO_PATH)
    video_keys = video_keys_from_info(info_template)
    if USE_VIDEOS:
        print(f"Videos: {len(video_keys)} cam(s) — hardlinking/copying mp4s into merged dataset.")

    # ── Write parquet (+ videos): all train first, then all val ───────────────
    out_episodes: list[dict] = []
    out_ep_stats: list[dict] = []
    global_frame = 0
    new_ep = 0

    for rows in (train_rows, val_rows):
        for df, orig_ep, orig_stats, src_repo, src_ep in rows:
            df = df.copy()
            df["episode_index"] = new_ep
            df["index"] = df["index"] - df["index"].min() + global_frame

            df.to_parquet(out_data / f"episode_{new_ep:06d}.parquet", index=False)
            if USE_VIDEOS:
                copy_episode_videos(src_repo, src_ep, out_dir, new_ep, video_keys, video_template)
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

    merged_tasks = [
        {"task_index": idx, "task": instr}
        for instr, idx in sorted(global_task_to_index.items(), key=lambda kv: kv[1])
    ]

    merged_info = dict(info_template)
    merged_info.update({
        "total_episodes": total_episodes,
        "total_frames": global_frame,
        "total_tasks": len(merged_tasks),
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
    print(f"Total tasks    : {len(merged_tasks)}  (unique instructions)")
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
