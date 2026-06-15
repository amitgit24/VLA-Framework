"""
Merge all 10 RoboTwin LeRobot datasets into a single 'all_tasks_robotwin' dataset.

Episode layout (500 total):
  - 0   ..  449  training  (first 45 episodes from each of the 10 tasks)
  - 450 ..  499  validation (last  5 episodes from each of the 10 tasks)

Updates episode_index, index, and task_index columns, combines meta files,
and copies parquet files to the merged directory. No image re-encoding.
"""

import json
import shutil
import pandas as pd
from pathlib import Path

LEROBOT_HOME = Path.home() / ".cache/huggingface/lerobot"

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

OUTPUT_NAME = "all_tasks_robotwin"
OUTPUT_DIR = LEROBOT_HOME / OUTPUT_NAME

EPISODES_PER_TASK = 50
VAL_PER_TASK = 5                         # last 5 episodes per task → val
TRAIN_PER_TASK = EPISODES_PER_TASK - VAL_PER_TASK  # 45


def load_meta(dataset_name: str) -> dict:
    base = LEROBOT_HOME / dataset_name / "meta"
    info = json.loads((base / "info.json").read_text())
    tasks = [json.loads(l) for l in (base / "tasks.jsonl").read_text().strip().splitlines()]
    episodes = [json.loads(l) for l in (base / "episodes.jsonl").read_text().strip().splitlines()]
    ep_stats = [json.loads(l) for l in (base / "episodes_stats.jsonl").read_text().strip().splitlines()]
    return {"info": info, "tasks": tasks, "episodes": episodes, "ep_stats": ep_stats}


def main():
    if OUTPUT_DIR.exists():
        print(f"Removing existing {OUTPUT_NAME}...")
        shutil.rmtree(OUTPUT_DIR)

    out_data = OUTPUT_DIR / "data" / "chunk-000"
    out_meta = OUTPUT_DIR / "meta"
    out_data.mkdir(parents=True)
    out_meta.mkdir(parents=True)

    merged_tasks = []
    merged_episodes = []
    merged_ep_stats = []
    merged_info_template = None

    # Collect all per-task parquet files split into train/val
    train_parquets = []   # list of (df, task_idx, local_ep_in_split)
    val_parquets = []

    for task_idx, ds_name in enumerate(DATASETS):
        print(f"\nProcessing: {ds_name}  (task_index={task_idx})")
        meta = load_meta(ds_name)

        assert len(meta["tasks"]) == 1, f"Expected 1 task in {ds_name}"
        merged_tasks.append({"task_index": task_idx, "task": meta["tasks"][0]["task"]})

        chunk_dir = LEROBOT_HOME / ds_name / "data" / "chunk-000"
        parquet_files = sorted(chunk_dir.glob("*.parquet"))
        assert len(parquet_files) == EPISODES_PER_TASK, (
            f"{ds_name}: expected {EPISODES_PER_TASK} episodes, got {len(parquet_files)}"
        )

        for local_ep, pf in enumerate(parquet_files):
            df = pd.read_parquet(pf)
            df["task_index"] = task_idx
            if local_ep < TRAIN_PER_TASK:
                train_parquets.append((df, task_idx, local_ep))
            else:
                val_parquets.append((df, task_idx, local_ep))

        for ep in meta["episodes"]:
            merged_episodes.append({
                "source_ds": ds_name,
                "task_idx": task_idx,
                "local_ep": ep["episode_index"],
                "tasks": ep["tasks"],
                "length": ep["length"],
            })
        for stats in meta["ep_stats"]:
            merged_ep_stats.append({
                "source_ds": ds_name,
                "task_idx": task_idx,
                "local_ep": stats["episode_index"],
                **{k: v for k, v in stats.items() if k != "episode_index"},
            })

        if merged_info_template is None:
            merged_info_template = meta["info"]

        print(f"  train: {TRAIN_PER_TASK} eps  |  val: {VAL_PER_TASK} eps  |  "
              f"task: \"{meta['tasks'][0]['task'][:50]}...\"")

    # ── Write parquet files: train first (0-449), val after (450-499) ────────
    global_frame_idx = 0
    out_episodes = []
    out_ep_stats = []

    all_splits = [("train", train_parquets), ("val", val_parquets)]
    new_ep = 0

    for split_name, parquets in all_splits:
        for df, task_idx, local_ep in parquets:
            df = df.copy()
            df["episode_index"] = new_ep
            df["index"] = df["index"] - df["index"].min() + global_frame_idx

            out_file = out_data / f"episode_{new_ep:06d}.parquet"
            df.to_parquet(out_file, index=False)
            global_frame_idx += len(df)

            # Find original episode/stats entry
            orig_ep = next(
                e for e in merged_episodes
                if e["task_idx"] == task_idx and e["local_ep"] == local_ep
            )
            orig_stats = next(
                s for s in merged_ep_stats
                if s["task_idx"] == task_idx and s["local_ep"] == local_ep
            )
            out_episodes.append({
                "episode_index": new_ep,
                "tasks": orig_ep["tasks"],
                "length": orig_ep["length"],
            })
            stats_entry = {k: v for k, v in orig_stats.items()
                           if k not in ("source_ds", "task_idx", "local_ep")}
            stats_entry["episode_index"] = new_ep
            out_ep_stats.append(stats_entry)

            new_ep += 1

    total_episodes = new_ep  # 500
    total_train = len(train_parquets)   # 450
    total_val = len(val_parquets)       # 50

    # ── Write meta files ──────────────────────────────────────────────────────
    merged_info = dict(merged_info_template)
    merged_info["total_episodes"] = total_episodes
    merged_info["total_frames"] = global_frame_idx
    merged_info["total_tasks"] = len(DATASETS)
    merged_info["splits"] = {
        "train": f"0:{total_train}",
        "val": f"{total_train}:{total_episodes}",
    }

    (out_meta / "info.json").write_text(json.dumps(merged_info, indent=4))
    (out_meta / "tasks.jsonl").write_text("\n".join(json.dumps(t) for t in merged_tasks) + "\n")
    (out_meta / "episodes.jsonl").write_text("\n".join(json.dumps(e) for e in out_episodes) + "\n")
    (out_meta / "episodes_stats.jsonl").write_text("\n".join(json.dumps(s) for s in out_ep_stats) + "\n")

    print(f"\n{'='*50}")
    print(f"Merged dataset : {OUTPUT_DIR}")
    print(f"Total episodes : {total_episodes}  (train={total_train}, val={total_val})")
    print(f"Total frames   : {global_frame_idx}")
    print(f"Total tasks    : {len(DATASETS)}")
    print(f"Splits         : train=0:{total_train}  val={total_train}:{total_episodes}")


if __name__ == "__main__":
    main()
