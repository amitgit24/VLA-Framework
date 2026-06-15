"""Step 1 — Raw LIBERO RLDS → LeRobot v2.0 Dataset.

LIBERO stores data in RLDS (tensorflow_datasets) format.  This script loads
each sub-dataset, iterates episodes, and writes them to a single LeRobot
dataset.  Multiple LIBERO suites are merged into one training dataset by
default (configurable via --datasets or pipeline_config.py).

Raw RLDS episode layout (per step):
  observation/
    image        (256, 256, 3)  uint8   scene camera
    wrist_image  (256, 256, 3)  uint8   wrist camera
    state        (8,)           float32 [7 joint angles + gripper]
  action         (7,)           float32 delta joint commands
  language_instruction  bytes   UTF-8 task description

Output:
  ~/.cache/huggingface/lerobot/<repo_id>/
    data/chunk-000/episode_XXXXXX.parquet
    meta/info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl

Dependencies:
  pip install tensorflow tensorflow_datasets

Download LIBERO data (example):
  git clone https://huggingface.co/datasets/openvla/modified_libero_rlds
  # point --data-dir at the cloned folder

Usage:
  python step1_convert_to_lerobot.py --data-dir /data/libero
  python step1_convert_to_lerobot.py --data-dir /data/libero --repo-id org/libero --push-to-hub
  python step1_convert_to_lerobot.py --data-dir /data/libero \
      --datasets libero_10_no_noops libero_goal_no_noops
"""

import argparse
import shutil
from pathlib import Path

import tensorflow_datasets as tfds

from pipeline_config import (
    ACTION_DIM,
    ACTION_KEY,
    ASSETS_DIR,
    FPS,
    IMAGE_H,
    IMAGE_KEY,
    IMAGE_W,
    IMAGE_WRITER_PROCESSES,
    IMAGE_WRITER_THREADS,
    LEROBOT_HOME,
    RAW_DATASET_NAMES,
    REPO_ID,
    ROBOT_TYPE,
    STATE_DIM,
    STATE_KEY,
    WRIST_IMAGE_KEY,
)

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


def create_empty_dataset(repo_id: str) -> LeRobotDataset:
    out_path = LEROBOT_HOME / repo_id
    if out_path.exists():
        shutil.rmtree(out_path)

    return LeRobotDataset.create(
        repo_id=repo_id,
        robot_type=ROBOT_TYPE,
        fps=FPS,
        features={
            IMAGE_KEY: {
                "dtype": "image",
                "shape": (IMAGE_H, IMAGE_W, 3),
                "names": ["height", "width", "channel"],
            },
            WRIST_IMAGE_KEY: {
                "dtype": "image",
                "shape": (IMAGE_H, IMAGE_W, 3),
                "names": ["height", "width", "channel"],
            },
            STATE_KEY: {
                "dtype": "float32",
                "shape": (STATE_DIM,),
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (ACTION_DIM,),
                "names": ["actions"],
            },
        },
        image_writer_threads=IMAGE_WRITER_THREADS,
        image_writer_processes=IMAGE_WRITER_PROCESSES,
    )


def convert_libero(
    data_dir:         Path,
    repo_id:          str        = REPO_ID,
    dataset_names:    list[str]  = RAW_DATASET_NAMES,
    push_to_hub:      bool       = False,
) -> None:
    print(f"Output dataset : {repo_id}")
    print(f"Sub-datasets   : {dataset_names}")
    print(f"Data directory : {data_dir}")

    dataset = create_empty_dataset(repo_id)
    total_episodes = 0

    for raw_name in dataset_names:
        print(f"\nLoading {raw_name} …")
        try:
            raw_ds = tfds.load(raw_name, data_dir=str(data_dir), split="train")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load '{raw_name}' from {data_dir}.\n"
                "Make sure tensorflow_datasets is installed and the LIBERO data is downloaded.\n"
                f"Original error: {exc}"
            ) from exc

        ep_count = 0
        for episode in raw_ds:
            last_step = None
            for step in episode["steps"].as_numpy_iterator():
                dataset.add_frame({
                    IMAGE_KEY:       step["observation"]["image"],
                    WRIST_IMAGE_KEY: step["observation"]["wrist_image"],
                    STATE_KEY:       step["observation"]["state"],
                    "actions":       step[ACTION_KEY],
                })
                last_step = step

            if last_step is not None:
                task_str = last_step["language_instruction"].decode("utf-8")
                dataset.save_episode(task=task_str)
                ep_count += 1

        total_episodes += ep_count
        print(f"  Wrote {ep_count} episodes from {raw_name}")

    print(f"\nTotal episodes written : {total_episodes}")

    # Consolidate (writes meta files, skips heavy stats — run step2 for norm stats)
    dataset.consolidate(run_compute_stats=False)

    if push_to_hub:
        dataset.push_to_hub(
            tags=["libero", "panda", "rlds"],
            private=False,
            push_videos=True,
            license="apache-2.0",
        )

    print(f"Saved → {LEROBOT_HOME / repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: LIBERO RLDS → LeRobot dataset")
    parser.add_argument("--data-dir",   type=Path, default=None,
                        help="Path to downloaded LIBERO RLDS data (default: pipeline_config.LIBERO_DATA_DIR)")
    parser.add_argument("--repo-id",    default=REPO_ID)
    parser.add_argument("--datasets",   nargs="+", default=RAW_DATASET_NAMES,
                        metavar="DS_NAME",
                        help="One or more RLDS dataset names to merge")
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args()

    from pipeline_config import LIBERO_DATA_DIR
    data_dir = args.data_dir or LIBERO_DATA_DIR

    convert_libero(
        data_dir=data_dir,
        repo_id=args.repo_id,
        dataset_names=args.datasets,
        push_to_hub=args.push_to_hub,
    )


if __name__ == "__main__":
    main()
