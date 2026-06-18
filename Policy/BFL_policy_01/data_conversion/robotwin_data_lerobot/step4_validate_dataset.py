"""Step 4 — Validate a LeRobot (video) dataset's videos, schema and subtask column.

For each episode parquet checks:
  - subtask_annotation column present and non-empty
  - one mp4 per camera exists (lerobot video layout)
  - the mp4 opens and its first frame decodes (not corrupt / not all-black)
  - frame count roughly matches the parquet length

Usage:
  python step4_validate_dataset.py                              # validate merged dataset
  python step4_validate_dataset.py --repo-id adjust_bottle_robotwin
  python step4_validate_dataset.py --repo-id Dataset_Robotwin_Subtask --fast
"""

import argparse
import json
import sys

import cv2
import pandas as pd

from config import CAMERAS, MERGED_REPO_ID, SUBTASK_COLUMN, TRAINING_DATA_ROOT

DEFAULT_VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def _video_layout(repo_dir):
    info_path = repo_dir / "meta" / "info.json"
    template, keys = DEFAULT_VIDEO_PATH, [f"observation.images.{c}" for c in CAMERAS]
    if info_path.exists():
        info = json.loads(info_path.read_text())
        template = info.get("video_path", template)
        feats = info.get("features", {})
        vk = [k for k, v in feats.items() if isinstance(v, dict) and v.get("dtype") == "video"]
        if vk:
            keys = vk
    return template, keys


def validate_dataset(repo_id: str, *, fast: bool = False) -> bool:
    repo_dir = TRAINING_DATA_ROOT / repo_id
    chunk_dir = repo_dir / "data" / "chunk-000"
    parquet_files = sorted(chunk_dir.glob("*.parquet"))
    if not parquet_files:
        print(f"[ERROR] No parquet files found in {chunk_dir}")
        return False

    template, video_keys = _video_layout(repo_dir)
    print(f"\n{'='*60}\nDataset  : {repo_id}\nEpisodes : {len(parquet_files)}\n"
          f"Cameras  : {video_keys}\n{'='*60}")

    total_warnings = total_errors = 0
    subtask_seen: set[str] = set()

    for pf in parquet_files:
        ep_idx = int(pf.stem.split("_")[1])
        df = pd.read_parquet(pf, columns=None)
        n_frames = len(df)

        # ── subtask column ────────────────────────────────────────────────────
        if SUBTASK_COLUMN not in df.columns:
            print(f"[ERROR] ep{ep_idx:04d} missing column: {SUBTASK_COLUMN}")
            total_errors += 1
        else:
            vals = df[SUBTASK_COLUMN].tolist()
            n_empty = sum(1 for v in vals if v is None or str(v) == "")
            if n_empty:
                print(f"[WARN ] ep{ep_idx:04d} {SUBTASK_COLUMN}: {n_empty}/{n_frames} empty")
                total_warnings += 1
            subtask_seen.update(str(v) for v in vals if v)

        # ── videos ────────────────────────────────────────────────────────────
        for vk in video_keys:
            vp = repo_dir / template.format(episode_chunk=0, video_key=vk, episode_index=ep_idx)
            if not vp.exists():
                print(f"[ERROR] ep{ep_idx:04d} missing video: {vk}")
                total_errors += 1
                continue
            cap = cv2.VideoCapture(str(vp))
            if not cap.isOpened():
                print(f"[ERROR] ep{ep_idx:04d} {vk}: cannot open video")
                total_errors += 1
                cap.release()
                continue
            vlen = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ok, frame = cap.read()
            if not ok or frame is None:
                print(f"[ERROR] ep{ep_idx:04d} {vk}: first frame decode failed")
                total_errors += 1
            elif frame.max() == 0:
                print(f"[WARN ] ep{ep_idx:04d} {vk}: first frame all-black")
                total_warnings += 1
            if vlen and abs(vlen - n_frames) > 1:
                print(f"[WARN ] ep{ep_idx:04d} {vk}: {vlen} video frames vs {n_frames} parquet rows")
                total_warnings += 1
            cap.release()

        if ep_idx % 50 == 0 or pf == parquet_files[-1]:
            print(f"  ep{ep_idx:04d}  frames={n_frames}")
        if fast and ep_idx >= 2:
            break

    print(f"\nUnique subtasks : {len(subtask_seen)}")
    if total_errors == 0 and total_warnings == 0:
        print("OK  All videos & subtask annotations passed validation")
    else:
        if total_errors:
            print(f"FAIL  {total_errors} error(s)")
        if total_warnings:
            print(f"WARN  {total_warnings} warning(s)")
    return total_errors == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4: Validate LeRobot video dataset & subtask")
    parser.add_argument("--repo-id", default=MERGED_REPO_ID)
    parser.add_argument("--fast", action="store_true", help="Check only the first few episodes")
    args = parser.parse_args()
    sys.exit(0 if validate_dataset(args.repo_id, fast=args.fast) else 1)


if __name__ == "__main__":
    main()
