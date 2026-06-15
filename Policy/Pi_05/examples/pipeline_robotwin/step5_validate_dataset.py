"""Step 5 — Validate a LeRobot Dataset's Images and Schema.

Checks every parquet file in a LeRobot dataset for:
  - Missing camera columns
  - None / empty image bytes
  - JPEG decode failures (corrupt data)
  - All-black frames (likely a bad capture)
  - Shape inconsistencies across episodes

Usage:
  python step5_validate_dataset.py                           # validate merged dataset
  python step5_validate_dataset.py --repo-id handover_block_robotwin
  python step5_validate_dataset.py --repo-id all_tasks_robotwin --fast  # first frame only
"""

import argparse
import sys

import cv2
import numpy as np
import pandas as pd

from pipeline_config import CAMERAS, LEROBOT_HOME, MERGED_REPO_ID

CAMERA_COLS = [f"observation.images.{c}" for c in CAMERAS]


def validate_dataset(repo_id: str, *, fast: bool = False) -> bool:
    dataset_dir = LEROBOT_HOME / repo_id
    chunk_dir   = dataset_dir / "data" / "chunk-000"
    parquet_files = sorted(chunk_dir.glob("*.parquet"))

    if not parquet_files:
        print(f"[ERROR] No parquet files found in {chunk_dir}")
        return False

    print(f"\n{'='*60}")
    print(f"Dataset  : {repo_id}")
    print(f"Episodes : {len(parquet_files)}")
    print(f"{'='*60}")

    total_warnings = 0
    total_errors   = 0
    shape_registry: dict[str, tuple] = {}

    for pf in parquet_files:
        ep_idx  = int(pf.stem.split("_")[1])
        df      = pd.read_parquet(pf)
        n_frames = len(df)
        rows_to_check = [0] if fast else range(n_frames)

        for cam_col in CAMERA_COLS:
            if cam_col not in df.columns:
                print(f"[ERROR] ep{ep_idx:04d} missing column: {cam_col}")
                total_errors += 1
                continue

            for frame_idx in rows_to_check:
                entry = df[cam_col].iloc[frame_idx]

                if entry is None:
                    print(f"[WARN ] ep{ep_idx:04d} frame{frame_idx:04d} {cam_col}: None")
                    total_warnings += 1
                    continue

                raw = entry.get("bytes") if isinstance(entry, dict) else None
                if raw is None or len(raw) == 0:
                    print(f"[WARN ] ep{ep_idx:04d} frame{frame_idx:04d} {cam_col}: empty bytes")
                    total_warnings += 1
                    continue

                arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if arr is None:
                    print(f"[ERROR] ep{ep_idx:04d} frame{frame_idx:04d} {cam_col}: JPEG decode failed")
                    total_errors += 1
                    continue

                if arr.max() == 0:
                    print(f"[WARN ] ep{ep_idx:04d} frame{frame_idx:04d} {cam_col}: all-black frame")
                    total_warnings += 1

                shape = arr.shape  # (H, W, C)
                if cam_col not in shape_registry:
                    shape_registry[cam_col] = shape
                elif shape_registry[cam_col] != shape:
                    print(f"[WARN ] ep{ep_idx:04d} frame{frame_idx:04d} {cam_col}: "
                          f"shape {shape} != expected {shape_registry[cam_col]}")
                    total_warnings += 1

        # Progress line every 50 episodes
        if ep_idx % 50 == 0 or ep_idx == len(parquet_files) - 1:
            shapes_str = {}
            for cam_col in CAMERA_COLS:
                if cam_col in df.columns:
                    raw = df[cam_col].iloc[0].get("bytes")
                    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        shapes_str[cam_col.split(".")[-1]] = f"{img.shape[1]}x{img.shape[0]}"
            print(f"  ep{ep_idx:03d}  frames={n_frames:3d}  {shapes_str}")

    print(f"\nImage shapes : {shape_registry}")
    if total_errors == 0 and total_warnings == 0:
        print("OK  All images passed validation")
    else:
        if total_errors:
            print(f"FAIL  {total_errors} error(s)")
        if total_warnings:
            print(f"WARN  {total_warnings} warning(s)")

    return total_errors == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5: Validate LeRobot dataset images")
    parser.add_argument("--repo-id", default=MERGED_REPO_ID)
    parser.add_argument("--fast", action="store_true",
                        help="Check only the first frame per episode (quick sanity check)")
    args = parser.parse_args()

    ok = validate_dataset(args.repo_id, fast=args.fast)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
