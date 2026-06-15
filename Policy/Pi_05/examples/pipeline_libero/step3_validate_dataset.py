"""Step 3 — Validate a LIBERO LeRobot Dataset.

Checks every parquet file for:
  - Missing state / action / image columns
  - None / empty image bytes
  - JPEG decode failures
  - All-black frames
  - Shape inconsistencies across episodes
  - State and action dimension consistency

Usage:
  python step3_validate_dataset.py
  python step3_validate_dataset.py --repo-id your_hf_username/libero
  python step3_validate_dataset.py --repo-id org/libero --fast
"""

import argparse
import sys

import cv2
import numpy as np
import pandas as pd

from pipeline_config import (
    ACTION_DIM,
    ACTION_KEY,
    IMAGE_KEY,
    LEROBOT_HOME,
    REPO_ID,
    STATE_DIM,
    STATE_KEY,
    WRIST_IMAGE_KEY,
)

IMAGE_COLS = [IMAGE_KEY, WRIST_IMAGE_KEY]


def validate(repo_id: str, *, fast: bool = False) -> bool:
    dataset_dir   = LEROBOT_HOME / repo_id
    chunk_dir     = dataset_dir / "data" / "chunk-000"
    parquet_files = sorted(chunk_dir.glob("*.parquet"))

    if not parquet_files:
        print(f"[ERROR] No parquet files found in {chunk_dir}")
        return False

    print(f"\n{'='*60}")
    print(f"Dataset  : {repo_id}")
    print(f"Episodes : {len(parquet_files)}")
    print(f"{'='*60}")

    warnings = errors = 0
    shape_registry: dict[str, tuple] = {}

    for pf in parquet_files:
        ep_idx   = int(pf.stem.split("_")[1])
        df       = pd.read_parquet(pf)
        n_frames = len(df)
        frame_range = [0] if fast else range(n_frames)

        # ── State / action dimension checks ───────────────────────────────────
        for col, expected_dim in [(STATE_KEY, STATE_DIM), ("actions", ACTION_DIM)]:
            if col not in df.columns:
                print(f"[ERROR] ep{ep_idx:04d} missing column: {col}")
                errors += 1
                continue
            dim = len(df[col].iloc[0])
            if dim != expected_dim:
                print(f"[ERROR] ep{ep_idx:04d} {col}: dim={dim}, expected {expected_dim}")
                errors += 1

        # ── Image checks ───────────────────────────────────────────────────────
        for img_col in IMAGE_COLS:
            if img_col not in df.columns:
                print(f"[ERROR] ep{ep_idx:04d} missing column: {img_col}")
                errors += 1
                continue

            for fi in frame_range:
                entry = df[img_col].iloc[fi]

                if entry is None:
                    print(f"[WARN ] ep{ep_idx:04d} frame{fi:04d} {img_col}: None entry")
                    warnings += 1
                    continue

                # LeRobot stores images as {"bytes": ..., "path": ...} dicts
                if isinstance(entry, dict):
                    raw = entry.get("bytes")
                elif isinstance(entry, (bytes, bytearray)):
                    raw = entry
                else:
                    raw = None

                if raw is None or len(raw) == 0:
                    print(f"[WARN ] ep{ep_idx:04d} frame{fi:04d} {img_col}: empty bytes")
                    warnings += 1
                    continue

                arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if arr is None:
                    print(f"[ERROR] ep{ep_idx:04d} frame{fi:04d} {img_col}: JPEG decode failed")
                    errors += 1
                    continue

                if arr.max() == 0:
                    print(f"[WARN ] ep{ep_idx:04d} frame{fi:04d} {img_col}: all-black frame")
                    warnings += 1

                shape = arr.shape
                if img_col not in shape_registry:
                    shape_registry[img_col] = shape
                elif shape_registry[img_col] != shape:
                    print(f"[WARN ] ep{ep_idx:04d} frame{fi:04d} {img_col}: "
                          f"shape {shape} != expected {shape_registry[img_col]}")
                    warnings += 1

        if ep_idx % 50 == 0 or ep_idx == len(parquet_files) - 1:
            shapes = {}
            for img_col in IMAGE_COLS:
                if img_col in df.columns:
                    entry = df[img_col].iloc[0]
                    raw = entry.get("bytes") if isinstance(entry, dict) else entry
                    if raw:
                        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                        if img is not None:
                            shapes[img_col] = f"{img.shape[1]}x{img.shape[0]}"
            print(f"  ep{ep_idx:03d}  frames={n_frames:3d}  {shapes}")

    print(f"\nImage shapes : {shape_registry}")
    if errors == 0 and warnings == 0:
        print("OK  All checks passed")
    else:
        if errors:
            print(f"FAIL  {errors} error(s)")
        if warnings:
            print(f"WARN  {warnings} warning(s)")

    return errors == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: Validate LIBERO LeRobot dataset")
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--fast",    action="store_true",
                        help="Check first frame only per episode (quick sanity check)")
    args = parser.parse_args()

    ok = validate(args.repo_id, fast=args.fast)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
