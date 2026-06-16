"""Step 4 — Validate a LeRobot dataset's images and schema.

Checks every parquet file for:
  - Missing camera columns
  - None / empty image bytes
  - JPEG decode failures (corrupt data)
  - All-black frames (likely a bad capture)
  - Shape inconsistencies across episodes

Usage:
  python step4_validate_dataset.py                              # validate merged dataset
  python step4_validate_dataset.py --repo-id handover_block_robotwin
  python step4_validate_dataset.py --repo-id all_tasks_robotwin --fast   # first frame only
"""

import argparse
import sys

import cv2
import numpy as np
import pandas as pd

from config import CAMERAS, LEROBOT_HOME, MERGED_REPO_ID

CAMERA_COLS = [f"observation.images.{c}" for c in CAMERAS]


def _extract_bytes(entry):
    """LeRobot stores image cells as {'bytes': ..., 'path': ...} or raw bytes."""
    if entry is None:
        return None
    if isinstance(entry, dict):
        return entry.get("bytes")
    if isinstance(entry, (bytes, bytearray)):
        return entry
    return None


def validate_dataset(repo_id: str, *, fast: bool = False) -> bool:
    chunk_dir = LEROBOT_HOME / repo_id / "data" / "chunk-000"
    parquet_files = sorted(chunk_dir.glob("*.parquet"))
    if not parquet_files:
        print(f"[ERROR] No parquet files found in {chunk_dir}")
        return False

    print(f"\n{'='*60}\nDataset  : {repo_id}\nEpisodes : {len(parquet_files)}\n{'='*60}")

    total_warnings = total_errors = 0
    shape_registry: dict[str, tuple] = {}

    for pf in parquet_files:
        ep_idx = int(pf.stem.split("_")[1])
        df = pd.read_parquet(pf)
        n_frames = len(df)
        rows = [0] if fast else range(n_frames)

        for cam_col in CAMERA_COLS:
            if cam_col not in df.columns:
                print(f"[ERROR] ep{ep_idx:04d} missing column: {cam_col}")
                total_errors += 1
                continue

            for fi in rows:
                raw = _extract_bytes(df[cam_col].iloc[fi])
                if not raw:
                    print(f"[WARN ] ep{ep_idx:04d} frame{fi:04d} {cam_col}: empty/None")
                    total_warnings += 1
                    continue
                arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if arr is None:
                    print(f"[ERROR] ep{ep_idx:04d} frame{fi:04d} {cam_col}: JPEG decode failed")
                    total_errors += 1
                    continue
                if arr.max() == 0:
                    print(f"[WARN ] ep{ep_idx:04d} frame{fi:04d} {cam_col}: all-black frame")
                    total_warnings += 1
                shape = arr.shape
                if cam_col not in shape_registry:
                    shape_registry[cam_col] = shape
                elif shape_registry[cam_col] != shape:
                    print(f"[WARN ] ep{ep_idx:04d} frame{fi:04d} {cam_col}: "
                          f"shape {shape} != {shape_registry[cam_col]}")
                    total_warnings += 1

        if ep_idx % 50 == 0 or pf == parquet_files[-1]:
            print(f"  ep{ep_idx:04d}  frames={n_frames}")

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
    parser = argparse.ArgumentParser(description="Step 4: Validate LeRobot dataset images")
    parser.add_argument("--repo-id", default=MERGED_REPO_ID)
    parser.add_argument("--fast", action="store_true", help="Check only first frame per episode")
    args = parser.parse_args()
    sys.exit(0 if validate_dataset(args.repo_id, fast=args.fast) else 1)


if __name__ == "__main__":
    main()
