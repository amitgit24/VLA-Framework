"""Step 3 — Validate an ALOHA LeRobot Dataset.

Checks every parquet file for:
  - Missing camera columns
  - None / empty image bytes
  - JPEG decode failures (corrupt data)
  - All-black frames
  - Shape inconsistencies across episodes
  - State and action dimension consistency

Usage:
  python step3_validate_dataset.py --repo-id my_org/my_aloha_task
  python step3_validate_dataset.py --repo-id my_org/my_aloha_task --fast
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pipeline_config import CAMERAS, LEROBOT_HOME, MOTORS

CAMERA_COLS  = [f"observation.images.{c}" for c in CAMERAS]
EXPECTED_DIM = len(MOTORS)  # 14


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

        # ── State / action dimension check ────────────────────────────────────
        for col in ("observation.state", "action"):
            if col not in df.columns:
                print(f"[ERROR] ep{ep_idx:04d} missing column: {col}")
                errors += 1
                continue
            dim = len(df[col].iloc[0])
            if dim != EXPECTED_DIM:
                print(f"[ERROR] ep{ep_idx:04d} {col}: dim={dim}, expected {EXPECTED_DIM}")
                errors += 1

        # ── Camera image checks ───────────────────────────────────────────────
        for cam_col in CAMERA_COLS:
            if cam_col not in df.columns:
                # Some ALOHA setups may not have all 4 cameras — warn only
                print(f"[WARN ] ep{ep_idx:04d} missing column: {cam_col}")
                warnings += 1
                continue

            for fi in frame_range:
                entry = df[cam_col].iloc[fi]

                if entry is None:
                    print(f"[WARN ] ep{ep_idx:04d} frame{fi:04d} {cam_col}: None entry")
                    warnings += 1
                    continue

                raw = entry.get("bytes") if isinstance(entry, dict) else None
                if raw is None or len(raw) == 0:
                    print(f"[WARN ] ep{ep_idx:04d} frame{fi:04d} {cam_col}: empty bytes")
                    warnings += 1
                    continue

                arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if arr is None:
                    print(f"[ERROR] ep{ep_idx:04d} frame{fi:04d} {cam_col}: JPEG decode failed")
                    errors += 1
                    continue

                if arr.max() == 0:
                    print(f"[WARN ] ep{ep_idx:04d} frame{fi:04d} {cam_col}: all-black frame")
                    warnings += 1

                shape = arr.shape
                if cam_col not in shape_registry:
                    shape_registry[cam_col] = shape
                elif shape_registry[cam_col] != shape:
                    print(f"[WARN ] ep{ep_idx:04d} frame{fi:04d} {cam_col}: "
                          f"shape {shape} != expected {shape_registry[cam_col]}")
                    warnings += 1

        if ep_idx % 50 == 0 or ep_idx == len(parquet_files) - 1:
            shapes = {}
            for cam_col in CAMERA_COLS:
                if cam_col in df.columns:
                    raw = df[cam_col].iloc[0].get("bytes")
                    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        shapes[cam_col.split(".")[-1]] = f"{img.shape[1]}x{img.shape[0]}"
            print(f"  ep{ep_idx:03d}  frames={n_frames:3d}  {shapes}")

    print(f"\nCamera shapes : {shape_registry}")
    if errors == 0 and warnings == 0:
        print("OK  All checks passed")
    else:
        if errors:
            print(f"FAIL  {errors} error(s)")
        if warnings:
            print(f"WARN  {warnings} warning(s)")

    return errors == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: Validate ALOHA LeRobot dataset")
    parser.add_argument("--repo-id", required=True, help="LeRobot repo_id to validate")
    parser.add_argument("--fast",    action="store_true",
                        help="Check first frame only per episode (quick sanity check)")
    args = parser.parse_args()

    ok = validate(args.repo_id, fast=args.fast)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
