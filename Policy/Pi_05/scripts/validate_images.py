"""
Validate images across all episodes in a LeRobot dataset.

Checks for:
  - Missing / None image bytes
  - Zero-length bytes (empty image)
  - JPEG decode failures (corrupt data)
  - All-zero / all-black frames (likely blank capture)
  - Shape inconsistencies across episodes and cameras
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

LEROBOT_HOME = Path.home() / ".cache/huggingface/lerobot"
CAMERAS = ["observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist"]


def validate_dataset(dataset_name: str) -> bool:
    dataset_dir = LEROBOT_HOME / dataset_name
    chunk_dir = dataset_dir / "data" / "chunk-000"
    parquet_files = sorted(chunk_dir.glob("*.parquet"))

    if not parquet_files:
        print(f"[ERROR] No parquet files found in {chunk_dir}")
        return False

    print(f"\n{'='*60}")
    print(f"Dataset : {dataset_name}")
    print(f"Episodes: {len(parquet_files)}")
    print(f"{'='*60}")

    total_warnings = 0
    total_errors = 0
    shape_registry: dict[str, tuple] = {}  # cam -> first-seen shape

    for pf in parquet_files:
        ep_idx = int(pf.stem.split("_")[1])
        df = pd.read_parquet(pf)
        n_frames = len(df)

        for cam in CAMERAS:
            if cam not in df.columns:
                print(f"[ERROR] ep{ep_idx:04d} missing column: {cam}")
                total_errors += 1
                continue

            for frame_idx, row in enumerate(df[cam]):
                # ── 1. Check bytes exist ──────────────────────────────
                if row is None:
                    print(f"[WARN ] ep{ep_idx:04d} frame{frame_idx:04d} {cam}: image entry is None")
                    total_warnings += 1
                    continue

                raw = row.get("bytes") if isinstance(row, dict) else None
                if raw is None or len(raw) == 0:
                    print(f"[WARN ] ep{ep_idx:04d} frame{frame_idx:04d} {cam}: empty bytes (len={len(raw) if raw else 0})")
                    total_warnings += 1
                    continue

                # ── 2. Decode ─────────────────────────────────────────
                arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if arr is None:
                    print(f"[ERROR] ep{ep_idx:04d} frame{frame_idx:04d} {cam}: JPEG decode failed (corrupt bytes)")
                    total_errors += 1
                    continue

                h, w, c = arr.shape

                # ── 3. All-black frame ────────────────────────────────
                if arr.max() == 0:
                    print(f"[WARN ] ep{ep_idx:04d} frame{frame_idx:04d} {cam}: all-zero (black) frame")
                    total_warnings += 1

                # ── 4. Shape consistency ──────────────────────────────
                shape = (h, w, c)
                if cam not in shape_registry:
                    shape_registry[cam] = shape
                elif shape_registry[cam] != shape:
                    print(f"[WARN ] ep{ep_idx:04d} frame{frame_idx:04d} {cam}: "
                          f"shape {shape} != expected {shape_registry[cam]}")
                    total_warnings += 1

        # Print per-episode shape summary (first frame only to keep output manageable)
        if ep_idx % 50 == 0 or ep_idx == len(parquet_files) - 1:
            shapes = {}
            for cam in CAMERAS:
                if cam in df.columns:
                    raw = df[cam].iloc[0].get("bytes")
                    arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    shapes[cam.split(".")[-1]] = f"{arr.shape[1]}x{arr.shape[0]}"
            print(f"  ep{ep_idx:03d}  frames={n_frames:3d}  {shapes}")

    # ── Summary ───────────────────────────────────────────────────────
    print(f"\nFinal image shapes: {shape_registry}")
    if total_errors == 0 and total_warnings == 0:
        print("✓  All images OK — no issues found")
    else:
        if total_errors:
            print(f"✗  {total_errors} ERROR(s) found")
        if total_warnings:
            print(f"⚠  {total_warnings} WARNING(s) found")

    return total_errors == 0


def main(dataset_name: str = "all_tasks_robotwin"):
    ok = validate_dataset(dataset_name)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "all_tasks_robotwin"
    main(name)
