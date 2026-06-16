"""Step 4 — Validate a LeRobot dataset's images and schema.

Checks each parquet for missing camera columns, empty/None image bytes, JPEG
decode failures, all-black frames, and shape inconsistencies.

Usage:
  python step4_validate_dataset.py --config my_dataset_config.json
  python step4_validate_dataset.py --config my_dataset_config.json --repo-id some_repo --fast
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from config_schema import DatasetConfig

LEROBOT_HOME = Path.home() / ".cache/huggingface/lerobot"


def _bytes(entry):
    if entry is None:
        return None
    if isinstance(entry, dict):
        return entry.get("bytes")
    if isinstance(entry, (bytes, bytearray)):
        return entry
    return None


def validate(repo_id: str, cam_cols: list[str], fast: bool) -> bool:
    chunk_dir = LEROBOT_HOME / repo_id / "data" / "chunk-000"
    files = sorted(chunk_dir.glob("*.parquet"))
    if not files:
        print(f"[ERROR] no parquet in {chunk_dir}")
        return False
    print(f"\n{'='*60}\nDataset  : {repo_id}\nEpisodes : {len(files)}\n{'='*60}")

    warns = errs = 0
    shapes: dict[str, tuple] = {}
    for pf in files:
        ep = int(pf.stem.split("_")[1])
        df = pd.read_parquet(pf)
        rows = [0] if fast else range(len(df))
        for col in cam_cols:
            if col not in df.columns:
                print(f"[ERROR] ep{ep:04d} missing column {col}")
                errs += 1
                continue
            for fi in rows:
                raw = _bytes(df[col].iloc[fi])
                if not raw:
                    print(f"[WARN ] ep{ep:04d} f{fi:04d} {col}: empty/None")
                    warns += 1
                    continue
                arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if arr is None:
                    print(f"[ERROR] ep{ep:04d} f{fi:04d} {col}: decode failed")
                    errs += 1
                    continue
                if arr.max() == 0:
                    print(f"[WARN ] ep{ep:04d} f{fi:04d} {col}: all-black")
                    warns += 1
                if col not in shapes:
                    shapes[col] = arr.shape
                elif shapes[col] != arr.shape:
                    print(f"[WARN ] ep{ep:04d} f{fi:04d} {col}: shape {arr.shape} != {shapes[col]}")
                    warns += 1
        if ep % 50 == 0 or pf == files[-1]:
            print(f"  ep{ep:04d} frames={len(df)}")

    print(f"\nImage shapes : {shapes}")
    if errs == 0 and warns == 0:
        print("OK  All images passed validation")
    else:
        print(f"{'FAIL' if errs else 'WARN'}  errors={errs} warnings={warns}")
    return errs == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4: validate dataset images")
    parser.add_argument("--config", required=True)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    cfg = DatasetConfig.load(args.config)
    cam_cols = [f"observation.images.{c.lerobot_name}" for c in cfg.cameras]

    if args.repo_id:
        repos = [args.repo_id]
    elif cfg.output_mode == "combined":
        repos = [cfg.merged_repo_id]
    else:
        repos = [repo for _, repo in cfg.tasks]

    ok = all(validate(r, cam_cols, args.fast) for r in repos)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
