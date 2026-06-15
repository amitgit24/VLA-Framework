"""
Downscale handover_block_robotwin parquet images from 640x480 to 320x240.

Reads each episode parquet, decodes each JPEG image, resizes to 320x240,
re-encodes as JPEG, and writes the parquet back in-place.
Also updates meta/info.json to reflect the new image shape.
"""

import json
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

LEROBOT_HOME = Path.home() / ".cache/huggingface/lerobot"
DATASET = "handover_block_robotwin"
CAMERAS = [
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
]
TARGET_W, TARGET_H = 320, 240


def resize_image_bytes(raw: bytes) -> bytes:
    arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    resized = cv2.resize(arr, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return encoded.tobytes()


def process_column(series: pd.Series) -> pd.Series:
    def transform(entry):
        if entry is None or not isinstance(entry, dict):
            return entry
        raw = entry.get("bytes")
        if not raw:
            return entry
        return {"bytes": resize_image_bytes(raw), "path": entry.get("path", "")}
    return series.map(transform)


def main():
    chunk_dir = LEROBOT_HOME / DATASET / "data" / "chunk-000"
    parquet_files = sorted(chunk_dir.glob("*.parquet"))
    print(f"Found {len(parquet_files)} parquet files in {chunk_dir}")

    for i, pf in enumerate(parquet_files):
        df = pd.read_parquet(pf)
        for cam in CAMERAS:
            if cam in df.columns:
                df[cam] = process_column(df[cam])
        df.to_parquet(pf, index=False)
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  [{i+1}/{len(parquet_files)}] {pf.name}")

    # Update info.json image shapes
    info_path = LEROBOT_HOME / DATASET / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    for cam in CAMERAS:
        if cam in info["features"]:
            info["features"][cam]["shape"] = [3, TARGET_H, TARGET_W]
    info_path.write_text(json.dumps(info, indent=4))
    print(f"\nUpdated {info_path}")

    # Quick verification
    df0 = pd.read_parquet(parquet_files[0])
    raw = df0[CAMERAS[0]].iloc[0]["bytes"]
    arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    print(f"Verification — first frame shape: {arr.shape}  (expected {TARGET_H}x{TARGET_W}x3)")


if __name__ == "__main__":
    main()
