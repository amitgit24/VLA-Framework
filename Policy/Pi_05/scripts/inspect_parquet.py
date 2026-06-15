import argparse
import io
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description="Inspect a LeRobot parquet file.")
    parser.add_argument(
        "file",
        nargs="?",
        default=os.environ.get("LEROBOT_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "lerobot")),
        help="Path to a parquet file, or set LEROBOT_HOME env var",
    )
    parser.add_argument(
        "--dataset", default="handover_block_robotwin",
        help="Dataset name under LEROBOT_HOME (used when 'file' is a directory)"
    )
    parser.add_argument(
        "--chunk", default="chunk-000",
        help="Chunk subdirectory (used when 'file' is a directory)"
    )
    parser.add_argument(
        "--episode", default="episode_000000.parquet",
        help="Episode filename (used when 'file' is a directory)"
    )
    args = parser.parse_args()

    parquet_path = args.file
    if os.path.isdir(parquet_path):
        parquet_path = os.path.join(parquet_path, args.dataset, "data", args.chunk, args.episode)

    table = pq.read_table(parquet_path)
    print(f"Schema:\n{table.schema}")
    print(f"Number of rows: {len(table)}")

    df = table.to_pandas()
    print("\nColumns and their types:")
    print(df.dtypes)

    img_col = "observation.images.cam_high"
    if img_col in df.columns:
        img_struct = df[img_col][0]
        print(f"\nType of data in '{img_col}': {type(img_struct)}")
        img_data = img_struct.get('bytes')
        if isinstance(img_data, (bytes, bytearray)):
            print(f"Length of bytes: {len(img_data)}")
            try:
                img = Image.open(io.BytesIO(img_data))
                print(f"Successfully opened image. Format: {img.format}, Size: {img.size}, Mode: {img.mode}")
            except Exception as e:
                print(f"Could not open as image: {e}")
        else:
            print(f"Image data is not bytes, is {type(img_data)}")
    else:
        print(f"\nColumn '{img_col}' not found.")


if __name__ == "__main__":
    main()
