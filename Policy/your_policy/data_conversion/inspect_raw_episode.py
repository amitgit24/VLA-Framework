#!/usr/bin/env python3
"""Inspect a single raw RoboTwin episode — proof that extraction works.

Prints every HDF5 dataset's shape/dtype, the episode instruction, the
joint_action vector layout, and optionally decodes one RGB frame to disk so you
can verify decoding + channel order before writing a converter.

Usage:
    python inspect_raw_episode.py <task_name> [--episode N] [--cam head_camera]
                                  [--save-frame OUT.png] [--frame T]
                                  [--raw-root /path/to/RAW ROBOTWIN DATA]

Examples:
    python inspect_raw_episode.py move_stapler_pad --episode 0 --save-frame /tmp/f.png
    python inspect_raw_episode.py handover_block            # uses first episode found
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

try:
    import h5py
except ImportError:
    sys.exit("h5py is required: pip install h5py")


def find_repo_root(start: Path) -> Path:
    """Walk up until we find the dir containing Policy/ and Dataset/. Name-agnostic."""
    d = start.resolve()
    while d != d.parent:
        if (d / "Policy").is_dir() and (d / "Dataset").is_dir():
            return d
        d = d.parent
    raise SystemExit("Could not locate repo root (a dir with Policy/ and Dataset/).")


def default_raw_root() -> Path:
    root = find_repo_root(Path(__file__))
    return root / "Dataset" / "raw_data" / "RAW ROBOTWIN DATA"


def list_episode_ids(task_dir: Path) -> list[int]:
    data_dir = task_dir / "data"
    if not data_dir.is_dir():
        raise SystemExit(f"No data/ dir in {task_dir}")
    ids = []
    for p in data_dir.glob("episode*.hdf5"):
        stem = p.stem.replace("episode", "")
        if stem.isdigit():
            ids.append(int(stem))
    if not ids:
        raise SystemExit(f"No episode*.hdf5 files in {data_dir}")
    return sorted(ids)


def load_instruction(task_dir: Path, episode: int) -> str | None:
    f = task_dir / "instruction.json"
    if not f.is_file():
        return None
    data = json.loads(f.read_text())
    instrs = data.get("instructions", {})
    return instrs.get(f"episode_{episode}")


def decode_rgb(h5: "h5py.File", cam: str, frame: int) -> np.ndarray:
    """RoboTwin stores per-frame RGB as JPEG bytes — decode to an (H, W, 3) array."""
    import cv2

    buf = h5[f"observation/{cam}/rgb"][frame]
    arr = np.frombuffer(bytes(buf), np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise SystemExit(f"Failed to decode {cam} frame {frame} (not a valid image buffer).")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task_name", help="e.g. move_stapler_pad")
    ap.add_argument("--episode", type=int, default=None, help="episode id (default: first found)")
    ap.add_argument("--cam", default="head_camera",
                    help="camera for --save-frame (head_camera/front_camera/left_camera/right_camera)")
    ap.add_argument("--frame", type=int, default=0, help="frame index for --save-frame")
    ap.add_argument("--save-frame", default=None, help="write one decoded RGB frame to this path")
    ap.add_argument("--raw-root", default=None, help="override RAW ROBOTWIN DATA path")
    args = ap.parse_args()

    raw_root = Path(args.raw_root) if args.raw_root else default_raw_root()
    task_dir = raw_root / args.task_name
    if not task_dir.is_dir():
        raise SystemExit(f"Task dir not found: {task_dir}")

    episode_ids = list_episode_ids(task_dir)
    episode = args.episode if args.episode is not None else episode_ids[0]
    if episode not in episode_ids:
        raise SystemExit(f"Episode {episode} not found. Available (first 10): {episode_ids[:10]} … "
                         f"({len(episode_ids)} total)")

    hdf5_path = task_dir / "data" / f"episode{episode}.hdf5"
    print(f"Task        : {args.task_name}")
    print(f"Episodes    : {len(episode_ids)} (ids {episode_ids[0]}…{episode_ids[-1]}, non-contiguous)")
    print(f"Inspecting  : {hdf5_path}")
    print(f"Instruction : {load_instruction(task_dir, episode)!r}\n")

    print("HDF5 datasets (name | shape | dtype):")
    with h5py.File(hdf5_path, "r") as h5:
        def show(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  {name:48s} {str(obj.shape):16s} {obj.dtype}")
        h5.visititems(show)

        vec = h5["joint_action/vector"]
        T = vec.shape[0]
        print(f"\nTimesteps (T)        : {T}")
        print("joint_action/vector layout (14,): "
              "[L_arm(6) | L_gripper(1) | R_arm(6) | R_gripper(1)]")
        print(f"  vector[0]          : {np.asarray(vec[0])}")

        if args.save_frame:
            img = decode_rgb(h5, args.cam, args.frame)
            import cv2
            out = Path(args.save_frame)
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            print(f"\nSaved {args.cam} frame {args.frame} ({img.shape}, RGB) → {out}")


if __name__ == "__main__":
    main()
