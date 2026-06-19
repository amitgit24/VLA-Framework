#!/usr/bin/env python3
"""step1: raw RoboTwin HDF5 (one task) -> your training format.

The reading/decoding is done for you. Fill the [TODO] blocks to serialize frames
into your format. Run on a few episodes first:

    python step1_convert.py handover_block --num-episodes 5
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import cv2
    import h5py
except ImportError:
    sys.exit("Requires h5py and opencv-python: pip install h5py opencv-python")

import config as C


def list_episode_ids(task_dir: Path) -> list[int]:
    """Episode files are NOT contiguous — enumerate the directory."""
    ids = []
    for p in (task_dir / "data").glob("episode*.hdf5"):
        s = p.stem.replace("episode", "")
        if s.isdigit():
            ids.append(int(s))
    return sorted(ids)


def load_instructions(task_dir: Path) -> dict:
    f = task_dir / "instruction.json"
    return json.loads(f.read_text()).get("instructions", {}) if f.is_file() else {}


def decode_frames(h5, cam: str) -> np.ndarray:
    """Decode all JPEG-encoded frames of one camera -> (T, H, W, 3)."""
    out = []
    for buf in h5[f"observation/{cam}/rgb"]:
        bgr = cv2.imdecode(np.frombuffer(bytes(buf), np.uint8), cv2.IMREAD_COLOR)
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if C.WRITE_RGB else bgr)
    return np.asarray(out)


def build_actions(state: np.ndarray) -> np.ndarray:
    """state: (T, 14) absolute joint vector -> action target (T, ACTION_DIM)."""
    if C.ACTION_TYPE == "absolute":
        # predict the next absolute pose; last action repeats the final state
        return np.vstack([state[1:], state[-1:]])
    if C.ACTION_TYPE == "delta":
        # delta on arm joints; keep gripper absolute is a common choice — adjust as needed
        delta = np.zeros_like(state)
        delta[:-1] = state[1:] - state[:-1]
        return delta
    raise ValueError(f"Unknown ACTION_TYPE: {C.ACTION_TYPE!r}")


def read_episode(task_dir: Path, ep: int, instructions: dict) -> dict:
    """Return one episode as decoded arrays — the neutral intermediate."""
    with h5py.File(task_dir / "data" / f"episode{ep}.hdf5", "r") as h5:
        state = np.asarray(h5["joint_action/vector"], dtype=np.float32)  # (T, 14)
        images = {cam: decode_frames(h5, cam) for cam in C.CAMERAS}      # cam -> (T,H,W,3)
    return {
        "state": state,
        "action": build_actions(state),
        "images": images,
        "instruction": instructions.get(f"episode_{ep}", ""),
    }


def emit_episode(out_root: Path, task: str, ep: int, episode: dict) -> None:
    """[TODO] Serialize `episode` into YOUR format.

    `episode` keys: state (T,14), action (T,ACTION_DIM), images {cam:(T,H,W,3)}, instruction (str).
    Examples: write a parquet of state/action + mp4 per camera (LeRobot-style), or
    tfrecord / webdataset / npz shards. See the reference robotwin_data_lerobot/step1.
    """
    raise NotImplementedError(
        "Implement emit_episode(): serialize the decoded episode into your training format."
    )


def convert_task(task: str, num_episodes: int | None) -> None:
    task_dir = C.RAW_ROOT / task
    if not task_dir.is_dir():
        raise SystemExit(f"Task dir not found: {task_dir}")
    instructions = load_instructions(task_dir)
    ids = list_episode_ids(task_dir)
    if num_episodes:
        ids = ids[:num_episodes]
    out_root = C.OUTPUT_ROOT / task
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[{task}] {len(ids)} episodes -> {out_root}")
    for ep in ids:
        episode = read_episode(task_dir, ep, instructions)
        emit_episode(out_root, task, ep, episode)
        print(f"  episode{ep}: T={len(episode['state'])} instr={episode['instruction'][:50]!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", nargs="?", help="single task (default: config.TASKS)")
    ap.add_argument("--num-episodes", type=int, default=C.EPISODES_PER_TASK)
    args = ap.parse_args()

    tasks = [args.task] if args.task else (C.TASKS or [p.name for p in C.RAW_ROOT.iterdir() if p.is_dir()])
    for t in tasks:
        convert_task(t, args.num_episodes)


if __name__ == "__main__":
    main()
