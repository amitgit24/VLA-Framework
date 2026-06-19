"""Step 1 — Raw RoboTwin HDF5 → Intermediate ALOHA-style HDF5.

Raw RoboTwin layout (per episode):
  data/{task_name}/data/episode{i}.hdf5
    /endpose/left_gripper   (N,)       gripper angle
    /endpose/left_endpose   (N, 7)     cartesian pose [x,y,z,qw,qx,qy,qz]
    /endpose/right_gripper  (N,)
    /endpose/right_endpose  (N, 7)
    /observation/{cam}/rgb  (N,)       JPEG-compressed bytes per frame

Intermediate output layout (per episode):
  processed_data/{task_name}-{N}/episode_{i}/
    episode_{i}.hdf5
      /action              (N-1, 16)  next-frame state used as action target
      /observations/qpos   (N-1, 16)  current state
      /observations/images/cam_high          compressed JPEG bytes
      /observations/images/cam_left_wrist    compressed JPEG bytes
      /observations/images/cam_right_wrist   compressed JPEG bytes
    instructions.json      {instructions: [...]}

Usage:
  python step1_process_raw.py <task_name> <num_episodes> [--instruction "..."]
  python step1_process_raw.py handover_block 50
  python step1_process_raw.py click_bell 50 --instruction "Click the bell"
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import h5py
import numpy as np

from pipeline_config import (
    CAMERA_MAP,
    EPISODES_PER_TASK,
    INTERMEDIATE_ROOT,
    MOTORS,
    RAW_DATA_ROOT,
)


def load_raw_episode(hdf5_path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, list]]:
    """Load one raw RoboTwin episode. Returns (states [N,16], actions [N-1,16], images)."""
    with h5py.File(hdf5_path, "r") as f:
        left_gripper = f["/endpose/left_gripper"][()]    # (N,)
        left_endpose = f["/endpose/left_endpose"][()]    # (N, 7)
        right_gripper = f["/endpose/right_gripper"][()]  # (N,)
        right_endpose = f["/endpose/right_endpose"][()]  # (N, 7)

        # State: [left_x y z qw qx qy qz gripper | right_x y z qw qx qy qz gripper]
        states = np.concatenate(
            [left_endpose, left_gripper[:, None], right_endpose, right_gripper[:, None]],
            axis=1,
        ).astype(np.float32)  # (N, 16)

        # Actions are the next state (shift by 1 frame)
        actions = states[1:]   # (N-1, 16)
        states = states[:-1]   # (N-1, 16)  — align lengths

        images: dict[str, list] = {lerobot_name: [] for lerobot_name in CAMERA_MAP.values()}
        for raw_cam, lerobot_cam in CAMERA_MAP.items():
            raw_frames = f[f"/observation/{raw_cam}/rgb"][()]  # (N,) or (N, H, W, 3)
            if raw_frames.ndim == 1:
                # Compressed JPEG bytes stored as variable-length bytes
                for j in range(len(states)):
                    bits = np.frombuffer(raw_frames[j], np.uint8)
                    img = cv2.imdecode(bits, cv2.IMREAD_COLOR)
                    images[lerobot_cam].append(img)
            else:
                # Uncompressed uint8 frames
                for j in range(len(states)):
                    images[lerobot_cam].append(raw_frames[j])

    return states, actions, images


def encode_images(imgs: list[np.ndarray]) -> tuple[list[bytes], int]:
    """JPEG-encode a list of BGR images; also return max encoded length for HDF5 dtype."""
    encoded, max_len = [], 0
    for img in imgs:
        ok, buf = cv2.imencode(".jpg", img)
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        jpeg_bytes = buf.tobytes()
        encoded.append(jpeg_bytes)
        max_len = max(max_len, len(jpeg_bytes))
    return encoded, max_len


def load_instructions(raw_task_dir: Path, episode_idx: int) -> list[str]:
    """Load the language instruction for one episode.

    Primary source is the canonical per-episode `instruction.json` (singular) at the
    task-folder root, keyed by episode:

        {"task": "...", "instructions": {"episode_0": "...", ... "episode_499": "..."}}

    A single-element list is returned so the EXACT per-episode instruction is preserved
    end-to-end (step2 does random.choice, which is a no-op over one element). This keeps
    deliberate per-episode splits intact instead of randomizing over a pool.

    Falls back to the legacy `instructions/episode{i}.json` (`seen` list), then to the
    task folder name (for any task that has no instruction.json).
    """
    canonical = raw_task_dir / "instruction.json"
    if canonical.exists():
        instr = json.loads(canonical.read_text()).get("instructions", {})
        key = f"episode_{episode_idx}"
        if key in instr:
            return [instr[key]]

    legacy = raw_task_dir / "instructions" / f"episode{episode_idx}.json"
    if legacy.exists():
        data = json.loads(legacy.read_text())
        return data.get("seen", data.get("instructions", [str(raw_task_dir.name)]))

    return [raw_task_dir.name.replace("_", " ")]


def save_intermediate_episode(
    save_dir: Path,
    ep_idx: int,
    states: np.ndarray,
    actions: np.ndarray,
    images: dict[str, list],
    instructions: list[str],
) -> None:
    ep_dir = save_dir / f"episode_{ep_idx}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    (ep_dir / "instructions.json").write_text(
        json.dumps({"instructions": instructions}, indent=2)
    )

    hdf5_path = ep_dir / f"episode_{ep_idx}.hdf5"
    with h5py.File(hdf5_path, "w") as f:
        f.create_dataset("action", data=actions)
        obs = f.create_group("observations")
        obs.create_dataset("qpos", data=states)

        img_group = obs.create_group("images")
        for cam_name, imgs in images.items():
            encoded, max_len = encode_images(imgs)
            img_group.create_dataset(
                cam_name,
                data=[b.ljust(max_len, b"\x00") for b in encoded],
                dtype=f"S{max_len}",
            )


def process_task(
    task_name: str,
    num_episodes: int,
    raw_data_root: Path = RAW_DATA_ROOT,
    intermediate_root: Path = INTERMEDIATE_ROOT,
    instruction_override: str | None = None,
) -> int:
    """Convert raw RoboTwin episodes for one task to intermediate HDF5 format."""
    raw_task_dir = raw_data_root / task_name
    save_dir = intermediate_root / f"{task_name}-{num_episodes}"

    if not raw_task_dir.exists():
        raise FileNotFoundError(f"Raw task directory not found: {raw_task_dir}")

    save_dir.mkdir(parents=True, exist_ok=True)
    converted = 0

    for i in range(num_episodes):
        hdf5_path = raw_task_dir / "data" / f"episode{i}.hdf5"
        if not hdf5_path.exists():
            print(f"[WARN] Missing: {hdf5_path} — skipping")
            continue

        states, actions, images = load_raw_episode(hdf5_path)

        if instruction_override:
            instructions = [instruction_override]
        else:
            instructions = load_instructions(raw_task_dir, i)

        save_intermediate_episode(save_dir, i, states, actions, images, instructions)
        converted += 1
        print(f"  [{task_name}] episode {i:03d} done  ({states.shape[0]} frames)")

    print(f"Converted {converted}/{num_episodes} episodes → {save_dir}")
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: Raw RoboTwin HDF5 → Intermediate HDF5")
    parser.add_argument("task_name", help="Task folder name under RAW_DATA_ROOT (e.g. handover_block)")
    parser.add_argument("num_episodes", type=int, default=EPISODES_PER_TASK, nargs="?",
                        help=f"Number of episodes to convert (default {EPISODES_PER_TASK})")
    parser.add_argument("--instruction", default=None,
                        help="Single instruction string to use for all episodes")
    parser.add_argument("--raw-root", type=Path, default=RAW_DATA_ROOT)
    parser.add_argument("--out-root", type=Path, default=INTERMEDIATE_ROOT)
    args = parser.parse_args()

    process_task(
        task_name=args.task_name,
        num_episodes=args.num_episodes,
        raw_data_root=args.raw_root,
        intermediate_root=args.out_root,
        instruction_override=args.instruction,
    )


if __name__ == "__main__":
    main()
