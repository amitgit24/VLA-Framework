"""Step 1 — Raw RoboTwin HDF5 → LeRobot v2.x dataset (direct, with per-timestep subtask).

Reads RoboTwin episodes for ONE task and writes a LeRobot dataset to
    <TRAINING_DATA_ROOT>/<repo_id>/
(NOT the HuggingFace cache).  After each episode is saved, a per-timestep
``subtask_annotation`` string column is added to that episode's parquet, expanded
from the raw subtask intervals.

Raw RoboTwin layout (per episode):
  <RAW_DATA_ROOT>/<task>/
    data/episode{i}.hdf5
      /joint_action/vector   (T, 14)   L arm(6)+L grip+R arm(6)+R grip   ← "joint" source
      /endpose/left_endpose  (T, 7)    [x,y,z,qw,qx,qy,qz]               ┐
      /endpose/left_gripper  (T,)                                        ├ "endpose" source (16)
      /endpose/right_endpose (T, 7)                                      │
      /endpose/right_gripper (T,)                                        ┘
      /observation/head_camera/rgb   (T,)  JPEG bytes
      /observation/left_camera/rgb   (T,)  JPEG bytes
      /observation/right_camera/rgb  (T,)  JPEG bytes
    instruction.json   {"task": ..., "instructions": {"episode_0": "...", ...}}
    subtask/episode{i}_subtasks.json
      [{"subtask": "...", "start_frame": int, "end_frame": int, ...}, ...]

Output (written by the LeRobot library, then post-processed for subtask):
  <TRAINING_DATA_ROOT>/<repo_id>/
    data/chunk-000/episode_XXXXXX.parquet   (+ subtask_annotation column)
    meta/info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl

Usage:
  python step1_convert_to_lerobot.py handover_block handover_block_robotwin
  python step1_convert_to_lerobot.py handover_block handover_block_robotwin --num-episodes 50
"""

import argparse
import dataclasses
import json
import re
import shutil
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import torch
import tqdm

from config import (
    ACTION_CONVENTION,
    CAMERA_MAP,
    EPISODES_PER_TASK,
    FPS,
    IMAGE_WRITER_PROCESSES,
    IMAGE_WRITER_THREADS,
    MOTORS,
    RAW_DATA_ROOT,
    ROBOT_TYPE,
    STATE_ACTION_SOURCE,
    SUBTASK_COLUMN,
    SUBTASK_DIRNAME,
    SUBTASK_FALLBACK,
    SUBTASK_FILE_TEMPLATE,
    TOLERANCE_S,
    TRAINING_DATA_ROOT,
    USE_VIDEOS,
    VIDEO_CODEC,
    WRITE_RGB,
)

# This pipeline targets the LeRobot v2.x on-disk layout (per-episode parquet under
# data/chunk-000/), which step3 merges by copying parquet only.  Run it in the SAME
# environment as the Pi_05 examples/convert_robotwin pipeline (the `lerobot.common`
# namespace).  The newer lerobot (`lerobot.datasets`, v0.5+) writes a different,
# consolidated layout that step3 cannot merge — do not use it here.
try:
    from lerobot.common.datasets import lerobot_dataset as _lrd_mod
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
except ModuleNotFoundError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "Could not import `lerobot.common.datasets` (LeRobot v2.x).\n"
        "Activate the same environment used for Pi_05/examples/convert_robotwin.\n"
        "The newer `lerobot.datasets` (v0.5+) is NOT compatible with this pipeline's "
        "per-episode parquet merge."
    ) from exc


def _force_video_codec(codec: str) -> None:
    """Make LeRobot encode mp4s with `codec` instead of its libsvtav1 default.

    `encode_episode_videos` calls the module-level `encode_video_frames` with no
    vcodec argument, so we rebind that name to a partial pinning the codec. AV1
    (libsvtav1) is not decodable by decord/OpenCV here, so we use h264.
    """
    import functools
    orig = _lrd_mod.encode_video_frames
    if getattr(orig, "_codec_pinned", None) == codec:
        return
    pinned = functools.partial(orig, vcodec=codec)
    pinned._codec_pinned = codec  # type: ignore[attr-defined]
    _lrd_mod.encode_video_frames = pinned


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = USE_VIDEOS
    tolerance_s: float = TOLERANCE_S
    image_writer_processes: int = IMAGE_WRITER_PROCESSES
    image_writer_threads: int = IMAGE_WRITER_THREADS
    video_backend: str | None = None


DEFAULT_CONFIG = DatasetConfig()


# ── Raw readers ───────────────────────────────────────────────────────────────
def _decode_rgb(raw_frames: np.ndarray) -> np.ndarray:
    """Decode a (T,) array of JPEG byte-strings → (T, H, W, 3) uint8.

    OpenCV decodes to BGR; when WRITE_RGB is set we convert to true RGB so the
    encoded mp4s are correctly coloured (no legacy R↔B swap needed at load time).
    """
    decoded = []
    for raw in raw_frames:
        bits = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(bits, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("JPEG decode failed for a frame")
        if WRITE_RGB:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        decoded.append(img)
    return np.asarray(decoded)


def load_state_action(f: h5py.File, source: str) -> np.ndarray:
    """Return the full (T, D) state array for the chosen source."""
    if source == "joint":
        full = f["/joint_action/vector"][()].astype(np.float32)        # (T, 14)
    elif source == "endpose":
        le = f["/endpose/left_endpose"][()]                            # (T, 7)
        lg = f["/endpose/left_gripper"][()][:, None]                   # (T, 1)
        re_ = f["/endpose/right_endpose"][()]                          # (T, 7)
        rg = f["/endpose/right_gripper"][()][:, None]                  # (T, 1)
        full = np.concatenate([le, lg, re_, rg], axis=1).astype(np.float32)  # (T, 16)
    else:
        raise ValueError(f"Unknown STATE_ACTION_SOURCE: {source!r}")
    return full


def load_episode(hdf5_path: Path, source: str):
    """Load one raw episode → (state, action, images, n_frames)."""
    with h5py.File(hdf5_path, "r") as f:
        full = load_state_action(f, source)                            # (T, D)

        if ACTION_CONVENTION == "next_frame":
            state = full[:-1]
            action = full[1:]
        elif ACTION_CONVENTION == "same_frame":
            state = full
            action = full.copy()
        else:
            raise ValueError(f"Unknown ACTION_CONVENTION: {ACTION_CONVENTION!r}")

        n_frames = state.shape[0]

        images: dict[str, np.ndarray] = {}
        for raw_cam, lerobot_cam in CAMERA_MAP.items():
            frames = _decode_rgb(f[f"/observation/{raw_cam}/rgb"][()])  # (T, H, W, 3)
            images[lerobot_cam] = frames[:n_frames]                     # align to state length

    return torch.from_numpy(state), torch.from_numpy(action), images, n_frames


def probe_image_shape(hdf5_path: Path) -> tuple[int, int, int]:
    """Return (C, H, W) by decoding the first head_camera frame."""
    head_cam = next(iter(CAMERA_MAP))
    with h5py.File(hdf5_path, "r") as f:
        raw = f[f"/observation/{head_cam}/rgb"][0]
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    return (3, h, w)


# ── Instructions ────────────────────────────────────────────────────────────
def load_instruction(raw_task_dir: Path, episode_idx: int) -> str:
    """Resolve the language instruction for one episode.

    Handles the canonical RoboTwin form and several "little difference" variants:
      {"task": ..., "instructions": {"episode_0": "..."}}        ← canonical
      {"instructions": {"0": "..."}}                              ← bare index keys
      {"instructions": ["...", "..."]}                            ← flat list (use first)
      {"instructions": "..."}                                     ← single string
      instructions/episode{i}.json  with {"seen": [...]}          ← legacy per-episode files
    Falls back to the task folder name.
    """
    fallback = raw_task_dir.name.replace("_", " ")

    canonical = raw_task_dir / "instruction.json"
    if canonical.exists():
        instr = json.loads(canonical.read_text()).get("instructions")
        if isinstance(instr, dict):
            for key in (f"episode_{episode_idx}", f"episode{episode_idx}", str(episode_idx)):
                if key in instr and instr[key]:
                    return instr[key]
        elif isinstance(instr, list) and instr:
            return instr[0]
        elif isinstance(instr, str) and instr:
            return instr

    legacy = raw_task_dir / "instructions" / f"episode{episode_idx}.json"
    if legacy.exists():
        data = json.loads(legacy.read_text())
        pool = data.get("seen") or data.get("instructions")
        if isinstance(pool, list) and pool:
            return pool[0]
        if isinstance(pool, str) and pool:
            return pool

    return fallback


# ── Subtasks ──────────────────────────────────────────────────────────────────
def load_subtask_intervals(raw_task_dir: Path, episode_idx: int) -> list[dict] | None:
    """Read the raw subtask interval list for one episode, or None if absent."""
    path = raw_task_dir / SUBTASK_DIRNAME / SUBTASK_FILE_TEMPLATE.format(idx=episode_idx)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return data if isinstance(data, list) else None


def expand_subtasks(intervals: list[dict] | None, n_frames: int, fallback: str) -> list[str]:
    """Expand subtask intervals into a per-timestep list of length n_frames.

    Each frame i gets the subtask whose [start_frame, end_frame) contains it.
    Frames not covered by any interval (or when intervals are missing) use the
    last seen subtask, else `fallback`.
    """
    out = [fallback] * n_frames
    if not intervals:
        return out

    for interval in sorted(intervals, key=lambda d: d.get("start_frame", 0)):
        name = interval.get("subtask", "")
        start = int(interval.get("start_frame", 0))
        end = int(interval.get("end_frame", start))
        for i in range(max(0, start), min(n_frames, end)):
            out[i] = name

    # Forward-fill any gaps (e.g. trailing frames the intervals didn't reach).
    prev = fallback
    for i in range(n_frames):
        if out[i] == fallback and prev != fallback:
            out[i] = prev
        else:
            prev = out[i]
    return out


def attach_subtask_column(dataset_root: Path, local_ep_idx: int, subtasks: list[str]) -> None:
    """Add the per-timestep subtask column to one already-saved episode parquet."""
    pf = dataset_root / "data" / "chunk-000" / f"episode_{local_ep_idx:06d}.parquet"
    if not pf.exists():
        raise FileNotFoundError(f"Expected episode parquet not found: {pf}")
    df = pd.read_parquet(pf)
    if len(df) != len(subtasks):
        raise ValueError(
            f"Subtask length {len(subtasks)} != parquet rows {len(df)} for {pf.name}"
        )
    # Map each row to its subtask by frame_index value (robust to row ordering).
    if "frame_index" in df.columns:
        df[SUBTASK_COLUMN] = [subtasks[int(fi)] for fi in df["frame_index"].tolist()]
    else:
        df[SUBTASK_COLUMN] = subtasks
    df.to_parquet(pf, index=False)


def _episode_index(hdf5_path: Path) -> int:
    m = re.search(r"episode(\d+)\.hdf5$", hdf5_path.name)
    return int(m.group(1)) if m else -1


def list_episodes(raw_task_dir: Path) -> list[Path]:
    """Return episodeN.hdf5 paths sorted by numeric index."""
    data_dir = raw_task_dir / "data"
    files = list(data_dir.glob("episode*.hdf5"))
    return sorted(files, key=_episode_index)


# ── LeRobot dataset construction ──────────────────────────────────────────────
def create_empty_dataset(
    repo_id: str,
    image_shape: tuple[int, int, int],
    cfg: DatasetConfig = DEFAULT_CONFIG,
) -> LeRobotDataset:
    features: dict = {
        "observation.state": {"dtype": "float32", "shape": (len(MOTORS),), "names": [MOTORS]},
        "action":            {"dtype": "float32", "shape": (len(MOTORS),), "names": [MOTORS]},
    }
    mode = "video" if cfg.use_videos else "image"
    for cam in CAMERA_MAP.values():
        features[f"observation.images.{cam}"] = {
            "dtype": mode,
            "shape": image_shape,
            "names": ["channels", "height", "width"],
        }

    dest = TRAINING_DATA_ROOT / repo_id
    if dest.exists():
        print(f"Removing existing dataset at {dest}")
        shutil.rmtree(dest)

    return LeRobotDataset.create(
        repo_id=repo_id,
        root=dest,                       # ← project-local output, not the HF cache
        fps=FPS,
        robot_type=ROBOT_TYPE,
        features=features,
        use_videos=cfg.use_videos,
        tolerance_s=cfg.tolerance_s,
        image_writer_processes=cfg.image_writer_processes,
        image_writer_threads=cfg.image_writer_threads,
        video_backend=cfg.video_backend,
    )


def convert_task(
    task_name: str,
    repo_id: str,
    num_episodes: int | None = EPISODES_PER_TASK,
    source: str = STATE_ACTION_SOURCE,
    raw_data_root: Path = RAW_DATA_ROOT,
    push_to_hub: bool = False,
) -> None:
    raw_task_dir = raw_data_root / task_name
    if not raw_task_dir.exists():
        raise FileNotFoundError(f"Raw task directory not found: {raw_task_dir}")

    episode_files = list_episodes(raw_task_dir)
    if not episode_files:
        raise RuntimeError(f"No episode*.hdf5 files found in {raw_task_dir / 'data'}")
    if num_episodes is not None:
        episode_files = episode_files[:num_episodes]

    image_shape = probe_image_shape(episode_files[0])
    print(f"Task '{task_name}' → repo '{repo_id}'")
    print(f"  source={source} ({len(MOTORS)}-dim) | episodes={len(episode_files)} | image={image_shape}")

    if USE_VIDEOS:
        _force_video_codec(VIDEO_CODEC)

    dataset = create_empty_dataset(repo_id, image_shape)

    n_missing_subtask = 0
    # local episode index (0..N-1) follows save order, which LeRobot uses for filenames.
    for local_ep_idx, ep_path in enumerate(tqdm.tqdm(episode_files, desc="Converting episodes")):
        ep_idx = _episode_index(ep_path)
        state, action, images, n_frames = load_episode(ep_path, source)
        instruction = load_instruction(raw_task_dir, ep_idx)

        intervals = load_subtask_intervals(raw_task_dir, ep_idx)
        if intervals is None:
            n_missing_subtask += 1
        fallback = instruction if SUBTASK_FALLBACK == "instruction" else SUBTASK_FALLBACK
        subtasks = expand_subtasks(intervals, n_frames, fallback)

        for i in range(n_frames):
            frame: dict = {
                "observation.state": state[i],
                "action":            action[i],
                "task":              instruction,
            }
            for cam, arr in images.items():
                frame[f"observation.images.{cam}"] = arr[i]
            dataset.add_frame(frame)

        dataset.save_episode()
        attach_subtask_column(dataset.root, local_ep_idx, subtasks)

    if n_missing_subtask:
        print(f"  WARN: {n_missing_subtask}/{len(episode_files)} episodes had no subtask file "
              f"(used fallback={SUBTASK_FALLBACK!r}).")

    if push_to_hub:
        dataset.push_to_hub()

    print(f"Saved → {TRAINING_DATA_ROOT / repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: Raw RoboTwin HDF5 → LeRobot dataset (+subtask)")
    parser.add_argument("task_name", help="Raw task folder under RAW_DATA_ROOT (e.g. handover_block)")
    parser.add_argument("repo_id", help="LeRobot repo id (e.g. handover_block_robotwin)")
    parser.add_argument("--num-episodes", type=int, default=EPISODES_PER_TASK,
                        help="Cap on episodes to convert (default from config; omit/-1 for all)")
    parser.add_argument("--source", choices=["joint", "endpose"], default=STATE_ACTION_SOURCE,
                        help="State/action source (default from config)")
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args()

    num_episodes = None if (args.num_episodes is not None and args.num_episodes < 0) else args.num_episodes

    if args.source != STATE_ACTION_SOURCE:
        raise SystemExit(
            f"--source={args.source} differs from config STATE_ACTION_SOURCE={STATE_ACTION_SOURCE!r}.\n"
            "MOTORS/STATE_DIM are derived in config.py; edit STATE_ACTION_SOURCE there so the whole "
            "pipeline (norm stats, feature shapes) stays consistent."
        )

    convert_task(
        task_name=args.task_name,
        repo_id=args.repo_id,
        num_episodes=num_episodes,
        source=args.source,
        push_to_hub=args.push_to_hub,
    )


if __name__ == "__main__":
    main()
