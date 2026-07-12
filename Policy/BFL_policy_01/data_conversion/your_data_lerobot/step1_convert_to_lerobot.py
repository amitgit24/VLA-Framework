"""Step 1 (TEMPLATE) — YOUR raw data → LeRobot v2.x dataset (mp4 video + subtask).

This is the ONLY file you must edit per dataset (besides config.py).  Implement the
four reader functions marked `# ===== IMPLEMENT =====` for your file format; the rest
(LeRobot writing, mp4 codec, subtask expansion, parquet column) is already done and
matches data_conversion/robotwin_data_lerobot.

What step1 produces per subset:
  <TRAINING_DATA_ROOT>/<repo_id>/
    data/chunk-000/episode_XXXXXX.parquet      observation.state, action, task_index,
                                               subtask_annotation, frame/episode/index, timestamp
    videos/chunk-000/observation.images.<cam>/episode_XXXXXX.mp4   (h264, RGB)
    meta/info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl

Run in the SAME env as the robotwin pipeline (LeRobot v2.x `lerobot.common`) — the
`bfl_convert` env built from Policy/BFL_policy_01/requirements-conversion.txt (or
Policy/Pi_05/.venv).

Usage:
  python step1_convert_to_lerobot.py my_subset_a my_subset_a_lerobot
  python step1_convert_to_lerobot.py my_subset_a my_subset_a_lerobot --num-episodes 50
"""

import argparse
import dataclasses
import json
import shutil
from pathlib import Path

import cv2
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
    SUBTASK_COLUMN,
    TOLERANCE_S,
    TRAINING_DATA_ROOT,
    USE_VIDEOS,
    VIDEO_CODEC,
    WRITE_RGB,
)

try:
    from lerobot.common.datasets import lerobot_dataset as _lrd_mod
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
except ModuleNotFoundError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "Could not import `lerobot.common.datasets` (LeRobot v2.x).\n"
        "Activate the conversion env: `bfl_convert` "
        "(pip install -r Policy/BFL_policy_01/requirements-conversion.txt), or Policy/Pi_05/.venv.\n"
        "The newer `lerobot.datasets` (v0.5+) writes an incompatible layout."
    ) from exc


def _force_video_codec(codec: str) -> None:
    """Make LeRobot encode mp4s with `codec` (h264) instead of its libsvtav1 default."""
    import functools
    orig = _lrd_mod.encode_video_frames
    if getattr(orig, "_codec_pinned", None) == codec:
        return
    pinned = functools.partial(orig, vcodec=codec)
    pinned._codec_pinned = codec  # type: ignore[attr-defined]
    _lrd_mod.encode_video_frames = pinned


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  IMPLEMENT THESE FOUR FUNCTIONS FOR YOUR DATASET                          ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def list_episodes(raw_subset_dir: Path) -> list:
    """# ===== IMPLEMENT =====
    Return a list of episode identifiers (paths, ids, indices…) for ONE subset,
    sorted by episode order.  Each item is passed back to load_episode / load_*.

    Examples:
      - one HDF5 per episode:   return sorted((raw_subset_dir / "data").glob("episode*.hdf5"))
      - one parquet per episode: return sorted((raw_subset_dir).glob("ep_*.parquet"))
      - a directory per episode: return sorted(p for p in raw_subset_dir.iterdir() if p.is_dir())
    """
    raise NotImplementedError("list_episodes: return your per-episode items")


def load_episode(episode) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], int]:
    """# ===== IMPLEMENT =====
    Load ONE episode and return (state, action, images, n_frames):

      state   : float32 array (T, STATE_DIM)   observed proprioceptive state per frame
      action  : float32 array (T, STATE_DIM)   action per frame (same dim as state)
      images  : dict { lerobot_cam_suffix : uint8 array (T, H, W, 3) RGB }
                keys MUST be the VALUES of config.CAMERA_MAP (e.g. "cam_high").
      n_frames: T

    Notes:
      - If your frames are JPEG/PNG bytes or files, decode them to (H, W, 3) uint8.
        OpenCV decodes BGR; with WRITE_RGB the template converts to RGB for you IF you
        return BGR via _decode_bgr() below — or just return RGB directly and set
        WRITE_RGB=False.  Easiest: decode with cv2 and call _to_rgb(frame).
      - state and action MUST share the same dimensionality (STATE_DIM).
      - If you only have ONE vector (e.g. joint positions) and no separate action,
        return it as BOTH state and action and set ACTION_CONVENTION="same_frame".
    """
    raise NotImplementedError("load_episode: return (state, action, images, n_frames)")


def load_instruction(raw_subset_dir: Path, episode, episode_idx: int) -> str:
    """# ===== IMPLEMENT =====
    Return the natural-language instruction for this episode.  This is stored the
    LeRobot way (meta/tasks.jsonl + task_index) automatically — just return the string.

    Common sources:
      - one instruction.json per subset: {"instructions": {"episode_0": "...", ...}}
      - a per-episode .json/.txt
      - a constant per subset
    Fallback to the subset name if unknown.
    """
    return raw_subset_dir.name.replace("_", " ")


def load_subtask_intervals(raw_subset_dir: Path, episode, episode_idx: int) -> list[dict]:
    """# ===== IMPLEMENT (MANDATORY for this dataset) =====
    Return a NON-EMPTY list of subtask intervals for this episode:
        [{"subtask": "Approach the bottle", "start_frame": 0, "end_frame": 54}, ...]
    These are expanded to one subtask string per timestep (config.SUBTASK_COLUMN).

    Subtasks are REQUIRED here — conversion aborts for any episode that returns None
    or an empty list. (Within an episode, frames between intervals are forward-filled,
    and any leading gap before the first interval uses SUBTASK_FALLBACK.)
    """
    raise NotImplementedError("load_subtask_intervals: return this episode's subtask intervals")


# ── Image helpers (use inside load_episode) ───────────────────────────────────
def _to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR frame to RGB (only when WRITE_RGB is set)."""
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB) if WRITE_RGB else frame_bgr


def decode_jpeg_bytes(raw_frames) -> np.ndarray:
    """Helper: (T,) array/list of JPEG byte-strings → (T, H, W, 3) uint8 RGB."""
    out = []
    for raw in raw_frames:
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("JPEG decode failed for a frame")
        out.append(_to_rgb(img))
    return np.asarray(out)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  GENERIC SCAFFOLDING BELOW — usually no need to edit                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝

@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = USE_VIDEOS
    tolerance_s: float = TOLERANCE_S
    image_writer_processes: int = IMAGE_WRITER_PROCESSES
    image_writer_threads: int = IMAGE_WRITER_THREADS
    video_backend: str | None = None


DEFAULT_CONFIG = DatasetConfig()


def _apply_convention(state: np.ndarray, action: np.ndarray):
    """Turn raw (state, action) into stored (observation.state, action) per config."""
    if ACTION_CONVENTION == "as_is":
        return state, action
    if ACTION_CONVENTION == "same_frame":
        return state, state.copy()           # action == observation.state per frame
    if ACTION_CONVENTION == "next_frame":
        return state[:-1], state[1:]          # action[t] = state[t+1]
    raise ValueError(f"Unknown ACTION_CONVENTION: {ACTION_CONVENTION!r}")


def expand_subtasks(intervals: list[dict], n_frames: int) -> list[str]:
    """Expand subtask intervals → one subtask string per timestep (length n_frames).

    Subtasks are mandatory, so there is NO external fallback: every frame takes the
    subtask of its covering interval.  Any uncovered frame is filled purely from the
    provided intervals — internal/trailing gaps forward-fill the previous subtask, and
    a leading gap (before the first interval) back-fills the first subtask.
    """
    out: list[str | None] = [None] * n_frames
    for iv in sorted(intervals, key=lambda d: d.get("start_frame", 0)):
        name = iv.get("subtask", "")
        s = int(iv.get("start_frame", 0))
        e = int(iv.get("end_frame", s))
        for i in range(max(0, s), min(n_frames, e)):
            out[i] = name
    # forward-fill internal/trailing gaps
    prev = None
    for i in range(n_frames):
        if out[i] is None:
            out[i] = prev
        else:
            prev = out[i]
    # back-fill any leading gap from the first assigned subtask
    first = next((v for v in out if v is not None), None)
    return [v if v is not None else first for v in out]


def attach_subtask_column(dataset_root: Path, local_ep_idx: int, subtasks: list[str]) -> None:
    """Add the per-timestep subtask string column to one saved episode parquet."""
    pf = dataset_root / "data" / "chunk-000" / f"episode_{local_ep_idx:06d}.parquet"
    if not pf.exists():
        raise FileNotFoundError(f"Expected episode parquet not found: {pf}")
    df = pd.read_parquet(pf)
    if len(df) != len(subtasks):
        raise ValueError(f"Subtask length {len(subtasks)} != parquet rows {len(df)} for {pf.name}")
    if "frame_index" in df.columns:
        df[SUBTASK_COLUMN] = [subtasks[int(fi)] for fi in df["frame_index"].tolist()]
    else:
        df[SUBTASK_COLUMN] = subtasks
    df.to_parquet(pf, index=False)


def create_empty_dataset(repo_id: str, image_shape, cfg: DatasetConfig = DEFAULT_CONFIG) -> LeRobotDataset:
    features: dict = {
        "observation.state": {"dtype": "float32", "shape": (len(MOTORS),), "names": [MOTORS]},
        "action":            {"dtype": "float32", "shape": (len(MOTORS),), "names": [MOTORS]},
    }
    mode = "video" if cfg.use_videos else "image"
    for cam in CAMERA_MAP.values():
        features[f"observation.images.{cam}"] = {
            "dtype": mode, "shape": image_shape, "names": ["channels", "height", "width"],
        }
    dest = TRAINING_DATA_ROOT / repo_id
    if dest.exists():
        print(f"Removing existing dataset at {dest}")
        shutil.rmtree(dest)
    return LeRobotDataset.create(
        repo_id=repo_id, root=dest, fps=FPS, robot_type=ROBOT_TYPE, features=features,
        use_videos=cfg.use_videos, tolerance_s=cfg.tolerance_s,
        image_writer_processes=cfg.image_writer_processes,
        image_writer_threads=cfg.image_writer_threads, video_backend=cfg.video_backend,
    )


def convert_task(task_name: str, repo_id: str, num_episodes: int | None = EPISODES_PER_TASK) -> None:
    raw_subset_dir = RAW_DATA_ROOT / task_name
    episodes = list_episodes(raw_subset_dir)
    if not episodes:
        raise RuntimeError(f"No episodes found for subset {task_name!r} under {raw_subset_dir}")
    if num_episodes is not None:
        episodes = episodes[:num_episodes]

    # Probe image shape from the first episode.
    _, _, probe_images, _ = load_episode(episodes[0])
    h, w = next(iter(probe_images.values())).shape[1:3]
    image_shape = (3, h, w)
    print(f"Subset '{task_name}' → repo '{repo_id}'  | episodes={len(episodes)} | image={image_shape}")

    if USE_VIDEOS:
        _force_video_codec(VIDEO_CODEC)
    dataset = create_empty_dataset(repo_id, image_shape)

    for local_ep_idx, episode in enumerate(tqdm.tqdm(episodes, desc="Converting episodes")):
        state, action, images, n_frames = load_episode(episode)
        state, action = _apply_convention(np.asarray(state, np.float32), np.asarray(action, np.float32))
        n_frames = state.shape[0]
        state_t, action_t = torch.from_numpy(state), torch.from_numpy(action)

        instruction = load_instruction(raw_subset_dir, episode, local_ep_idx)

        # Subtasks are MANDATORY for this dataset — abort if an episode has none.
        intervals = load_subtask_intervals(raw_subset_dir, episode, local_ep_idx)
        if not intervals:
            raise ValueError(
                f"Subtask intervals missing/empty for subset {task_name!r} episode "
                f"{local_ep_idx} (raw item: {episode!r}). Subtasks are required."
            )
        subtasks = expand_subtasks(intervals, n_frames)

        for i in range(n_frames):
            frame: dict = {"observation.state": state_t[i], "action": action_t[i], "task": instruction}
            for cam, arr in images.items():
                frame[f"observation.images.{cam}"] = arr[i]
            dataset.add_frame(frame)
        dataset.save_episode()
        attach_subtask_column(dataset.root, local_ep_idx, subtasks)

    print(f"Saved → {TRAINING_DATA_ROOT / repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1 (template): your raw data → LeRobot dataset")
    parser.add_argument("task_name", help="Raw subset identifier under RAW_DATA_ROOT")
    parser.add_argument("repo_id", help="LeRobot repo id (output folder name)")
    parser.add_argument("--num-episodes", type=int, default=EPISODES_PER_TASK)
    args = parser.parse_args()
    num = None if (args.num_episodes is not None and args.num_episodes < 0) else args.num_episodes
    convert_task(args.task_name, args.repo_id, num_episodes=num)


if __name__ == "__main__":
    main()
