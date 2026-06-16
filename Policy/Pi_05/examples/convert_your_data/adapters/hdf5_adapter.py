"""HDF5 adapter — fully working, config-driven.

Covers RoboTwin, ALOHA, and most custom per-episode HDF5 datasets.  Everything
is driven by the config:
  - state_keys / action_keys : HDF5 dataset paths, concatenated along axis 1
                               (a 1-D (T,) key such as a gripper becomes (T,1)).
  - cameras[].source_key      : HDF5 dataset path of the RGB stream.
  - cameras[].encoded         : True → per-frame JPEG/PNG bytes (decoded here);
                                False → already a (T,H,W,3) uint8 array.

Task layout: <data_root>/<raw_task_name>/<episode_glob> (default data/episode*.hdf5).
Instructions: see _resolve_instruction (per-episode json / fixed / task name / hdf5 field).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np

from adapters.base import Adapter, EpisodeData


def _episode_index(path: Path) -> int:
    m = re.search(r"(\d+)", path.stem)
    return int(m.group(1)) if m else -1


def _stack_keys(f: h5py.File, keys: list[str]) -> np.ndarray:
    """Concatenate one or more HDF5 datasets along the feature axis → (T, D)."""
    parts = []
    for k in keys:
        arr = np.asarray(f[k][()])
        if arr.ndim == 1:
            arr = arr[:, None]
        parts.append(arr.astype(np.float32))
    return np.concatenate(parts, axis=1)


def _decode_rgb(raw_stream: np.ndarray, encoded: bool) -> np.ndarray:
    """Return (T, H, W, 3) uint8 from an HDF5 RGB stream."""
    if not encoded:
        return np.asarray(raw_stream)
    decoded = []
    for raw in raw_stream:
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("JPEG/PNG decode failed for a frame")
        decoded.append(img)
    return np.asarray(decoded)


class Hdf5Adapter(Adapter):
    name = "hdf5"

    def _task_dir(self, raw_task_name: str) -> Path:
        return Path(self.cfg.data_root) / raw_task_name

    def list_episodes(self, raw_task_name: str) -> list[Path]:
        task_dir = self._task_dir(raw_task_name)
        files = sorted(task_dir.glob(self.cfg.episode_glob), key=_episode_index)
        if not files:
            raise RuntimeError(
                f"No episodes matched {task_dir / self.cfg.episode_glob}. "
                "Check data_root / episode_glob in the config."
            )
        if self.cfg.episodes_per_task is not None:
            files = files[: self.cfg.episodes_per_task]
        return files

    def load_episode(self, raw_task_name: str, handle: Path) -> EpisodeData:
        with h5py.File(handle, "r") as f:
            state = _stack_keys(f, self.cfg.state_keys)
            action = (_stack_keys(f, self.cfg.action_keys)
                      if self.cfg.action_keys else state.copy())
            images: dict[str, np.ndarray] = {}
            for cam in self.cfg.cameras:
                images[cam.lerobot_name] = _decode_rgb(f[cam.source_key][()], cam.encoded)
            field_instr = None
            if self.cfg.instruction_mode == "field":
                field_instr = f[self.cfg.instruction_field][()]

        instruction = self._resolve_instruction(raw_task_name, handle, field_instr)
        return EpisodeData(state=state, action=action, images=images, instruction=instruction)

    def probe_image_shape(self, raw_task_name: str, handle: Path) -> tuple[int, int, int]:
        cam = self.cfg.cameras[0]
        with h5py.File(handle, "r") as f:
            stream = f[cam.source_key]
            first = stream[0]
            if cam.encoded:
                img = cv2.imdecode(np.frombuffer(first, np.uint8), cv2.IMREAD_COLOR)
            else:
                img = np.asarray(first)
        h, w = img.shape[:2]
        return (3, h, w)

    # ── instructions ──────────────────────────────────────────────────────────
    def _resolve_instruction(self, raw_task_name: str, handle: Path, field_instr: Any) -> str:
        cfg = self.cfg
        fallback = raw_task_name.replace("_", " ")

        if cfg.instruction_mode == "fixed":
            return cfg.instruction_fixed or fallback

        if cfg.instruction_mode == "task_name":
            return fallback

        if cfg.instruction_mode == "field":
            if isinstance(field_instr, (bytes, np.bytes_)):
                return field_instr.decode("utf-8")
            if isinstance(field_instr, np.ndarray) and field_instr.size:
                v = field_instr.reshape(-1)[0]
                return v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v)
            return str(field_instr) if field_instr is not None else fallback

        # per_episode_json — robust to the common "little difference" variants.
        idx = _episode_index(handle)
        json_path = self._task_dir(raw_task_name) / (cfg.instruction_path or "instruction.json")
        if json_path.exists():
            data = json.loads(json_path.read_text())
            instr = data.get("instructions", data)
            if isinstance(instr, dict):
                template = cfg.instruction_key_template or "episode_{idx}"
                for key in (template.format(idx=idx), f"episode_{idx}", f"episode{idx}", str(idx)):
                    if key in instr and instr[key]:
                        return instr[key]
            elif isinstance(instr, list) and instr:
                return instr[0]
            elif isinstance(instr, str) and instr:
                return instr
        return fallback
