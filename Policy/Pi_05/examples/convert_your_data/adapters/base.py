"""Adapter interface — the only thing that changes per source format.

An adapter turns YOUR raw storage into a stream of EpisodeData.  The generic
writer (step1_convert_to_lerobot.py) consumes that stream and produces a LeRobot
dataset; it never needs to know your format.

To support a new format, implement three methods (see custom_template.py):
    list_episodes(raw_task_name) -> list of episode handles
    load_episode(raw_task_name, handle) -> EpisodeData
    (optionally) probe_image_shape(...)

State/action are returned as read; the action convention (same_frame /
next_frame) is applied centrally by the writer, not the adapter.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from config_schema import DatasetConfig


@dataclasses.dataclass
class EpisodeData:
    state: np.ndarray                 # (T, state_dim) float32
    action: np.ndarray                # (T, action_dim) float32   (ignored if convention == next_frame)
    images: dict[str, np.ndarray]     # {lerobot_cam_name: (T, H, W, 3) uint8}
    instruction: str


class Adapter:
    """Base class. Subclasses must implement list_episodes and load_episode."""

    name = "base"

    def __init__(self, cfg: DatasetConfig):
        self.cfg = cfg

    # Same for every format: the (raw_name, repo_id) pairs come from the config.
    def list_tasks(self) -> list[tuple[str, str]]:
        return [(t[0], t[1]) for t in self.cfg.tasks]

    def list_episodes(self, raw_task_name: str) -> list[Any]:
        """Return an ordered list of opaque per-episode handles for one task."""
        raise NotImplementedError

    def load_episode(self, raw_task_name: str, handle: Any) -> EpisodeData:
        """Load one episode into an EpisodeData."""
        raise NotImplementedError

    def probe_image_shape(self, raw_task_name: str, handle: Any) -> tuple[int, int, int]:
        """Default: load the episode and read the first frame of the first camera."""
        ep = self.load_episode(raw_task_name, handle)
        first_cam = self.cfg.cameras[0].lerobot_name
        frame = ep.images[first_cam][0]
        h, w = frame.shape[:2]
        return (3, h, w)
