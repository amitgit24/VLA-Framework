"""Custom adapter TEMPLATE — copy this for any format the built-ins don't cover.

You only implement how to (1) enumerate episodes for a task and (2) load one
episode into an EpisodeData.  The rest of the pipeline (LeRobot writing, norm
stats, merge, validate) is already done and format-agnostic.

Steps:
  1. Copy this file, e.g. adapters/myformat_adapter.py, rename the class.
  2. Register it in adapters/__init__.py:  ADAPTERS["myformat"] = MyFormatAdapter
  3. Set source_format = "myformat" in your config (or just edit "custom" here).

Contract (see adapters/base.py):
  list_episodes(raw_task_name) -> list of handles (paths, ids, anything)
  load_episode(raw_task_name, handle) -> EpisodeData(
        state   : np.ndarray (T, state_dim) float32
        action  : np.ndarray (T, action_dim) float32   # ignored if action_convention == "next_frame"
        images  : {cam.lerobot_name: np.ndarray (T, H, W, 3) uint8}  # for every cam in cfg.cameras
        instruction : str
  )

Notes:
  - Return frames in time order; all arrays must share the same T.
  - Images must be uint8 H×W×3 (decode any compression here).
  - The action convention is applied centrally — just return state and action as-is.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from adapters.base import Adapter, EpisodeData


class CustomAdapter(Adapter):
    name = "custom"

    def list_episodes(self, raw_task_name: str) -> list[Any]:
        # EXAMPLE: one file per episode under <data_root>/<task>/
        task_dir = Path(self.cfg.data_root) / raw_task_name
        episodes = sorted(task_dir.glob(self.cfg.episode_glob))
        if self.cfg.episodes_per_task is not None:
            episodes = episodes[: self.cfg.episodes_per_task]
        if not episodes:
            raise RuntimeError(
                f"CustomAdapter found no episodes in {task_dir} matching "
                f"{self.cfg.episode_glob!r}. Implement list_episodes for your layout."
            )
        return episodes

    def load_episode(self, raw_task_name: str, handle: Any) -> EpisodeData:
        raise NotImplementedError(
            "Implement load_episode for your format. Return EpisodeData with\n"
            "state (T,Dstate), action (T,Daction), images {cam: (T,H,W,3) uint8}, instruction str.\n"
            "See the contract in adapters/custom_template.py and an example in adapters/hdf5_adapter.py."
        )

        # Sketch of what a real implementation looks like:
        # raw = load_your_file(handle)
        # state  = np.asarray(raw["state"],  dtype=np.float32)   # (T, Dstate)
        # action = np.asarray(raw["action"], dtype=np.float32)   # (T, Daction)
        # images = {cam.lerobot_name: decode(raw[cam.source_key]) for cam in self.cfg.cameras}
        # instruction = raw.get("language", raw_task_name.replace("_", " "))
        # return EpisodeData(state=state, action=action, images=images, instruction=instruction)
