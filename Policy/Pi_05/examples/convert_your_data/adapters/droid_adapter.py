"""DROID — use the existing DROID support, not this generic converter.

DROID ships as RLDS/TFDS, and openpi trains on it **directly from RLDS** — there
is no "convert to LeRobot" step for DROID. So this adapter redirects you to the
built-in path instead of duplicating it:

  examples/droid/                              ← DROID runtime / serving example + README
  src/openpi/training/droid_rlds_dataset.py    ← the RLDS data loader used during training
  (training configs select it via `rlds_data_dir` in src/openpi/training/config.py)

How to use it:
  - Point your TrainConfig at the RLDS data dir (rlds_data_dir=...) — see the DROID
    entries in src/openpi/training/config.py. No conversion to LeRobot is required.
  - If you specifically need DROID episodes as a LeRobot dataset, implement a custom
    adapter (copy adapters/custom_template.py) that reads RLDS via tensorflow_datasets
    and mirrors droid_rlds_dataset.py.
"""

from __future__ import annotations

from typing import Any

from adapters.base import Adapter, EpisodeData

REDIRECT = (
    "DROID is handled directly via RLDS — no LeRobot conversion needed:\n"
    "  src/openpi/training/droid_rlds_dataset.py   (RLDS loader used in training)\n"
    "  examples/droid/                              (DROID example + README)\n"
    "Set rlds_data_dir in your TrainConfig (see DROID configs in src/openpi/training/config.py).\n"
    "If you truly need DROID as a LeRobot dataset, write a custom adapter from adapters/custom_template.py."
)


class DroidAdapter(Adapter):
    name = "droid"

    def list_episodes(self, raw_task_name: str) -> list[Any]:
        raise SystemExit(REDIRECT)

    def load_episode(self, raw_task_name: str, handle: Any) -> EpisodeData:
        raise SystemExit(REDIRECT)
