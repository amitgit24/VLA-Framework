"""LIBERO — use the existing dedicated pipeline, not this generic one.

The repo already ships a complete, tested LIBERO → LeRobot pipeline. There is no
reason to reimplement it here, so this adapter intentionally redirects you:

  examples/pipeline_libero/                 ← full pipeline (step1 convert → step2 norm → step3 validate)
    step1_convert_to_lerobot.py
    step2_compute_norm_stats.py
    step3_validate_dataset.py
    pipeline_config.py                       ← edit paths / task list here
  examples/libero/convert_libero_data_to_lerobot.py   ← the underlying single-shot converter

How to use it:
  cd examples/pipeline_libero
  # edit pipeline_config.py (data paths, repo_id, tasks), then:
  bash run_pipeline.sh
"""

from __future__ import annotations

from typing import Any

from adapters.base import Adapter, EpisodeData

REDIRECT = (
    "LIBERO has a dedicated pipeline — use it instead of convert_your_data:\n"
    "  examples/pipeline_libero/        (step1 convert → step2 norm stats → step3 validate)\n"
    "  examples/libero/convert_libero_data_to_lerobot.py  (underlying converter)\n"
    "Edit examples/pipeline_libero/pipeline_config.py, then: bash run_pipeline.sh"
)


class LiberoAdapter(Adapter):
    name = "libero"

    def list_episodes(self, raw_task_name: str) -> list[Any]:
        raise SystemExit(REDIRECT)

    def load_episode(self, raw_task_name: str, handle: Any) -> EpisodeData:
        raise SystemExit(REDIRECT)
