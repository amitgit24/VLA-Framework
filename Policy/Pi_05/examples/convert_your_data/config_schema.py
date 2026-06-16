"""Config schema for the generic "convert your data → LeRobot" pipeline.

The setup wizard (0_setup_wizard.py) writes a JSON config that validates against
DatasetConfig.  Every step script loads it with `DatasetConfig.load(path)`.

This is the single contract between "how your data is stored" (adapters read it)
and "how LeRobot needs it" (the writer produces it).  Nothing else needs editing
per-dataset — only this config.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

SUPPORTED_FORMATS = ("hdf5", "droid", "libero", "custom")
ACTION_CONVENTIONS = ("same_frame", "next_frame")
INSTRUCTION_MODES = ("per_episode_json", "fixed", "task_name", "field")
OUTPUT_MODES = ("combined", "individual")


@dataclasses.dataclass
class CameraSpec:
    source_key: str        # adapter-specific handle for the camera stream
    lerobot_name: str      # column suffix → observation.images.<lerobot_name>
    encoded: bool = True   # True: JPEG/PNG bytes per frame; False: raw uint8 array

    @staticmethod
    def from_dict(d: dict) -> "CameraSpec":
        return CameraSpec(source_key=d["source_key"], lerobot_name=d["lerobot_name"],
                          encoded=bool(d.get("encoded", True)))


@dataclasses.dataclass
class DatasetConfig:
    # ── Source ───────────────────────────────────────────────────────────────
    source_format: str                 # one of SUPPORTED_FORMATS
    data_root: str                     # root path (or RLDS builder dir) of raw data
    episode_glob: str = "data/episode*.hdf5"   # how to find episodes inside a task dir (hdf5/libero)

    # ── State / action ───────────────────────────────────────────────────────
    # One or more source keys concatenated along the feature axis → state vector.
    # A 1-D (T,) key becomes (T,1).  E.g. RoboTwin joint: ["/joint_action/vector"];
    # RoboTwin endpose: ["/endpose/left_endpose","/endpose/left_gripper",...].
    state_keys: list[str] = dataclasses.field(default_factory=list)
    action_keys: list[str] = dataclasses.field(default_factory=list)
    state_dim: int = 0
    action_dim: int = 0
    action_convention: str = "next_frame"   # "next_frame" derives action from state[t+1]

    # ── Images ───────────────────────────────────────────────────────────────
    cameras: list[CameraSpec] = dataclasses.field(default_factory=list)
    image_shape: list[int] | None = None     # [C,H,W]; None → auto-probe from first frame

    # ── Instructions ─────────────────────────────────────────────────────────
    instruction_mode: str = "per_episode_json"
    instruction_path: str | None = "instruction.json"   # relative to task dir
    instruction_key_template: str | None = "episode_{idx}"
    instruction_field: str | None = None                # data key if mode == "field"
    instruction_fixed: str | None = None                # literal string if mode == "fixed"

    # ── Tasks / output ───────────────────────────────────────────────────────
    # Each entry: [raw_task_name, lerobot_repo_id].
    tasks: list[list[str]] = dataclasses.field(default_factory=list)
    output_mode: str = "combined"            # "combined" → merge; "individual" → keep separate
    merged_repo_id: str = "my_dataset"

    # ── Dataset settings ───────────────────────────────────────────────────────
    fps: int = 25
    robot_type: str = "unknown"
    motor_names: list[str] | None = None     # len must equal state_dim; auto-generated if None
    episodes_per_task: int | None = None     # cap per task; None → all
    val_per_task: int = 0                    # last N episodes per task → val split
    norm_stats_config_name: str = "my_train_config"   # MUST equal your TrainConfig.name

    # ── Derived / helpers ──────────────────────────────────────────────────────
    def motors(self) -> list[str]:
        if self.motor_names:
            return self.motor_names
        return [f"motor_{i}" for i in range(self.state_dim)]

    def validate(self) -> None:
        errs = []
        if self.source_format not in SUPPORTED_FORMATS:
            errs.append(f"source_format must be one of {SUPPORTED_FORMATS}")
        if self.action_convention not in ACTION_CONVENTIONS:
            errs.append(f"action_convention must be one of {ACTION_CONVENTIONS}")
        if self.instruction_mode not in INSTRUCTION_MODES:
            errs.append(f"instruction_mode must be one of {INSTRUCTION_MODES}")
        if self.output_mode not in OUTPUT_MODES:
            errs.append(f"output_mode must be one of {OUTPUT_MODES}")
        if not self.state_keys:
            errs.append("state_keys must be non-empty")
        if self.state_dim <= 0:
            errs.append("state_dim must be > 0")
        if self.action_convention == "same_frame" and not self.action_keys:
            errs.append("action_keys must be set when action_convention == 'same_frame'")
        if not self.cameras:
            errs.append("at least one camera is required")
        if not self.tasks:
            errs.append("tasks must be non-empty")
        if self.motor_names is not None and len(self.motor_names) != self.state_dim:
            errs.append(f"motor_names length ({len(self.motor_names)}) != state_dim ({self.state_dim})")
        if self.instruction_mode == "fixed" and not self.instruction_fixed:
            errs.append("instruction_fixed required when instruction_mode == 'fixed'")
        if self.instruction_mode == "field" and not self.instruction_field:
            errs.append("instruction_field required when instruction_mode == 'field'")
        if errs:
            raise ValueError("Invalid config:\n  - " + "\n  - ".join(errs))

    # ── (de)serialization ──────────────────────────────────────────────────────
    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        return d

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @staticmethod
    def load(path: str | Path) -> "DatasetConfig":
        d = json.loads(Path(path).read_text())
        d["cameras"] = [CameraSpec.from_dict(c) for c in d.get("cameras", [])]
        cfg = DatasetConfig(**d)
        cfg.validate()
        return cfg
