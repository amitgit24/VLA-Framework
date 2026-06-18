"""
Joint / Frozen-VLM Training — Named Config Registry
====================================================
Owns all configuration for src/train.py.

Two sub-modes exist inside train.py — both use this config file:
  --freeze_vlm = True   Action Expert trained alone, VLM backbone frozen.
  --freeze_vlm = False  VLM and Action Expert trained jointly.

Usage
-----
    accelerate launch --num_processes=2 scripts/run_action_training.py --config-name joint_frozen_robotwin
    accelerate launch --num_processes=2 scripts/run_action_training.py --config-name joint_frozen_robotwin \
        --override max_steps=1000 use_wandb=False

Adding a new experiment
-----------------------
1. Copy an existing CONFIGS entry, give it a unique name.
2. Change only the fields that differ.
3. Run with:  scripts/run_action_training.py --config-name <your_name>
"""

import dataclasses
import difflib
import os
import sys
from typing import Optional

# ---------------------------------------------------------------------------
# Paths — resolved from environment variables via paths.py
# ---------------------------------------------------------------------------

# Ensure project root is importable even when this file is loaded via importlib.
_CFG_DIR     = os.path.dirname(os.path.abspath(__file__))   # src/configs/
_PROJECT_DIR = os.path.dirname(os.path.dirname(_CFG_DIR))   # project root
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

import paths as _paths

# Robotwin dataset directory (subdirectory of QWEN_ACTION_DATA).
# LeRobot-format dataset produced by data_conversion/robotwin_data_lerobot
# (set QWEN_ACTION_DATA to .../Dataset/converted_data/Training_data).
_DATASET_ROBOTWIN = os.path.join(_paths.ACTION_DATA, "Dataset_Robotwin_Subtask") if _paths.ACTION_DATA else ""

# Starting checkpoint — output of QWEN pretraining (step 30000)
_MODEL_CKPT = os.path.join(_paths.OUTPUT_BASE,
                           "QWEN_pretraining_checkpoint", "checkpoint-30000")

_OUTPUT_BASE = _paths.OUTPUT_BASE


# ---------------------------------------------------------------------------
# Config dataclass — every field maps 1-to-1 to a src/train.py argparse arg
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class JointTrainConfig:
    name: str

    # Paths
    data_path: str = _DATASET_ROBOTWIN
    model_path: str = _MODEL_CKPT
    output_dir: str = f"{_OUTPUT_BASE}/qwen_joint"
    resume_from_checkpoint: Optional[str] = None

    # Core training
    batch_size: int = 8
    gradient_accumulation_steps: int = 8
    workers: int = 20
    frames_per_episode: int = 1
    max_seq_length: int = 2048
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 600
    max_steps: int = 30_000
    max_grad_norm: float = 1.0
    seed: int = 42

    # Episode range filter (None = all episodes)
    start_episode: Optional[int] = None
    end_episode: Optional[int] = None

    # VLM freeze control
    # True  = only Action Expert + KVMixedTransform trained (VLM frozen)
    # False = VLM trained jointly with expert (KI stop-grad not applied here)
    freeze_vlm: bool = True

    # Action Expert architecture
    num_expert_layers: Optional[int] = 28

    # Flow-matching time sampler — Beta(alpha, beta)  (pi0 recipe: 1.5, 1.0)
    time_beta_alpha: float = 1.5
    time_beta_beta: float = 1.0

    # Instruction / state dropout (A6 ablation — 0.0 = off, original behaviour)
    instruction_dropout_rate: float = 0.0
    subtask_dropout_rate: float = 0.0
    state_dropout_rate: float = 0.0

    # Validation
    eval_steps: int = 500
    val_split_ratio: float = 0.0
    val_buffer_size: int = 50
    buffer_size: int = 100

    # Loss weight for action expert
    action_loss_weight: float = 1.0

    # Boolean flags
    bf16: bool = True
    use_flash_attention: bool = True
    use_linear_patch: bool = True
    gradient_checkpointing: bool = False
    use_gaussian_noise: bool = True
    use_wandb: bool = False
    use_fast_conv3d: bool = False    # deprecated, always False
    rebuild_lr_schedule: bool = False

    # Logging / checkpointing
    wandb_name: Optional[str] = None
    wandb_run_id: Optional[str] = None
    log_freq: int = 1
    save_steps: int = 500
    description: str = ""


# ---------------------------------------------------------------------------
# Named config registry
# ---------------------------------------------------------------------------

CONFIGS: dict[str, JointTrainConfig] = {

    # ── Frozen VLM — only train Action Expert (recommended starting point) ─
    "joint_frozen_robotwin": JointTrainConfig(
        name="joint_frozen_robotwin",
        output_dir=f"{_OUTPUT_BASE}/qwen_action_expert_frozen_vlm",
        freeze_vlm=True,
        use_wandb=True,
        wandb_name="joint_frozen_robotwin",
        description="Action Expert only, frozen VLM backbone",
    ),

    # ── Frozen VLM on episode subset (4500–4999) ─────────────────────────
    "joint_frozen_robotwin_subset": JointTrainConfig(
        name="joint_frozen_robotwin_subset",
        output_dir=f"{_OUTPUT_BASE}/qwen_action_expert_frozen_vlm_subset",
        freeze_vlm=True,
        start_episode=4500,
        end_episode=4999,
        max_steps=10_000,
        use_wandb=True,
        wandb_name="joint_frozen_subset",
    ),

    # ── Resume from an existing checkpoint ───────────────────────────────
    "joint_frozen_robotwin_resume": JointTrainConfig(
        name="joint_frozen_robotwin_resume",
        output_dir=f"{_OUTPUT_BASE}/qwen_action_expert_frozen_vlm",
        freeze_vlm=True,
        resume_from_checkpoint=f"{_OUTPUT_BASE}/qwen_action_expert_frozen_vlm/checkpoint-REPLACE_WITH_STEP",
        use_wandb=True,
        wandb_name="joint_frozen_robotwin",
    ),

    # ── Full joint training — VLM + Expert trained together ──────────────
    "joint_full_robotwin": JointTrainConfig(
        name="joint_full_robotwin",
        output_dir=f"{_OUTPUT_BASE}/qwen_action_expert_joint",
        freeze_vlm=False,
        gradient_checkpointing=True,   # needed when VLM is trainable
        batch_size=4,
        gradient_accumulation_steps=16,
        learning_rate=1e-4,
        use_wandb=True,
        wandb_name="joint_full_robotwin",
    ),

    # ── Debug run ─────────────────────────────────────────────────────────
    "joint_debug": JointTrainConfig(
        name="joint_debug",
        output_dir=f"{_OUTPUT_BASE}/qwen_joint_debug",
        freeze_vlm=True,
        max_steps=10,
        batch_size=1,
        gradient_accumulation_steps=1,
        workers=2,
        buffer_size=10,
        val_split_ratio=0.0,
        save_steps=5,
        use_wandb=False,
    ),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_config(name: str) -> JointTrainConfig:
    if name not in CONFIGS:
        close = difflib.get_close_matches(name, CONFIGS.keys(), n=3, cutoff=0.0)
        suggestion = f"  Did you mean one of: {close}" if close else ""
        raise ValueError(
            f"Joint config '{name}' not found.{suggestion}\n"
            f"Available configs: {sorted(CONFIGS.keys())}"
        )
    return CONFIGS[name]


def list_configs() -> list[str]:
    return sorted(CONFIGS.keys())
