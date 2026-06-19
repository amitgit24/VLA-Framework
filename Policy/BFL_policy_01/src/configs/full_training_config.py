"""
KI (Knowledge Insulation) Joint Training — Named Config Registry
================================================================
Owns all configuration for src/train_full_training.py.

Usage
-----
    # From Python
    from configs.full_training_config import get_config
    config = get_config("ki_robotwin_full")

    # Via entry point (recommended)
    accelerate launch --num_processes=2 scripts/run_full_training.py --config-name ki_robotwin_full
    accelerate launch --num_processes=2 scripts/run_full_training.py --config-name ki_robotwin_full \
        --override max_steps=5000 use_wandb=False

Adding a new experiment
-----------------------
1. Copy an existing CONFIGS entry, give it a unique name.
2. Change only the fields that differ from the base.
3. Run with:  scripts/run_full_training.py --config-name <your_name>
That is all — no other files need changing.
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

# Action-expert dataset root (subdirs: Robotwin/, Cobot_magic_dataset/, ...)
_DATASET_ROOT = _paths.ACTION_DATA

# Starting checkpoint — output of QWEN pretraining (step 30000)
_MODEL_CKPT = os.path.join(_paths.OUTPUT_BASE,
                           "QWEN_pretraining_checkpoint", "checkpoint-30000")

_OUTPUT_BASE = _paths.OUTPUT_BASE

# Norm-stats paths (inside dataset root)
_ROBOTWIN_CHOL       = os.path.join(_DATASET_ROOT, "Dataset_Robotwin_Subtask", "norm_stats_delta",
                                    "action_correlation_cholesky.npy") if _DATASET_ROOT else ""
_ROBOTWIN_CHOL_SHORT = os.path.join(_DATASET_ROOT, "Dataset_Robotwin_Subtask", "norm_stats_delta_shortrun",
                                    "action_correlation_cholesky.npy") if _DATASET_ROOT else ""


# ---------------------------------------------------------------------------
# Config dataclass — every field maps 1-to-1 to a train_full_training.py argparse arg
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class KITrainConfig:
    name: str

    # Paths
    model_path: str = _MODEL_CKPT
    subtask_data_root: str = _DATASET_ROOT
    web_data_root: str = ""
    output_dir: str = f"{_OUTPUT_BASE}/qwen_ki_joint"
    resume_from_checkpoint: Optional[str] = None

    # Dataset mix weights (sum normalised internally by full_training_dataset.py)
    subtask_weight: float = 1.0
    web_weight: float = 0.0

    # Optional per-folder weight overrides  "Name=w,Name2=w2"
    subtask_child_weights: str = "Dataset_Robotwin_Subtask=1.0"
    web_child_weights: str = ""

    # Episode range filter (None = all episodes)
    start_episode: Optional[int] = None
    end_episode: Optional[int] = None

    # Loss weights
    text_loss_weight: float = 1.0
    action_loss_weight: float = 10.0
    num_fm_samples: int = 1

    # Learning rates — 3 independent param groups
    lr_action: float = 1e-4
    lr_vision: float = 1e-5
    lr_vlm: float = 1e-5
    weight_decay: float = 0.01
    warmup_steps: int = 3000
    max_steps: int = 200_000
    max_grad_norm: float = 1.0

    # Batch / data loading
    batch_size: int = 4
    gradient_accumulation_steps: int = 16
    workers: int = 12
    max_seq_length: int = 2048
    buffer_size: int = 300
    val_split_ratio: float = 0.10
    val_steps: int = 500
    val_batches: int = 600

    # Action-expert architecture
    action_dim: int = 14
    chunk_size: int = 30
    num_expert_layers: Optional[int] = 28

    # Per-embodiment Cholesky correlated noise
    # Order in CHOLESKY_PATHS defines embodiment id (first key = id 0).
    # EMBODIMENT_ID_MAP must assign the same ids.
    embodiment_id_map: str = "Dataset_Robotwin_Subtask=0"
    embodiment_cholesky_paths: str = f"Dataset_Robotwin_Subtask={_ROBOTWIN_CHOL}"
    cholesky_shrink_beta: float = 0.5

    # Norm-stats subdirectory inside each dataset root
    # "norm_stats_delta" = full training stats
    # "norm_stats_delta_shortrun" = subset-episode stats (short-run experiments)
    norm_stats_subdir: str = "norm_stats_delta"

    # Boolean flags (False = flag absent, True = flag present)
    bf16: bool = True
    use_flash_attention: bool = True
    use_linear_patch: bool = True
    use_image_augmentation: bool = False
    use_wandb: bool = False

    # Logging / checkpointing
    wandb_name: Optional[str] = None
    seed: int = 42
    log_freq: int = 1
    print_freq: int = 1
    save_steps: int = 500
    profile_steps: int = 0


# ---------------------------------------------------------------------------
# Named config registry
# ---------------------------------------------------------------------------

CONFIGS: dict[str, KITrainConfig] = {

    # ── Full RoboTwin training (production run) ──────────────────────────
    "ki_robotwin_full": KITrainConfig(
        name="ki_robotwin_full",
        output_dir=f"{_OUTPUT_BASE}/qwen_ki_joint__robotwin_full",
        subtask_child_weights="Dataset_Robotwin_Subtask=1.0",
        embodiment_id_map="Dataset_Robotwin_Subtask=0",
        embodiment_cholesky_paths=f"Dataset_Robotwin_Subtask={_ROBOTWIN_CHOL}",
        use_wandb=True,
        wandb_name="ki_robotwin_full",
    ),

    # ── Resume from an existing checkpoint (update path before use) ──────
    "ki_robotwin_full_resume": KITrainConfig(
        name="ki_robotwin_full_resume",
        output_dir=f"{_OUTPUT_BASE}/qwen_ki_joint__robotwin_full",
        subtask_child_weights="Dataset_Robotwin_Subtask=1.0",
        embodiment_id_map="Dataset_Robotwin_Subtask=0",
        embodiment_cholesky_paths=f"Dataset_Robotwin_Subtask={_ROBOTWIN_CHOL}",
        resume_from_checkpoint=f"{_OUTPUT_BASE}/qwen_ki_joint__robotwin_full/checkpoint-REPLACE_WITH_STEP",
        use_wandb=True,
        wandb_name="ki_robotwin_full",
    ),

    # ── Short-run experiment (episodes 4500–4999, subset stats) ─────────
    "ki_robotwin_shortrun": KITrainConfig(
        name="ki_robotwin_shortrun",
        output_dir=f"{_OUTPUT_BASE}/qwen_ki_joint__robotwin_shortrun",
        subtask_child_weights="Dataset_Robotwin_Subtask=1.0",
        start_episode=4500,
        end_episode=4999,
        max_steps=20_000,
        warmup_steps=600,
        batch_size=4,
        gradient_accumulation_steps=16,
        norm_stats_subdir="norm_stats_delta_shortrun",
        embodiment_id_map="Dataset_Robotwin_Subtask=0",
        embodiment_cholesky_paths=f"Dataset_Robotwin_Subtask={_ROBOTWIN_CHOL_SHORT}",
        cholesky_shrink_beta=0.3,
        use_wandb=True,
        wandb_name="ki_robotwin_shortrun",
    ),

    # ── Debug run — 10 steps, no wandb, tiny batch ───────────────────────
    "ki_debug": KITrainConfig(
        name="ki_debug",
        output_dir=f"{_OUTPUT_BASE}/qwen_ki_debug",
        subtask_child_weights="Dataset_Robotwin_Subtask=1.0",
        embodiment_id_map="Dataset_Robotwin_Subtask=0",
        embodiment_cholesky_paths=f"Dataset_Robotwin_Subtask={_ROBOTWIN_CHOL}",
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

def get_config(name: str) -> KITrainConfig:
    """Return a config by name, with a helpful error if not found."""
    if name not in CONFIGS:
        close = difflib.get_close_matches(name, CONFIGS.keys(), n=3, cutoff=0.0)
        suggestion = f"  Did you mean one of: {close}" if close else ""
        raise ValueError(
            f"KI config '{name}' not found.{suggestion}\n"
            f"Available configs: {sorted(CONFIGS.keys())}"
        )
    return CONFIGS[name]


def list_configs() -> list[str]:
    return sorted(CONFIGS.keys())
