"""
Pure QWEN Pretraining — Named Config Registry
==============================================
Owns all configuration for src/train_qwen_pretraining.py.

This training mode fine-tunes Qwen3VL-2B to predict discretized action
tokens via DCT → BPE tokenization.  No action expert is involved.
The output checkpoint is the starting point for joint and KI training.

Usage
-----
    accelerate launch --num_processes=2 scripts/run_qwen_pretraining.py --config-name qwen_pretrain
    accelerate launch --num_processes=2 scripts/run_qwen_pretraining.py --config-name qwen_pretrain \
        --override max_steps=1000 use_wandb=False

Adding a new experiment
-----------------------
1. Copy an existing CONFIGS entry, give it a unique name.
2. Change only the fields that differ.
3. Run with:  scripts/run_qwen_pretraining.py --config-name <your_name>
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

# Mixed dataset root: contains Dataset_Subtask/, Dataset_Action/, Dataset_web/
_DATASET_ROOT = _paths.PRETRAIN_DATA

# Base Qwen3-VL-2B-Instruct weights (NOT a fine-tuned checkpoint)
_BASE_MODEL = _paths.BASE_MODEL

_OUTPUT_BASE = _paths.OUTPUT_BASE


# ---------------------------------------------------------------------------
# Config dataclass — every field maps 1-to-1 to an argparse arg in train.py
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class PretrainConfig:
    name: str

    # Paths
    data_path: str = _DATASET_ROOT
    model_path: str = _BASE_MODEL
    output_dir: str = f"{_OUTPUT_BASE}/QWEN_pretraining_checkpoint"
    resume_from_checkpoint: Optional[str] = None

    # Core training
    batch_size: int = 8
    gradient_accumulation_steps: int = 16
    workers: int = 8
    frames_per_episode: int = 1
    max_seq_length: int = 2048
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_steps: int = 30_000
    max_grad_norm: float = 1.0
    seed: int = 42

    # Validation
    eval_steps: int = 500
    val_split_ratio: float = 0.10
    buffer_size: int = 100

    # Data distribution weights
    cat_weights_json: Optional[str] = None
    action_weights_json: Optional[str] = None
    subtask_weights_json: Optional[str] = None
    web_weights_json: Optional[str] = None

    # Boolean flags
    bf16: bool = True
    use_flash_attention: bool = True
    use_linear_patch: bool = True
    gradient_checkpointing: bool = True
    use_fast_conv3d: bool = False    # deprecated, always False
    use_wandb: bool = False

    # Logging / checkpointing
    wandb_name: Optional[str] = None                ## required when use_wandb = True
    wandb_run_id: Optional[str] = None              ## required when resume_from_checkpoint is not None
    log_freq: int = 10                              ## log every 10 steps
    save_steps: int = 1000                          ## save model checkpoint every 1000 steps


# ---------------------------------------------------------------------------
# Named config registry
# ---------------------------------------------------------------------------

CONFIGS: dict[str, PretrainConfig] = {

    # ── Full mixed-dataset pretraining (production run) ──────────────────
    "qwen_pretrain": PretrainConfig(
        name="qwen_pretrain",
        output_dir=f"{_OUTPUT_BASE}/QWEN_pretraining_checkpoint",
        use_wandb=True,
        wandb_name="qwen_pretrain",
    ),

    # ── Resume from latest checkpoint ────────────────────────────────────
    "qwen_pretrain_resume": PretrainConfig(
        name="qwen_pretrain_resume",
        output_dir=f"{_OUTPUT_BASE}/QWEN_pretraining_checkpoint",
        resume_from_checkpoint=f"{_OUTPUT_BASE}/QWEN_pretraining_checkpoint/checkpoint-REPLACE_WITH_STEP",
        use_wandb=True,
        wandb_name="qwen_pretrain",
    ),

}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_config(name: str) -> PretrainConfig:
    if name not in CONFIGS:
        close = difflib.get_close_matches(name, CONFIGS.keys(), n=3, cutoff=0.0)
        suggestion = f"  Did you mean one of: {close}" if close else ""
        raise ValueError(
            f"Pretrain config '{name}' not found.{suggestion}\n"
            f"Available configs: {sorted(CONFIGS.keys())}"
        )
    return CONFIGS[name]


def list_configs() -> list[str]:
    return sorted(CONFIGS.keys())
