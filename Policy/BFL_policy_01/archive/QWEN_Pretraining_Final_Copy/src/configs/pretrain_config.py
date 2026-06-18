"""
Pure QWEN Pretraining — Named Config Registry
==============================================
Owns all configuration for QWEN_Pretraining_Final (Copy)/src/train.py.

This training mode fine-tunes Qwen3VL-2B to predict discretized action
tokens via DCT → BPE tokenization.  No action expert is involved.
The output checkpoint is the starting point for joint and KI training.

Usage
-----
    accelerate launch --num_processes=2 scripts/run_pretrain.py --config-name pretrain_mixed
    accelerate launch --num_processes=2 scripts/run_pretrain.py --config-name pretrain_mixed \
        --override max_steps=1000 use_wandb=False

Adding a new experiment
-----------------------
1. Copy an existing CONFIGS entry, give it a unique name.
2. Change only the fields that differ.
3. Run with:  scripts/run_pretrain.py --config-name <your_name>
"""

import dataclasses
import difflib
from typing import Optional

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Mixed dataset root: contains Dataset_Subtask/, Dataset_Action/, Dataset_web/
_DATASET_ROOT = "/mnt/3466ADC766AD8A66/accenture_vla_framework/Dataset/Pre-Training_dataset"

# Base Qwen3-VL-2B-Instruct weights (NOT a fine-tuned checkpoint)
_BASE_MODEL = "/mnt/3466ADC766AD8A66/accenture_vla_framework/Model/QWEN_Action_expert_model/QWEN_Pretraining_Final (Copy)/Qwen3-VL-2B-Instruct"

_OUTPUT_BASE = "/mnt/3466ADC766AD8A66/accenture_vla_framework/Model/QWEN_Action_expert_model/checkpoints"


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
    val_split_ratio: float = 0.05
    buffer_size: int = 100

    # Boolean flags
    bf16: bool = True
    use_flash_attention: bool = True
    use_linear_patch: bool = True
    gradient_checkpointing: bool = True
    use_fast_conv3d: bool = False    # deprecated, always False
    use_wandb: bool = False

    # Logging / checkpointing
    wandb_name: Optional[str] = None
    wandb_run_id: Optional[str] = None
    log_freq: int = 10
    save_steps: int = 1000


# ---------------------------------------------------------------------------
# Named config registry
# ---------------------------------------------------------------------------

CONFIGS: dict[str, PretrainConfig] = {

    # ── Full mixed-dataset pretraining (production run) ──────────────────
    "pretrain_mixed": PretrainConfig(
        name="pretrain_mixed",
        output_dir=f"{_OUTPUT_BASE}/QWEN_pretraining_checkpoint",
        use_wandb=True,
        wandb_name="qwen3_pretrain_mixed",
    ),

    # ── Resume from latest checkpoint ────────────────────────────────────
    "pretrain_mixed_resume": PretrainConfig(
        name="pretrain_mixed_resume",
        output_dir=f"{_OUTPUT_BASE}/QWEN_pretraining_checkpoint",
        resume_from_checkpoint=f"{_OUTPUT_BASE}/QWEN_pretraining_checkpoint/checkpoint-REPLACE_WITH_STEP",
        use_wandb=True,
        wandb_name="qwen3_pretrain_mixed",
    ),

    # ── Quick validation — 100 steps, no wandb ───────────────────────────
    "pretrain_debug": PretrainConfig(
        name="pretrain_debug",
        output_dir=f"{_OUTPUT_BASE}/QWEN_pretraining_debug",
        max_steps=100,
        batch_size=2,
        gradient_accumulation_steps=1,
        workers=2,
        buffer_size=10,
        val_split_ratio=0.0,
        save_steps=50,
        use_wandb=False,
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
