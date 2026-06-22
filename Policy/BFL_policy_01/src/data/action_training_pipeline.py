"""
Joint / Frozen-VLM Training — Data Loading Pipeline
====================================================
Wraps src/dataset_robotwin_action_training.py for use with JointTrainConfig.

Dataset used:  RobotwinActionDataset  (src/dataset_robotwin_action_training.py)
Training mode: src/train.py  (freeze_vlm=True or False)
Config source: src/configs/action_training_config.py

What this dataset provides per sample
--------------------------------------
  input_ids           int64  [seq_len]              Qwen3-VL token ids
  attention_mask      int64  [seq_len]              1=real, 0=pad
  labels              int64  [seq_len]              CE targets (-100 on prompt)
  continuous_actions  float32 [chunk_size, 14]      FM action targets (delta+abs z-scored)
  pixel_values        float16 [num_patches, C*H*W]  vision patches (optional)
  pixel_values_videos float16 [...]                 video patches  (optional)
  image_grid_thw      int64  [n_imgs, 3]            temporal/height/width grid (optional)

Action convention (14-dim, two arms)
--------------------------------------
  dims 0-5  : left arm joints   — delta  (action[t+1+i] - state[t])
  dim  6    : left gripper       — absolute (0=closed, 1=open)
  dims 7-12 : right arm joints  — delta
  dim  13   : right gripper      — absolute (0=closed, 1=open)

Normalisation: per-(timestep, dim) z-score using
  <data_path>/norm_stats_delta/delta_mu.npy
  <data_path>/norm_stats_delta/delta_sigma.npy

Usage
------
    from configs.action_training_config import get_config
    from data.action_training_pipeline import build_joint_dataloaders
    from transformers import AutoProcessor

    config = get_config("qwen_frozen_action_training")
    processor = AutoProcessor.from_pretrained(config.model_path, trust_remote_code=True)
    train_loader, val_loader = build_joint_dataloaders(config, processor, rank=0, world_size=1)
"""

import logging
from typing import Optional

from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def build_joint_dataloaders(
    config,
    processor,
    action_processor=None,
    rank: int = 0,
    world_size: int = 1,
) -> tuple:
    """
    Build train and validation DataLoaders for joint / frozen-VLM training.

    Parameters
    ----------
    config : JointTrainConfig
        Named config from src/configs/action_training_config.py.
    processor : AutoProcessor
        Qwen3-VL processor (already loaded by the caller).
    action_processor : optional
        UniversalActionProcessor for action token discretisation.
        Not used by RobotwinActionDataset (continuous actions only).
        Accepted for API symmetry with the pretrain pipeline.
    rank : int
        Current process rank (accelerator.process_index).
    world_size : int
        Total number of processes (accelerator.num_processes).

    Returns
    -------
    (train_loader, val_loader) : tuple[DataLoader, DataLoader]
        val_loader may have 0 batches if config.val_split_ratio == 0.0.
    """
    # dataset_robotwin_action_training is in src/ — sys.path must include src/ (done by launch scripts)
    from dataset_robotwin_action_training import create_processed_dataloader  # noqa: E402

    logger.info(
        "Building Joint DataLoaders:\n"
        f"  data_path          : {config.data_path}\n"
        f"  split_ratio        : train={1 - config.val_split_ratio:.0%}  "
        f"val={config.val_split_ratio:.0%}\n"
        f"  batch_size         : {config.batch_size}\n"
        f"  workers            : {config.workers}\n"
        f"  buffer_size        : {config.buffer_size}\n"
        f"  chunk_size         : {config.chunk_size}\n"
        f"  episode range      : [{config.start_episode}, {config.end_episode}]\n"
        f"  instruction_drop   : {config.instruction_dropout_rate}\n"
        f"  subtask_drop       : {config.subtask_dropout_rate}\n"
        f"  state_drop         : {config.state_dropout_rate}"
    )

    # ── Train loader ────────────────────────────────────────────────────────
    train_loader = create_processed_dataloader(
        base_path=config.data_path,
        processor=processor,
        action_processor=action_processor,       # unused in RobotwinActionDataset
        batch_size=config.batch_size,
        num_workers=config.workers,
        frames_per_episode=config.frames_per_episode,
        max_seq_length=config.max_seq_length,
        rank=rank,
        world_size=world_size,
        buffer_size=config.buffer_size,
        chunk_size=config.chunk_size,
        split="train",
        val_ratio=config.val_split_ratio,
        start_episode=config.start_episode,
        end_episode=config.end_episode,
        instruction_dropout_rate=config.instruction_dropout_rate,
        subtask_dropout_rate=config.subtask_dropout_rate,
        state_dropout_rate=config.state_dropout_rate,
    )

    # ── Validation loader ────────────────────────────────────────────────────
    # Uses fewer workers and a smaller buffer (val does not need shuffling).
    val_workers  = max(1, config.workers // 2)
    val_buffer   = config.val_buffer_size

    val_loader = create_processed_dataloader(
        base_path=config.data_path,
        processor=processor,
        action_processor=action_processor,
        batch_size=config.batch_size,
        num_workers=val_workers,
        frames_per_episode=config.frames_per_episode,
        max_seq_length=config.max_seq_length,
        rank=rank,
        world_size=world_size,
        buffer_size=val_buffer,
        chunk_size=config.chunk_size,
        split="val",
        val_ratio=config.val_split_ratio,
        start_episode=config.start_episode,
        end_episode=config.end_episode,
        # Dropout always disabled at eval time
        instruction_dropout_rate=0.0,
        subtask_dropout_rate=0.0,
        state_dropout_rate=0.0,
    )

    logger.info("Joint DataLoaders ready.")
    return train_loader, val_loader
