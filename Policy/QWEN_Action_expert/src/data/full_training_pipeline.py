"""
KI Joint Training — Data Loading Pipeline
==========================================
Wraps src/data/full_training_dataset.py for use with KITrainConfig.

Dataset used:  MixedKIDataset built by build_full_training_datasets()  (src/data/full_training_dataset.py)
Training mode: src/train_full_training.py
Config source: src/configs/full_training_config.py

Three dataset streams are mixed per step
------------------------------------------
  Stream A — KISubtaskDataset  (subtask_data_root / per-embodiment subdirs)
               Robot episodes with natural-language subtask text + action trajectories.
               CE loss on subtask tokens  +  FM loss on action trajectories.
               has_action = True

  Stream B — KIActionDataset   (action_data_root / per-embodiment subdirs)
               Robot episodes with action trajectories only, no text labels.
               FM loss only.
               has_action = True

  Stream C — KIWebDataset      (web_data_root / per-dataset subdirs)
               Image-text pairs (VQA, captions, etc.)  —  no robot actions.
               CE loss only.
               has_action = False

Keys returned per sample (after ki_collate_fn)
-----------------------------------------------
  input_ids          int64    [B, seq_len]
  attention_mask     int64    [B, seq_len]
  labels             int64    [B, seq_len]       (-100 on prompt / web)
  action_trajectory  float32  [B, chunk_size, 14] delta+abs z-scored  (optional)
  has_action         bool     [B]                 True for streams A & B
  embodiment_id      int64    [B]                 0/1/2 per embodiment
  current_state      float32  [B, 14]             raw state at t (optional)
  pixel_values       float16  [...]               vision patches (optional)
  image_grid_thw     int64    [...]               grid metadata (optional)

Action convention (14-dim, two arms)
--------------------------------------
  dims 0-5  : left arm joints   — delta  (action[t+1+i] - state[t])
  dim  6    : left gripper       — absolute (0=closed, 1=open)
  dims 7-12 : right arm joints  — delta
  dim  13   : right gripper      — absolute (0=closed, 1=open)

Normalisation: per-(timestep, dim) z-score from
  <dataset_root>/norm_stats_delta/delta_mu.npy
  <dataset_root>/norm_stats_delta/delta_sigma.npy

KI stop-gradient mechanism
----------------------------
  The stop-gradient is applied in src/kv_capture.py (not here).
  KVCapture.stack() calls .detach() on captured K/V tensors so that
  flow-matching gradients cannot propagate back through the VLM.

Usage
------
    from configs.full_training_config import get_config
    from data.full_training_pipeline import build_ki_dataloaders
    from transformers import AutoProcessor

    config = get_config("ki_robotwin_full")
    processor = AutoProcessor.from_pretrained(config.model_path, trust_remote_code=True)
    train_loader, val_loader = build_ki_dataloaders(config, processor, rank=0, world_size=1)
"""

import logging
from typing import Optional

from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# String-field parsers  (mirrors helpers in src/train_full_training.py)
# ---------------------------------------------------------------------------

def _parse_child_weights(spec: str) -> Optional[dict]:
    """Parse "Name=weight,Name2=weight2" → {Name: float, Name2: float} or None."""
    if not spec:
        return None
    out = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, _, v = item.partition("=")
        out[k.strip()] = float(v.strip())
    return out or None


def _parse_emb_id_map(spec: str) -> Optional[dict]:
    """Parse "Robotwin=0,Cobot=1" → {Robotwin: 0, Cobot: 1} or None."""
    if not spec:
        return None
    out = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, _, v = item.partition("=")
        out[k.strip()] = int(v.strip())
    return out or None


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def build_ki_dataloaders(
    config,
    processor,
    rank: int = 0,
    world_size: int = 1,
) -> tuple:
    """
    Build train and validation DataLoaders for KI joint training.

    Parameters
    ----------
    config : KITrainConfig
        Named config from src/configs/full_training_config.py.
    processor : AutoProcessor
        Qwen3-VL processor (already loaded by the caller).
    rank : int
        Current process rank (accelerator.process_index).
    world_size : int
        Total number of processes (accelerator.num_processes).

    Returns
    -------
    (train_loader, val_loader) : tuple[DataLoader, DataLoader | None]
        val_loader is None when config.val_split_ratio == 0.
    """
    from data.full_training_dataset import build_full_training_datasets, ki_collate_fn  # noqa: E402

    # Parse string config fields → Python dicts
    subtask_child_weights = _parse_child_weights(config.subtask_child_weights)
    action_child_weights  = _parse_child_weights(config.action_child_weights)
    web_child_weights     = _parse_child_weights(config.web_child_weights)
    embodiment_id_map     = _parse_emb_id_map(config.embodiment_id_map)

    logger.info(
        "Building KI DataLoaders:\n"
        f"  subtask_root       : {config.subtask_data_root}\n"
        f"  action_root        : {config.action_data_root or '(disabled)'}\n"
        f"  web_root           : {config.web_data_root or '(disabled)'}\n"
        f"  mix weights        : subtask={config.subtask_weight}  "
        f"action={config.action_weight}  web={config.web_weight}\n"
        f"  subtask_children   : {config.subtask_child_weights or '(auto)'}\n"
        f"  embodiment_id_map  : {config.embodiment_id_map or '(all→0)'}\n"
        f"  norm_stats_subdir  : {config.norm_stats_subdir}\n"
        f"  episode range      : [{config.start_episode}, {config.end_episode}]\n"
        f"  split_ratio        : train={1 - config.val_split_ratio:.0%}  "
        f"val={config.val_split_ratio:.0%}\n"
        f"  batch_size         : {config.batch_size}\n"
        f"  workers            : {config.workers}\n"
        f"  buffer_size        : {config.buffer_size}"
    )

    # Common kwargs shared between train and val dataset construction
    _common = dict(
        processor=processor,
        fast_tokenizer=None,
        subtask_weight=config.subtask_weight,
        action_weight=config.action_weight,
        web_weight=config.web_weight,
        rank=rank,
        world_size=world_size,
        max_seq_length=config.max_seq_length,
        chunk_size=config.chunk_size,
        buffer_size=config.buffer_size,
        val_ratio=config.val_split_ratio,
        media_type="video",
        norm_stats_subdir=config.norm_stats_subdir,
        subtask_child_weights=subtask_child_weights,
        action_child_weights=action_child_weights,
        web_child_weights=web_child_weights,
        embodiment_id_map=embodiment_id_map,
        start_episode=config.start_episode,
        end_episode=config.end_episode,
    )

    # ── Train dataset ────────────────────────────────────────────────────────
    train_dataset = build_full_training_datasets(
        subtask_root=config.subtask_data_root,
        action_root=config.action_data_root,
        web_root=config.web_data_root,
        split="train",
        use_image_augmentation=config.use_image_augmentation,
        **_common,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        num_workers=config.workers,
        collate_fn=ki_collate_fn,
        pin_memory=True,
        persistent_workers=config.workers > 0,
        prefetch_factor=4 if config.workers > 0 else None,
    )

    # ── Validation dataset ───────────────────────────────────────────────────
    val_loader = None
    if config.val_split_ratio > 0:
        val_dataset = build_full_training_datasets(
            subtask_root=config.subtask_data_root,
            action_root=config.action_data_root,
            web_root=config.web_data_root,
            split="val",
            use_image_augmentation=False,       # no augmentation at eval time
            **{**_common, "buffer_size": min(config.buffer_size, 20)},
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            num_workers=2,                      # fewer workers for val
            collate_fn=ki_collate_fn,
            pin_memory=True,
        )
        logger.info(f"KI validation loader built (val_split_ratio={config.val_split_ratio}).")
    else:
        logger.info("val_split_ratio=0 — validation loader disabled.")

    logger.info("KI DataLoaders ready.")
    return train_loader, val_loader
