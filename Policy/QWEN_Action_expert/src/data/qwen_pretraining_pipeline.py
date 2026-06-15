"""
Pure QWEN Pretraining — Data Loading Pipeline
==============================================
Wraps src/dataset_qwen_pretraining.py for use with PretrainConfig.

Dataset used:  MixedProcessedDataset  (src/dataset_qwen_pretraining.py)
Training mode: src/train_qwen_pretraining.py
Config source: src/configs/qwen_pretraining_config.py

Three dataset categories (14 datasets total) are mixed from a single root
-------------------------------------------------------
The root directory (config.data_path) must contain these subdirectories:

  Dataset_Subtask/         Robot subtask episodes  (parquet + videos)
    RoboTwin/
    Cobot_magic_dataset/
    Split_aloha_dataset/
    Multi_object_manipulation_assembly/
    R1_Lite_Dataset/
    RMC_Aida_Dataset/

  Dataset_Action/          Action-only robot episodes  (parquet + videos)
    Bridge/  Droid/  Fanuc/  Stanford_hydra/  VIOLA/

  Dataset_web/             Web image-text pairs  (WebDataset tar shards)
    Cambrian_Dataset/  Capsfusion_Dataset/  Coco_Dataset/
    openimages_Dataset/  Pixmo_dataset/  Pixmo_Dataset_2_caption/  Vqa_Dataset/

Hard-coded category weights (from dataset.py)
-----------------------------------------------
  Dataset_Action  : 0.60   — cross-embodiment action prediction
  Dataset_Subtask : 0.30   — RoboTwin / Cobot / Split-ALOHA / MOMA / R1-Lite / RMC-Aida with subtask text
  Dataset_web     : 0.10   — general VQA / captioning to preserve VLM knowledge

Keys returned per sample (after collate_processed_batch)
---------------------------------------------------------
  input_ids           int64  [B, seq_len]
  attention_mask      int64  [B, seq_len]
  labels              int64  [B, seq_len]     (-100 on prompt tokens)
  pixel_values        float16 [...] (optional)
  pixel_values_videos float16 [...] (optional)
  image_grid_thw      int64  [...] (optional)
  video_grid_thw      int64  [...] (optional)

NOTE: No continuous_actions in pretrain mode.
  Action targets are discretised to <bin_N> tokens and appear inside
  input_ids/labels. The UniversalActionProcessor handles this encoding.

Usage
------
    from configs.qwen_pretraining_config import get_config
    from data.qwen_pretraining_pipeline import build_pretrain_dataloaders
    from transformers import AutoProcessor
    from tokenizer.action_processor import UniversalActionProcessor

    config = get_config("pretrain_mixed")
    processor       = AutoProcessor.from_pretrained(config.model_path, trust_remote_code=True)
    action_processor = UniversalActionProcessor.from_pretrained("tokenizer/")

    train_loader, val_loader = build_pretrain_dataloaders(
        config, processor, action_processor, rank=0, world_size=1
    )
"""

import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def build_pretrain_dataloaders(
    config,
    processor,
    action_processor=None,
    rank: int = 0,
    world_size: int = 1,
) -> tuple:
    """
    Build train and validation DataLoaders for pure QWEN pretraining.

    Parameters
    ----------
    config : PretrainConfig
        Named config from qwen_pretraining_config.py.
    processor : AutoProcessor
        Qwen3-VL processor (already loaded by the caller).
    action_processor : UniversalActionProcessor, optional
        Discretises continuous joint angles to <bin_N> tokens.
        If None, action samples are skipped/degraded gracefully.
    rank : int
        Current process rank (accelerator.process_index).
    world_size : int
        Total number of processes (accelerator.num_processes).

    Returns
    -------
    (train_loader, val_loader) : tuple[DataLoader, DataLoader | None]
        val_loader is None when create_processed_dataloader returns None
        (e.g., val_split_ratio=0 or no val samples found).
    """
    # dataset.py lives in the same src/ directory as this file's parent
    from dataset_qwen_pretraining import create_processed_dataloader  # noqa: E402

    logger.info(
        "Building Pretrain DataLoaders:\n"
        f"  data_path          : {config.data_path}\n"
        f"  split_ratio        : train={1 - config.val_split_ratio:.0%}  "
        f"val={config.val_split_ratio:.0%}\n"
        f"  batch_size         : {config.batch_size}\n"
        f"  workers            : {config.workers}\n"
        f"  buffer_size        : {config.buffer_size}\n"
        f"  frames_per_episode : {config.frames_per_episode}\n"
        f"  action_processor   : {'yes' if action_processor else 'None'}"
    )

    # ── Train loader ────────────────────────────────────────────────────────
    train_loader = create_processed_dataloader(
        base_path=config.data_path,
        processor=processor,
        action_processor=action_processor,
        batch_size=config.batch_size,
        num_workers=config.workers,
        frames_per_episode=config.frames_per_episode,
        max_seq_length=config.max_seq_length,
        rank=rank,
        world_size=world_size,
        buffer_size=config.buffer_size,
        split="train",
        val_ratio=config.val_split_ratio,
        cat_weights_json=config.cat_weights_json,
        action_weights_json=config.action_weights_json,
        subtask_weights_json=config.subtask_weights_json,
        web_weights_json=config.web_weights_json,
    )

    # ── Validation loader ────────────────────────────────────────────────────
    # Fewer workers, smaller buffer — val does not need heavy shuffling.
    val_workers = max(1, config.workers // 2)
    val_buffer  = min(config.buffer_size, 20)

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
        split="val",
        val_ratio=config.val_split_ratio,
        cat_weights_json=config.cat_weights_json,
        action_weights_json=config.action_weights_json,
        subtask_weights_json=config.subtask_weights_json,
        web_weights_json=config.web_weights_json,
    )

    if val_loader is None:
        logger.info("Pretrain: no validation samples found (val_split_ratio=0 or empty dataset).")
    else:
        logger.info("Pretrain DataLoaders ready.")

    return train_loader, val_loader
