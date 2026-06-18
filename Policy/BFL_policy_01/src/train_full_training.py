#!/usr/bin/env python3
"""
KI (Knowledge Insulation) Joint Training Entrypoint
====================================================
Trains the Qwen3-VL backbone + Flow-Matching action expert jointly:

  • Web data        → VLM CE only (skips action expert via has_action=False)
  • Robot subtask   → VLM CE on subtask text, AND action expert FM loss

KI mechanism:
  - KVCapture hook calls .detach() on captured K/V (src/kv_capture.py:99),
    so FM gradients cannot flow back into the VLM. The VLM is updated only
    by the CE-loss path through the LM head.

Action-expert training paradigm in src/train.py is left untouched. This file
is a sibling entrypoint with its own argparse and dataloader.
"""

import argparse
import logging
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import torch
import torch.nn as nn
from accelerate import (
    Accelerator,
    DataLoaderConfiguration,
    DistributedDataParallelKwargs,
    InitProcessGroupKwargs,
)
from accelerate.utils import set_seed
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoProcessor, get_cosine_schedule_with_warmup

from action_expert import FlowMatchingActionExpert, KVMixedLayerTransform, RMSNorm
from qwen_mrope import (
    apply_mrope_to_k_stack,
    build_action_mrope_position_ids,
    compute_action_cos_sin,
)
from data.full_training_dataset import build_full_training_datasets, ki_collate_fn
from kv_capture import KVCapture

file_handler = logging.FileHandler("train_full_training.log")
console_handler = logging.StreamHandler()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[file_handler, console_handler],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _StepProfiler:
    """
    CUDA-synchronised per-operation wall-clock profiler for the training loop.

    Usage
    -----
    prof = _StepProfiler(enabled=args.profile_steps > 0)

    # Start a timing segment (syncs CUDA first):
    prof.tick("model_fwd")

    # End the current segment and start the next one in one call:
    prof.tick("kv_ops")      # records model_fwd duration, starts kv_ops clock

    # End the last segment without starting a new one:
    prof.tock()

    # After N gradient steps, print the breakdown:
    prof.report(rank, n_grad_steps, n_total_mb)
    """

    # Canonical operation names — order controls the report display order.
    OPS = (
        "dataload",         # DataLoader blocking (gap between iter ends — measures prefetch deficit)
        "h2d",              # batch .to(device)
        "model_fwd",        # Qwen3-VL forward (VLM + vision encoder)
        "kv_ops",           # kv_capture.stack() + apply_mrope_to_k_stack()
        "action_expert",    # mixed_transform + FM compute_loss (real OR dummy path)
        "backward_nosync",  # accelerator.backward() on accumulation microbatches (no allreduce)
        "backward_sync",    # accelerator.backward() on sync microbatch  (includes DDP allreduce)
        "clip_and_opt",     # clip_grad_norm + optimizer.step + scheduler.step + zero_grad
        "misc",             # everything else (pop fields, mask builds, loss combine, etc.)
    )

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self._totals: dict = {op: 0.0 for op in self.OPS}
        self._counts: dict = {op: 0 for op in self.OPS}
        self._cur_op: str = ""
        self._t: float = 0.0

    def _sync_now(self) -> float:
        torch.cuda.synchronize()
        return time.perf_counter()

    def tick(self, op: str) -> None:
        """End current segment (if any), record its time, start timing `op`."""
        if not self.enabled:
            return
        t = self._sync_now()
        if self._cur_op:
            elapsed = t - self._t
            self._totals[self._cur_op] = self._totals.get(self._cur_op, 0.0) + elapsed
            self._counts[self._cur_op] = self._counts.get(self._cur_op, 0) + 1
        self._cur_op = op
        self._t = t

    def tock(self) -> None:
        """End current segment without starting a new one."""
        if not self.enabled or not self._cur_op:
            return
        t = self._sync_now()
        elapsed = t - self._t
        self._totals[self._cur_op] = self._totals.get(self._cur_op, 0.0) + elapsed
        self._counts[self._cur_op] = self._counts.get(self._cur_op, 0) + 1
        self._cur_op = ""

    def add(self, op: str, seconds: float) -> None:
        """Directly add pre-measured time (e.g. dataload gap)."""
        if not self.enabled:
            return
        self._totals[op] = self._totals.get(op, 0.0) + seconds
        self._counts[op] = self._counts.get(op, 0) + 1

    def report(self, rank: int, n_grad_steps: int, n_total_mb: int) -> None:
        if not self.enabled:
            return
        grand = sum(self._totals.values())
        w = 70
        lines = [
            "\n" + "=" * w,
            f"[PROFILE rank={rank}]  {n_grad_steps} grad-steps / {n_total_mb} microbatches",
            f"  (grad_accum={n_total_mb // max(n_grad_steps, 1)}  per-GPU)",
            f"{'Operation':<26} {'Total(s)':>9} {'Avg/step(s)':>12} {'Avg/mb(ms)':>11} {'% wall':>8}",
            "-" * w,
        ]
        ranked = sorted(self._totals.items(), key=lambda x: -x[1])
        for op, t in ranked:
            if t < 5e-4:
                continue
            cnt = max(self._counts.get(op, 1), 1)
            pct = 100.0 * t / grand if grand > 0 else 0.0
            lines.append(
                f"  {op:<24} {t:>9.2f} {t/n_grad_steps:>12.3f} {1000*t/cnt:>11.1f} {pct:>7.1f}%"
            )
        lines += [
            "-" * w,
            f"  {'TOTAL':<24} {grand:>9.2f} {grand/n_grad_steps:>12.3f} {'':>11} {'100.0':>7}%",
            "=" * w,
        ]
        top = ranked[0][0] if ranked else "unknown"
        lines.append(f"  *** BOTTLENECK: {top}  ({100*ranked[0][1]/grand:.1f}% of wall time) ***")
        lines.append("=" * w + "\n")
        print("\n".join(lines), flush=True)


def _parse_child_weights(spec: str):
    """Parse a 'k1=v1,k2=v2' env-style spec into a {k: float} dict (or None)."""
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


def _parse_emb_id_map(spec: str):
    """Parse 'Robotwin=0,Cobot_magic_dataset=1,Split_aloha_dataset=2' → dict[str,int]."""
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


TRAINING_METADATA_FILENAME = "training_metadata.json"


def _build_training_metadata(args, expert_layers):
    """Snapshot of train-time config that must survive a resume.

    Architecture fields determine the shape of `KVMixedLayerTransform.k_coeffs`
    and every layer in the expert; a mismatch on resume produces a cryptic
    tensor-shape error inside `accelerator.load_state`. Stats-provenance fields
    determine which Cholesky / mu / sigma get reloaded — these buffers are
    `persistent=False`, so a resume with the wrong CLI paths silently uses the
    wrong normalisation. The JSON is consumed by `_check_training_metadata`.
    """
    return {
        # Architecture — must match what FlowMatchingActionExpert was built with.
        "num_expert_layers": int(expert_layers),
        "action_dim": int(args.action_dim),
        "chunk_size": int(args.chunk_size),
        # Stats provenance — controls which non-persistent buffers reload.
        "embodiment_id_map": args.embodiment_id_map or "",
        "embodiment_cholesky_paths": args.embodiment_cholesky_paths or "",
        "cholesky_shrink_beta": float(args.cholesky_shrink_beta),
        "subtask_data_root": args.subtask_data_root,
    }


def _check_training_metadata(ckpt_path, args, expert_layers, logger):
    """Validate CLI args against the JSON dropped at save time.

    Resume scenarios this catches:
      - resuming a 28-layer checkpoint with `--num_expert_layers 24`
      - resuming a `norm_stats_delta/` run with `train_full_training_short_run.sh`
        (which points at `norm_stats_delta_shortrun/`) — silently wrong today
      - swapping the embodiment id-map order
    """
    import json

    meta_path = os.path.join(ckpt_path, TRAINING_METADATA_FILENAME)
    if not os.path.isfile(meta_path):
        logger.warning(
            f"No {TRAINING_METADATA_FILENAME} found at {ckpt_path}. This checkpoint "
            "was written before the metadata guard existed — proceeding without "
            "validation."
        )
        return
    with open(meta_path, "r") as f:
        saved = json.load(f)
    current = _build_training_metadata(args, expert_layers)

    mismatches = []
    for key, saved_val in saved.items():
        cur_val = current.get(key)
        if cur_val != saved_val:
            mismatches.append(f"  {key}: checkpoint={saved_val!r}  current={cur_val!r}")
    if mismatches:
        raise RuntimeError(
            "Refusing to resume — training_metadata.json does not match current "
            f"CLI args:\n" + "\n".join(mismatches) + "\n"
            "Fix the offending flag(s) in the resume script, or delete "
            f"{meta_path} to override the check (not recommended)."
        )
    logger.info(f"Validated {TRAINING_METADATA_FILENAME} against current CLI args.")


def _parse_emb_chol_paths(spec: str):
    """Parse 'Robotwin=/path/a.npy,Cobot_magic_dataset=/path/b.npy' → OrderedDict[str,str].
    Order in the spec defines the embodiment id (id 0 = first, etc.).
    """
    if not spec:
        return None
    from collections import OrderedDict

    out = OrderedDict()
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, _, v = item.partition("=")
        out[k.strip()] = v.strip()
    return out or None


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(args):
    set_seed(args.seed)

    # TF32 for fp32 matmuls (optimizer master weights, layer norms) — safe on Ampere+,
    # negligible accuracy impact, ~2-3x faster than full fp32 on A100/RTX 30xx/40xx.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ddp_kwargs = DistributedDataParallelKwargs(
        find_unused_parameters=False, static_graph=False
    )
    init_kwargs = InitProcessGroupKwargs(timeout=timedelta(minutes=60))
    dataloader_config = DataLoaderConfiguration(
        dispatch_batches=False, split_batches=False
    )

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision="bf16" if args.bf16 else "no",
        log_with="wandb" if args.use_wandb else None,
        project_dir=args.output_dir,
        kwargs_handlers=[ddp_kwargs, init_kwargs],
        dataloader_config=dataloader_config,
    )

    args.output_dir = os.path.abspath(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    if accelerator.is_main_process:
        logger.info("=" * 60)
        logger.info("KI Joint Training")
        logger.info(f"  Model Path           : {args.model_path}")
        logger.info(f"  Subtask Data         : {args.subtask_data_root}")
        logger.info(f"  Web Data             : {args.web_data_root}")
        logger.info(
            f"  Mix weights          : subtask={args.subtask_weight} "
            f"action={args.action_weight} web={args.web_weight}"
        )
        logger.info(
            f"  Loss weights         : text={args.text_loss_weight} "
            f"action={args.action_loss_weight}"
        )
        logger.info(
            f"  LRs                  : action={args.lr_action} "
            f"vision={args.lr_vision} vlm={args.lr_vlm}"
        )
        logger.info(
            f"  Batch x GA           : {args.batch_size} x {args.gradient_accumulation_steps}"
        )
        logger.info("=" * 60)

    # 1. Processor + FAST tokenizer
    model_path = os.path.abspath(args.model_path)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    # Cap vision tokens. Qwen2VLImageProcessor reads limits from size["shortest_edge"]
    # (min_pixels) and size["longest_edge"] (max_pixels), NOT from instance attributes.
    # Default max_pixels = 28*28*1280 = 1,003,520 → ~980 tokens for a 1000×1000 image.
    # Robot cameras: 320×240 = 76,800 px → ~75 tok/cam; web images capped to ~256 tok.
    # Qwen3-VL: patch_size=16, merge_size=2 → 1 token = (16×2)² = 1024 px.
    processor.image_processor.size["shortest_edge"] = 4 * 32 * 32    # 4,096 px min
    processor.image_processor.size["longest_edge"]  = 256 * 32 * 32  # 262,144 px → ~256 tokens

    # 2. Datasets
    mixed_train = build_full_training_datasets(
        subtask_root=args.subtask_data_root,
        action_root=args.action_data_root,  # may be None / unused; weight 0 ok
        web_root=args.web_data_root,
        processor=processor,
        fast_tokenizer=None,
        subtask_weight=args.subtask_weight,
        action_weight=args.action_weight,
        web_weight=args.web_weight,
        split="train",
        rank=accelerator.process_index,
        world_size=accelerator.num_processes,
        max_seq_length=args.max_seq_length,
        chunk_size=args.chunk_size,
        buffer_size=args.buffer_size,
        val_ratio=args.val_split_ratio,
        media_type="video",
        use_image_augmentation=args.use_image_augmentation,
        norm_stats_subdir=args.norm_stats_subdir,
        subtask_child_weights=_parse_child_weights(args.subtask_child_weights),
        action_child_weights=_parse_child_weights(args.action_child_weights),
        web_child_weights=_parse_child_weights(args.web_child_weights),
        embodiment_id_map=_parse_emb_id_map(args.embodiment_id_map),
        start_episode=args.start_episode,
        end_episode=args.end_episode,
    )

    train_loader = DataLoader(
        mixed_train,
        batch_size=args.batch_size,
        num_workers=args.workers,
        collate_fn=ki_collate_fn,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=4 if args.workers > 0 else None,
    )

    if args.val_split_ratio > 0:
        mixed_val = build_full_training_datasets(
            subtask_root=args.subtask_data_root,
            action_root=args.action_data_root,
            web_root=args.web_data_root,
            processor=processor,
            fast_tokenizer=None,
            subtask_weight=args.subtask_weight,
            action_weight=args.action_weight,
            web_weight=args.web_weight,
            split="val",
            rank=accelerator.process_index,
            world_size=accelerator.num_processes,
            max_seq_length=args.max_seq_length,
            chunk_size=args.chunk_size,
            buffer_size=min(args.buffer_size, 20),
            val_ratio=args.val_split_ratio,
            media_type="video",
            use_image_augmentation=False,
            norm_stats_subdir=args.norm_stats_subdir,
            subtask_child_weights=_parse_child_weights(args.subtask_child_weights),
            action_child_weights=_parse_child_weights(args.action_child_weights),
            web_child_weights=_parse_child_weights(args.web_child_weights),
            embodiment_id_map=_parse_emb_id_map(args.embodiment_id_map),
            start_episode=args.start_episode,
            end_episode=args.end_episode,
        )
        val_loader = DataLoader(
            mixed_val,
            batch_size=args.batch_size,
            num_workers=2,
            collate_fn=ki_collate_fn,
            pin_memory=True,
        )
    else:
        val_loader = None
        if accelerator.is_main_process:
            logger.info("val_split_ratio=0 — validation disabled.")

    # 3. Model
    from transformers import Qwen3VLForConditionalGeneration

    model_kwargs = {"torch_dtype": torch.bfloat16, "trust_remote_code": True}
    if args.use_flash_attention:
        model_kwargs["attn_implementation"] = "flash_attention_2"
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, **model_kwargs)
    model.config.use_cache = False  # must be False during training
    # Gradient checkpointing: recomputes activations during backward instead of
    # storing them.  Saves ~4-5 GiB of forward activation memory at the cost of
    # ~20-25% extra compute on the backward pass.  use_reentrant=False avoids
    # known compatibility issues with flash-attention-2 and forward hooks.
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    # KV capture + action expert
    if not hasattr(model.config, "text_config"):
        raise RuntimeError(
            "model.config.text_config is missing — KI training requires a "
            "Qwen3-VL-style config with a nested text_config exposing "
            "num_hidden_layers / num_key_value_heads / head_dim."
        )
    text_cfg = model.config.text_config
    for _f in ("num_hidden_layers", "num_key_value_heads", "head_dim"):
        if not hasattr(text_cfg, _f):
            raise RuntimeError(
                f"text_config.{_f} is missing — cannot build KVMixedLayerTransform "
                f"or FlowMatchingActionExpert without it. Check the model checkpoint "
                f"at args.model_path."
            )
    num_layers = text_cfg.num_hidden_layers
    num_kv_heads = text_cfg.num_key_value_heads
    head_dim = text_cfg.head_dim
    kv_dim = num_kv_heads * head_dim

    inner_model = model.model
    kv_capture = KVCapture(inner_model)
    if kv_capture.num_layers != num_layers:
        raise RuntimeError(
            f"KVCapture saw {kv_capture.num_layers} transformer layers but "
            f"text_config.num_hidden_layers={num_layers}. KVCapture is hooked "
            f"to the wrong module list — fix src/kv_capture.py before training."
        )

    expert_layers = (
        args.num_expert_layers if args.num_expert_layers is not None else num_layers
    )
    # --- MODIFIED BY OPENCODE: Fix Weight Stagnation ---
    # PREVIOUS CODE:
    # mixed_transform = KVMixedLayerTransform(
    #     num_vlm_layers=num_layers,
    #     num_expert_layers=expert_layers,
    #     kv_dim=kv_dim,
    # ).to(accelerator.device, dtype=torch.bfloat16)

    # Kept as fp32 in memory to allow small Adam updates near 1.0 (prevents bfloat16 rounding stagnation).
    # Accelerate (mixed_precision="bf16") automatically autocasts to bf16 during forward pass.
    mixed_transform = KVMixedLayerTransform(
        num_vlm_layers=num_layers,
        num_expert_layers=expert_layers,
        kv_dim=kv_dim,
    ).to(accelerator.device)
    # ---------------------------------------------------

    # --- MODIFIED BY OPENCODE: Fix Weight Stagnation ---
    # PREVIOUS CODE:
    # action_expert = FlowMatchingActionExpert(
    #     action_dim=args.action_dim,
    #     chunk_size=args.chunk_size,
    #     hidden_dim=768,
    #     num_layers=expert_layers,
    #     n_heads=12,
    #     cond_dim=kv_dim,
    # ).to(accelerator.device, dtype=torch.bfloat16)

    # Scenario-2 (B1K joint-attention parity): head geometry matches Qwen3-VL-2B
    # (16 Q-heads × 128, 8 KV-heads × 128, GQA 2:1). cond_proj_k/v dropped —
    # VLM K/V is consumed directly via src/qwen_mrope.py:apply_mrope_to_k_stack
    # and KVMixedLayerTransform. MLP intermediate bumped 2304 → 2816 to keep
    # param budget close to the previous design.
    action_expert = FlowMatchingActionExpert(
        action_dim=args.action_dim,
        chunk_size=args.chunk_size,
        hidden_dim=768,
        num_layers=expert_layers,
        num_q_heads=16,
        num_kv_heads=8,
        head_dim=128,
        mlp_dim=2304,
        time_cond_dim=256,   # bottleneck: sinusoidal + MLP at 256-dim (not 768)
                             # → AdaRMSNorm modulator Linear(256→2304) saves ~68M params
    ).to(accelerator.device)
    # ---------------------------------------------------

    # Optional norm stats — single (legacy) or per-embodiment Cholesky stack.
    chol_paths = _parse_emb_chol_paths(args.embodiment_cholesky_paths)
    if chol_paths:
        # Per-embodiment stack. Order in the spec defines embodiment id and
        # MUST match --embodiment_id_map so that an `embodiment_id` value
        # produced by the dataset indexes the correct L matrix at train time.
        emb_id_map = _parse_emb_id_map(args.embodiment_id_map)
        if emb_id_map is not None:
            chol_order = list(chol_paths.keys())
            map_order = [k for k, _ in sorted(emb_id_map.items(), key=lambda kv: kv[1])]
            if chol_order != map_order:
                raise RuntimeError(
                    "embodiment_cholesky_paths order does not match embodiment_id_map. "
                    f"chol order = {chol_order}; id-map order (by id) = {map_order}. "
                    "Reorder --embodiment_cholesky_paths so its keys appear in the "
                    "same order as the integer ids in --embodiment_id_map."
                )
        action_expert.load_per_embodiment_cholesky(
            chol_paths, shrink_beta=args.cholesky_shrink_beta
        )
        if accelerator.is_main_process:
            logger.info(
                f"[per-emb chol] embodiments={list(chol_paths.keys())} "
                f"(ids 0..{len(chol_paths) - 1}, shrink β={args.cholesky_shrink_beta})"
            )
    else:
        # Legacy single-Cholesky / pooled regime — required when no
        # per-embodiment cholesky paths are supplied. FM training without
        # action_mu / sigma / cholesky is mathematically invalid.
        base_dir = os.path.join(args.subtask_data_root, "norm_stats")
        chol_path = os.path.join(base_dir, "action_correlation_cholesky.npy")
        mu_path = os.path.join(base_dir, "action_mu.npy")
        sig_path = os.path.join(base_dir, "action_sigma.npy")
        missing = [p for p in (chol_path, mu_path, sig_path) if not os.path.isfile(p)]
        if missing:
            raise RuntimeError(
                "FM normalization stats not found: "
                f"{missing}. Either supply --embodiment_cholesky_paths "
                "(per-embodiment regime) or generate the legacy single-Cholesky "
                "stats with tools/correlation_analysis/compute_correlation.py."
            )
        action_expert.load_stats(chol_path, mu_path, sig_path, shrink_beta=0.5)

    # Conv3d → Linear patch (mirrors src/train.py, optional)
    if args.use_linear_patch:
        class Qwen3VLVisionPatchEmbedLinear(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.patch_size = config.patch_size
                self.temporal_patch_size = config.temporal_patch_size
                self.in_channels = config.in_channels
                self.embed_dim = config.hidden_size
                self.flattened_patch_dim = (
                    self.in_channels * self.temporal_patch_size * (self.patch_size**2)
                )
                self.proj = nn.Linear(
                    self.flattened_patch_dim, self.embed_dim, bias=True
                )

            def forward(self, h):
                target_dtype = self.proj.weight.dtype
                h = h.view(-1, self.flattened_patch_dim)
                return self.proj(h.to(dtype=target_dtype))

        vision_model = model.model.visual if hasattr(model.model, "visual") else None
        if vision_model is not None and hasattr(vision_model, "patch_embed"):
            old = vision_model.patch_embed.proj
            new_embed = Qwen3VLVisionPatchEmbedLinear(vision_model.config)
            with torch.no_grad():
                new_embed.proj.weight.copy_(old.weight.view(old.weight.size(0), -1))
                if old.bias is not None:
                    new_embed.proj.bias.copy_(old.bias)
            new_embed.to(device=old.weight.device, dtype=old.weight.dtype)
            vision_model.patch_embed = new_embed
            if accelerator.is_main_process:
                logger.info("✓ Conv3d → Linear patch applied")

    # 4. Three-group optimizer (KI ref recipe)
    action_params, vision_params, vlm_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "model.visual" in name or name.startswith("visual."):
            vision_params.append(p)
        else:
            vlm_params.append(p)
    action_params.extend(list(action_expert.parameters()))
    action_params.extend(list(mixed_transform.parameters()))

    param_groups = [
        {"params": action_params, "lr": args.lr_action, "name": "action"},
        {"params": vision_params, "lr": args.lr_vision, "name": "vision"},
        {"params": vlm_params, "lr": args.lr_vlm, "name": "vlm"},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=args.max_steps
    )

    if accelerator.is_main_process:
        logger.info(
            f"Param groups → action={sum(p.numel() for p in action_params) / 1e6:.1f}M "
            f"vision={sum(p.numel() for p in vision_params) / 1e6:.1f}M "
            f"vlm={sum(p.numel() for p in vlm_params) / 1e6:.1f}M"
        )

    if val_loader is not None:
        (
            model,
            mixed_transform,
            action_expert,
            optimizer,
            train_loader,
            val_loader,
        ) = accelerator.prepare(
            model, mixed_transform, action_expert, optimizer, train_loader, val_loader
        )
    else:
        (
            model,
            mixed_transform,
            action_expert,
            optimizer,
            train_loader,
        ) = accelerator.prepare(
            model, mixed_transform, action_expert, optimizer, train_loader
        )
    # Resume
    global_step = 0
    if args.resume_from_checkpoint:
        ckpt = os.path.abspath(args.resume_from_checkpoint)
        # Validate the checkpoint's training_metadata.json BEFORE load_state so
        # arch/stats-path mismatches fail with a clear message instead of a
        # cryptic tensor-shape error from inside accelerate.
        _check_training_metadata(ckpt, args, expert_layers, logger)
        accelerator.load_state(ckpt)
        base = os.path.basename(ckpt.rstrip("/"))
        if not base.startswith("checkpoint-"):
            raise RuntimeError(
                f"Cannot recover global_step from checkpoint path {ckpt!r}: "
                f"expected basename of the form 'checkpoint-<int>'. Resuming "
                f"with global_step=0 would desynchronize the LR scheduler from "
                f"the loaded model state."
            )
        try:
            global_step = int(base.split("-")[-1])
        except ValueError as e:
            raise RuntimeError(
                f"Cannot parse global_step from checkpoint basename {base!r}: {e}. "
                f"Rename the checkpoint or fix the path before resuming."
            ) from e
        if accelerator.is_main_process:
            logger.info(f"Resumed from {ckpt} at step {global_step}")

    # Sync raw scheduler to global_step.  The scheduler is intentionally NOT
    # passed to accelerator.prepare() so it stays a plain LambdaLR stepped
    # exactly once per optimizer step — no AcceleratedScheduler double-counting
    # with num_processes > 1.  We restore its position here after the checkpoint
    # is loaded (global_step is now known).
    if global_step > 0:
        _sched_state = (
            os.path.join(os.path.abspath(args.resume_from_checkpoint), "scheduler_state.pt")
            if args.resume_from_checkpoint
            else None
        )
        if _sched_state and os.path.isfile(_sched_state):
            scheduler.load_state_dict(torch.load(_sched_state, map_location="cpu"))
            if accelerator.is_main_process:
                logger.info(f"Loaded scheduler state from {_sched_state}")
        else:
            for _ in range(global_step):
                scheduler.step()
            if accelerator.is_main_process:
                logger.info(f"Fast-forwarded scheduler to step {global_step}")

    # Surgical fp32 cast: RMSNorm.weight and KV-mix coefficients are initialized
    # at 1.0 / identity diagonal. bf16 ULP at 1.0 ≈ 0.008 swallows Adam updates
    # of O(lr*grad) ~ 1e-4, so these params never move in pure bf16.
    # Keeping only these tensors in fp32 fixes accumulation; VRAM cost ~131 KB.
    # Placed after load_state so a resumed checkpoint is also upgraded to fp32.
    unwrapped_expert = accelerator.unwrap_model(action_expert)
    for _m in unwrapped_expert.modules():
        if isinstance(_m, RMSNorm):
            _m.weight.data = _m.weight.data.float()
    unwrapped_transform = accelerator.unwrap_model(mixed_transform)
    unwrapped_transform.k_coeffs.data = unwrapped_transform.k_coeffs.data.float()
    unwrapped_transform.v_coeffs.data = unwrapped_transform.v_coeffs.data.float()
    if accelerator.is_main_process:
        n_fp32 = sum(1 for _m in unwrapped_expert.modules() if isinstance(_m, RMSNorm))
        logger.info(
            f"fp32 cast applied: {n_fp32} RMSNorm.weight tensors in action_expert, "
            f"k_coeffs + v_coeffs in mixed_transform"
        )

    # WandB
    if args.use_wandb and accelerator.is_main_process:
        accelerator.init_trackers(
            project_name="Qwen3_KI_Joint_Training_Behavior_code_joint_attn_fullrobotwin_12may",
            config=vars(args),
            init_kwargs={"wandb": {"name": args.wandb_name or "ki_run"}},
        )

    model.train()
    progress_bar = tqdm(
        total=args.max_steps,
        disable=not accelerator.is_main_process,
        desc="KI Training",
        initial=global_step,
    )

    # Warm up DataLoader workers so step 1 timing reflects actual training speed.
    if accelerator.is_main_process:
        logger.info("Warming up DataLoader workers...")
    _wu = iter(train_loader)
    next(_wu, None)
    del _wu

    # ---- per-operation profiler (activated by --profile_steps N) ----
    _prof = _StepProfiler(enabled=args.profile_steps > 0)
    _prof_total_mb = 0
    _prof_iter_end_t: float = time.perf_counter()   # used to measure dataload gap

    iter_t0 = time.time()
    while global_step < args.max_steps:
        for batch_idx, batch in enumerate(train_loader):
            # Profiler: time the DataLoader blocking gap (how long main thread
            # waited for the next batch; 0 = prefetch is keeping up).
            if _prof.enabled:
                _prof.add("dataload", time.perf_counter() - _prof_iter_end_t)
            _accum_modules = [model, mixed_transform, action_expert]
            with accelerator.accumulate(*_accum_modules):
                if not batch:
                    # Enter-and-skip: the accumulate context IS entered so both
                    # ranks keep their gradient-accumulation counter in sync.
                    # No backward runs, so no optimizer update for this window.
                    # (find_unused_parameters=True handles asymmetric parameter
                    # usage across ranks; this branch fires only if all samples
                    # in a batch were degenerate, which is extremely rare.)
                    continue
                _prof.tick("h2d")  # start: H2D transfer + field pops + kv reset + mask build
                batch = {
                    k: (v.to(accelerator.device) if hasattr(v, "to") else v)
                    for k, v in batch.items()
                }
                # Pop KI-specific fields so HF model.forward doesn't see them.
                action_traj = batch.pop("action_trajectory", None)
                has_action = batch.pop("has_action")
                emb_ids = batch.pop("embodiment_id", None)
                batch.pop("current_state", None)  # raw state(t); only needed at inference

                kv_capture.reset()
                _prof.tick("model_fwd")  # end h2d/prep, start VLM forward

                outputs = model(**batch)
                vlm_loss = (
                    outputs.loss
                    if outputs.loss is not None
                    else torch.tensor(0.0, device=accelerator.device)
                )
                _prof.tick("kv_ops")  # end model_fwd, start KV stack+mrope

                expert_module = accelerator.unwrap_model(action_expert)

                rows_with_action = has_action.bool()
                # Always stack KVs — model forward always runs so capture is valid.
                K_stack, V_stack = kv_capture.stack()  # [L, B, S, kv_dim] pre-`k_norm` pre-RoPE

                # Scenario-2 / B1K parity: reproduce Qwen's post-`k_norm` post-RoPE K
                # on the captured pre-norm stack (verified bit-equivalent by
                # scripts/test_mrope_consistency.py). This must run BEFORE the
                # cross-layer KVMixedLayerTransform because k_norm is non-linear and
                # per-layer. V is left untouched (Qwen3VL has no V normalization or RoPE).
                cos_vlm, sin_vlm = kv_capture.cos_sin()
                K_stack = apply_mrope_to_k_stack(
                    K_stack=K_stack,
                    k_norms=kv_capture.k_norms,
                    cos=cos_vlm.to(dtype=K_stack.dtype),
                    sin=sin_vlm.to(dtype=K_stack.dtype),
                    num_kv_heads=expert_module.num_kv_heads,
                    head_dim=expert_module.head_dim,
                )
                _prof.tick("action_expert")  # end kv_ops, start mixed_transform+FM

                # Effective prefix length for action MROPE: full non-padded length.
                prefix_lens_full = batch["attention_mask"].sum(dim=-1).long()  # [B]

                if action_traj is not None and rows_with_action.any():
                    # Slice to has_action rows along batch dim.
                    idx = rows_with_action.nonzero(as_tuple=True)[0]
                    K_sel = K_stack.index_select(1, idx)
                    V_sel = V_stack.index_select(1, idx)
                    mixed_cond = mixed_transform((K_sel, V_sel))

                    attn_mask = batch["attention_mask"].index_select(0, idx)

                    sel_emb_ids = (
                        emb_ids.index_select(0, idx) if emb_ids is not None else None
                    )

                    # Action MROPE: per-sample positions [prefix_len + offset]_3
                    # (text-style, all 3 channels equal — see src/qwen_mrope.py docstring).
                    sel_prefix_lens = prefix_lens_full.index_select(0, idx)
                    action_pids = build_action_mrope_position_ids(
                        prefix_len=sel_prefix_lens,
                        chunk_size=args.chunk_size,
                        batch=idx.numel(),
                        device=accelerator.device,
                    )
                    cos_act, sin_act = compute_action_cos_sin(
                        kv_capture.rotary_emb, action_pids, ref_tensor=K_sel[0],
                    )

                    action_loss = expert_module.compute_loss(
                        action_traj.index_select(0, idx).to(dtype=torch.bfloat16),
                        mixed_cond=mixed_cond,
                        cos_act=cos_act.to(dtype=torch.bfloat16),
                        sin_act=sin_act.to(dtype=torch.bfloat16),
                        num_samples=args.num_fm_samples,
                        attention_mask=attn_mask,
                        embodiment_id=sel_emb_ids,
                    )
                else:
                    # No action rows on this rank. Run a cheap dummy forward through
                    # mixed_transform and action_expert so the backward graph structure
                    # is identical to the real path and DDP all-reduce buckets fill in
                    # the same NCCL order on both ranks.
                    mixed_cond_dummy = mixed_transform(
                        (K_stack[:, :1], V_stack[:, :1])  # single-row slice
                    )
                    dummy_pids = build_action_mrope_position_ids(
                        prefix_len=prefix_lens_full[:1],
                        chunk_size=args.chunk_size,
                        batch=1,
                        device=accelerator.device,
                    )
                    cos_act_d, sin_act_d = compute_action_cos_sin(
                        kv_capture.rotary_emb, dummy_pids, ref_tensor=K_stack[0, :1],
                    )
                    # Synthetic embodiment_id keeps generate_noise's tensor graph
                    # identical to the real path (noise_cholesky_stack lookup +
                    # einsum). Without it, ranks without action rows produce a
                    # different autograd graph than ranks with action rows, and
                    # DDP all-reduce buckets diverge.
                    dummy_emb_id = torch.zeros(
                        1, dtype=torch.long, device=accelerator.device
                    )
                    action_loss = expert_module.compute_loss(
                        torch.zeros(
                            1, args.chunk_size, args.action_dim,
                            device=accelerator.device, dtype=torch.bfloat16,
                        ),
                        mixed_cond=mixed_cond_dummy,
                        cos_act=cos_act_d.to(dtype=torch.bfloat16),
                        sin_act=sin_act_d.to(dtype=torch.bfloat16),
                        num_samples=1,  # minimal; result is zeroed below
                        attention_mask=batch["attention_mask"][:1],
                        embodiment_id=dummy_emb_id,
                    ) * 0.0  # zero contribution; same backward graph as real path

                raw_action = action_loss.detach().clone()
                vlm_w = vlm_loss * args.text_loss_weight
                act_w = action_loss * args.action_loss_weight
                loss = vlm_w + act_w
                # Profiler: separate sync vs non-sync backward (sync includes DDP allreduce)
                _prof.tick("backward_sync" if accelerator.sync_gradients else "backward_nosync")
                accelerator.backward(loss)
                _prof.tock()  # end backward segment

                grad_norm = torch.tensor(0.0, device=accelerator.device)
                vlm_grad_norm = torch.tensor(0.0, device=accelerator.device)
                action_grad_norm = torch.tensor(0.0, device=accelerator.device)
                if accelerator.sync_gradients:
                    _prof.tick("clip_and_opt")  # start: clip + optimizer step

                    # pre-clip sub-group norms (tracking only, not used for clipping)
                    vlm_grad_norm = torch.nn.utils.clip_grad_norm_(
                        list(model.parameters()), float("inf")
                    )
                    action_grad_norm = torch.nn.utils.clip_grad_norm_(
                        list(action_expert.parameters()) + list(mixed_transform.parameters()),
                        float("inf"),
                    )

                    _clip_params = (
                        list(model.parameters())
                        + list(mixed_transform.parameters())
                        + list(action_expert.parameters())
                    )
                    grad_norm = accelerator.clip_grad_norm_(
                        _clip_params, args.max_grad_norm
                    )
                    if grad_norm is None:
                        grad_norm = torch.tensor(0.0, device=accelerator.device)

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    _prof.tock()  # end clip_and_opt (sync step)

            # Profiler: record when this iteration ended so next iter can measure
            # the DataLoader blocking gap. Must be OUTSIDE the accumulate context.
            _prof_total_mb += 1
            _prof_iter_end_t = time.perf_counter()

            if accelerator.sync_gradients:
                torch.cuda.empty_cache()  # once per grad step, not per microbatch
                global_step += 1
                progress_bar.update(1)

                # Print profiler report after the requested number of grad steps.
                if _prof.enabled and global_step >= args.profile_steps:
                    _prof.report(
                        rank=accelerator.process_index,
                        n_grad_steps=global_step,
                        n_total_mb=_prof_total_mb,
                    )
                    accelerator.end_training()
                    return

                if accelerator.is_main_process and global_step % args.log_freq == 0:
                    n_act = int(rows_with_action.sum().item())
                    gn = grad_norm.item()
                    logs = {
                        "train/total_loss":                  float(loss.detach().item()),
                        "train/vlm_ce_loss":                 float(vlm_loss.detach().item()),
                        "train/flow_matching_loss":          float(raw_action.item()),
                        "train/vlm_ce_loss_weighted":        float(vlm_w.detach().item()),
                        "train/flow_matching_loss_weighted": float(act_w.detach().item()),
                        "train/has_action_count": n_act,
                        "train/grad_norm": gn,
                        "train/grad_norm_vlm": float(vlm_grad_norm.detach().item()),
                        "train/grad_norm_action_expert": float(action_grad_norm.detach().item()),
                        "train/lr_action": optimizer.param_groups[0]["lr"],
                        "train/lr_vision": optimizer.param_groups[1]["lr"],
                        "train/lr_vlm": optimizer.param_groups[2]["lr"],
                        "train/global_step": global_step,
                    }
                    if args.use_wandb:
                        accelerator.log(logs, step=global_step)
                    if global_step % max(1, args.print_freq) == 0:
                        it_time = time.time() - iter_t0
                        print(
                            f"Step {global_step} | total {logs['train/total_loss']:.4f} | "
                            f"vlm {logs['train/vlm_ce_loss']:.4f} | "
                            f"fm {logs['train/flow_matching_loss']:.4f} | "
                            f"has_act {n_act}/{int(has_action.numel())} | "
                            f"grad {gn:.2f} | "
                            f"lr(a/vis/vlm) "
                            f"{logs['train/lr_action']:.2e}/"
                            f"{logs['train/lr_vision']:.2e}/"
                            f"{logs['train/lr_vlm']:.2e} | "
                            f"it {it_time:.2f}s",
                            flush=True,
                        )
                        iter_t0 = time.time()

                if global_step % args.save_steps == 0:
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        save_path = os.path.join(
                            args.output_dir, f"checkpoint-{global_step}"
                        )
                        accelerator.save_state(save_path)
                        torch.save(
                            accelerator.unwrap_model(action_expert).state_dict(),
                            os.path.join(save_path, "action_expert.pth"),
                        )
                        torch.save(
                            accelerator.unwrap_model(mixed_transform).state_dict(),
                            os.path.join(save_path, "mixed_transform.pth"),
                        )
                        torch.save(
                            scheduler.state_dict(),
                            os.path.join(save_path, "scheduler_state.pt"),
                        )
                        import json
                        with open(os.path.join(save_path, TRAINING_METADATA_FILENAME), "w") as _f:
                            json.dump(_build_training_metadata(args, expert_layers), _f, indent=2)
                        logger.info(f"Saved checkpoint at {save_path}")
                    accelerator.wait_for_everyone()

                # Validation loop
                if val_loader is not None and global_step % args.val_steps == 0:
                    model.eval()
                    val_total, val_vlm, val_fm = 0.0, 0.0, 0.0
                    val_batches_seen = 0
                    val_iter = iter(val_loader)
                    with torch.no_grad():
                        for _ in range(args.val_batches):
                            vbatch = next(val_iter, None)
                            if not vbatch:
                                break
                            vbatch = {
                                k: (v.to(accelerator.device) if hasattr(v, "to") else v)
                                for k, v in vbatch.items()
                            }
                            v_action_traj = vbatch.pop("action_trajectory", None)
                            v_has_action  = vbatch.pop("has_action")
                            v_emb_ids     = vbatch.pop("embodiment_id", None)
                            vbatch.pop("current_state", None)

                            kv_capture.reset()
                            v_outputs = model(**vbatch)
                            v_vlm_loss = v_outputs.loss if v_outputs.loss is not None else torch.tensor(0.0, device=accelerator.device)

                            v_act_loss = torch.tensor(0.0, device=accelerator.device, dtype=torch.bfloat16)
                            v_rows = v_has_action.bool()
                            if v_action_traj is not None and v_rows.any():
                                vK, vV = kv_capture.stack()
                                # Reproduce Qwen's post-`k_norm` post-RoPE K (Scenario-2 parity).
                                v_cos_vlm, v_sin_vlm = kv_capture.cos_sin()
                                _expert = accelerator.unwrap_model(action_expert)
                                vK = apply_mrope_to_k_stack(
                                    K_stack=vK,
                                    k_norms=kv_capture.k_norms,
                                    cos=v_cos_vlm.to(dtype=vK.dtype),
                                    sin=v_sin_vlm.to(dtype=vK.dtype),
                                    num_kv_heads=_expert.num_kv_heads,
                                    head_dim=_expert.head_dim,
                                )
                                v_idx = v_rows.nonzero(as_tuple=True)[0]
                                v_mixed = mixed_transform((vK.index_select(1, v_idx), vV.index_select(1, v_idx)))
                                v_attn_mask = vbatch["attention_mask"].index_select(0, v_idx)
                                v_prefix_lens = vbatch["attention_mask"].sum(dim=-1).long().index_select(0, v_idx)
                                v_action_pids = build_action_mrope_position_ids(
                                    prefix_len=v_prefix_lens,
                                    chunk_size=args.chunk_size,
                                    batch=v_idx.numel(),
                                    device=accelerator.device,
                                )
                                v_cos_act, v_sin_act = compute_action_cos_sin(
                                    kv_capture.rotary_emb, v_action_pids, ref_tensor=vK[0],
                                )
                                v_act_loss = _expert.compute_loss(
                                    v_action_traj.index_select(0, v_idx).to(dtype=torch.bfloat16),
                                    mixed_cond=v_mixed,
                                    cos_act=v_cos_act.to(dtype=torch.bfloat16),
                                    sin_act=v_sin_act.to(dtype=torch.bfloat16),
                                    num_samples=args.num_fm_samples,
                                    attention_mask=v_attn_mask,
                                    embodiment_id=v_emb_ids.index_select(0, v_idx) if v_emb_ids is not None else None,
                                )

                            v_loss = (
                                v_vlm_loss * args.text_loss_weight
                                + v_act_loss * args.action_loss_weight
                            )
                            val_total += float(v_loss.item())
                            val_vlm   += float(v_vlm_loss.item())
                            val_fm    += float(v_act_loss.item())
                            val_batches_seen += 1

                    model.train()
                    if val_batches_seen > 0 and accelerator.is_main_process:
                        n = val_batches_seen
                        val_logs = {
                            "val/total_loss":         val_total / n,
                            "val/vlm_ce_loss":        val_vlm   / n,
                            "val/flow_matching_loss": val_fm    / n,
                        }
                        if args.use_wandb:
                            accelerator.log(val_logs, step=global_step)
                        print(
                            f"[VAL] step={global_step} | total {val_logs['val/total_loss']:.4f} | "
                            f"vlm {val_logs['val/vlm_ce_loss']:.4f} | "
                            f"fm {val_logs['val/flow_matching_loss']:.4f}",
                            flush=True,
                        )
                    accelerator.wait_for_everyone()

                if global_step >= args.max_steps:
                    break

        # epoch boundary — IterableDataset is infinite; just continue

    if accelerator.is_main_process:
        logger.info("KI training complete.")
    accelerator.end_training()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    # Paths
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--subtask_data_root", type=str, required=True)
    p.add_argument("--web_data_root", type=str, required=True)
    p.add_argument(
        "--action_data_root",
        type=str,
        default=None,
        help="Optional action-only stream; pass --action_weight 0 to disable.",
    )
    p.add_argument("--output_dir", type=str, default="./checkpoints_ki")
    p.add_argument("--resume_from_checkpoint", type=str, default=None)

    # Mix weights
    p.add_argument("--subtask_weight", type=float, default=0.45)
    p.add_argument("--action_weight", type=float, default=0.0)
    p.add_argument("--web_weight", type=float, default=0.40)
    p.add_argument(
        "--subtask_child_weights",
        type=str,
        default="",
        help='Comma list "name=weight,..." overriding default split.',
    )
    p.add_argument("--action_child_weights", type=str, default="")
    p.add_argument("--web_child_weights", type=str, default="")

    # Loss weights
    p.add_argument("--text_loss_weight", type=float, default=0.5)
    p.add_argument("--action_loss_weight", type=float, default=1.0)
    p.add_argument("--num_fm_samples", type=int, default=1)

    # LRs (3 param groups)
    p.add_argument("--lr_action", type=float, default=2.5e-5)
    p.add_argument("--lr_vision", type=float, default=1e-5)
    p.add_argument("--lr_vlm", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_steps", type=int, default=600)
    p.add_argument("--max_steps", type=int, default=30000)
    p.add_argument("--max_grad_norm", type=float, default=1.0)

    # Data / model dims
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max_seq_length", type=int, default=2048)
    p.add_argument("--buffer_size", type=int, default=100)
    p.add_argument("--val_split_ratio", type=float, default=0.05)
    p.add_argument("--val_steps", type=int, default=500, help="Run validation every N gradient steps.")
    p.add_argument("--val_batches", type=int, default=20, help="Number of val batches per validation run.")
    p.add_argument(
        "--chunk_size",
        type=int,
        default=30,
        help="Action chunk length (must match expert pos_emb).",
    )
    p.add_argument("--action_dim", type=int, default=14)
    p.add_argument("--num_expert_layers", type=int, default=None)

    # Per-embodiment Cholesky / correlated noise routing
    p.add_argument(
        "--embodiment_id_map",
        type=str,
        default="",
        help='Comma list "name=int_id,...". Maps dataset basename to '
        "embodiment_id used for per-embodiment Cholesky lookup. "
        "Order MUST match --embodiment_cholesky_paths. "
        'Example: "Robotwin=0,Cobot_magic_dataset=1,Split_aloha_dataset=2"',
    )
    p.add_argument(
        "--embodiment_cholesky_paths",
        type=str,
        default="",
        help='Comma list "name=path_to_cholesky.npy,...". Order in this '
        "spec defines the embodiment id (id 0 = first key, etc.). "
        "When empty, falls back to legacy single-Cholesky / pooled load_stats().",
    )
    p.add_argument(
        "--cholesky_shrink_beta",
        type=float,
        default=0.5,
        help="Shrinkage β when loading per-emb stack: Σ_reg = β·Σ + (1-β)·I, "
        "then re-Cholesky. 1.0 to skip (use the saved L as-is).",
    )

    # Misc
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--use_flash_attention", action="store_true")
    p.add_argument("--use_linear_patch", action="store_true")
    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--use_image_augmentation", action="store_true")
    # [SHORT-RUN] Subdir under each dataset root where delta_mu/sigma stats live.
    # Full training: leave as default "norm_stats_delta".
    # Short run: set to "norm_stats_delta_shortrun" via train_full_training_short_run.sh.
    p.add_argument("--norm_stats_subdir", type=str, default="norm_stats_delta",
                   help="Subdirectory under each dataset root for delta_mu/sigma stats.")
    p.add_argument("--wandb_name", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log_freq", type=int, default=1)
    p.add_argument("--print_freq", type=int, default=1)
    p.add_argument(
        "--profile_steps",
        type=int,
        default=0,
        help=(
            "Run CUDA-synchronised per-operation profiling for this many gradient "
            "steps then print a ranked breakdown and exit. 0 = disabled. "
            "Recommended: 5 (covers ~80 microbatches, ~1 min)."
        ),
    )
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--start_episode", type=int, default=None, help="Filter out episodes before this index (inclusive).")
    p.add_argument("--end_episode", type=int, default=None, help="Filter out episodes after this index (inclusive).")

    args = p.parse_args()
    train(args)
