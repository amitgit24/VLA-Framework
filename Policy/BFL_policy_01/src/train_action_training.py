#!/usr/bin/env python3
"""
Optimized Training Script v2 - Fixed Loop, Path, and Action Tokens
"""

import os
import argparse
import torch
import time  # Added for timing
# import torch.multiprocessing as mp
# try:
#     mp.set_start_method('spawn', force=True)
# except RuntimeError:
#     pass

import logging
from pathlib import Path
from datetime import datetime

from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed
from transformers import (
    AutoProcessor,
    PreTrainedTokenizerFast,
    get_cosine_schedule_with_warmup,
)
from tqdm.auto import tqdm

# Import new data loader
from dataset_robotwin_action_training import create_processed_dataloader, create_dummy_batch
from tokenizer.action_processor import UniversalActionProcessor
from action_expert import KVMixedLayerTransform, FlowMatchingActionExpert
from kv_capture import KVCapture
from qwen_mrope import (
    apply_mrope_to_k_stack,
    build_action_mrope_position_ids,
    compute_action_cos_sin,
)
import torch.nn.functional as F

# File-based logging
file_handler = logging.FileHandler("train.log")
console_handler = logging.StreamHandler()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[file_handler, console_handler],
)
logger = logging.getLogger(__name__)


def _write_training_info(args):
    info_path = os.path.join(args.output_dir, "info_training.txt")
    with open(info_path, "w") as f:
        f.write("=== Training Information ===\n")
        f.write(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        if args.description:
            f.write(f"Description: {args.description}\n")
        f.write("\n--- Hyperparameters & Details ---\n")
        for k, v in sorted(vars(args).items()):
            f.write(f"{k}: {v}\n")


def _update_resume_info(args):
    info_path = os.path.join(args.output_dir, "info_training.txt")
    if not os.path.exists(info_path):
        return

    with open(info_path, "r") as f:
        content = f.read()
    resume_count = content.count("Resume #") + 1

    with open(info_path, "a") as f:
        f.write(f"\n=== Resume #{resume_count:02d} ===\n")
        f.write(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Resumed from: {args.resume_from_checkpoint}\n")
        if args.description:
            f.write(f"Description: {args.description}\n")


def _load_checkpoint_with_reshape(
    model, optimizer, scheduler, accelerator, checkpoint_path
):
    """
    Shape-aware checkpoint loader. Handles Conv3d ↔ Linear weight reshape automatically.
    Works in both directions:
      - Conv3d checkpoint → Linear-patched model  (first run with --use_linear_patch)
      - Linear checkpoint → Conv3d model           (reverting to original training)
      - Same → Same                                (normal resume, no reshape needed)
    Also correctly reshapes Adam exp_avg / exp_avg_sq for changed parameters.
    """
    from safetensors.torch import load_file

    checkpoint_path = os.path.abspath(checkpoint_path)
    model_file = os.path.join(checkpoint_path, "model.safetensors")

    # ── Model weights ─────────────────────────────────────────────────────────
    if not os.path.exists(model_file):
        if accelerator.is_main_process:
            logger.warning(
                "[CKPT LOAD] model.safetensors not found; using accelerator.load_state()"
            )
        try:
            accelerator.load_state(checkpoint_path)
        except Exception as e:
            logger.warning(f"[CKPT LOAD] accelerator.load_state() failed: {e}")
        return

    saved_sd = load_file(model_file, device="cpu")
    unwrapped = accelerator.unwrap_model(model)
    current_sd = unwrapped.state_dict()

    reshaped_keys = []
    merged_sd = {}
    for key, saved_tensor in saved_sd.items():
        if key not in current_sd:
            merged_sd[key] = saved_tensor  # let strict=False drop it
            continue
        cur = current_sd[key]
        if saved_tensor.shape == cur.shape:
            merged_sd[key] = saved_tensor
        elif saved_tensor.numel() == cur.numel():
            # Same number of elements → lossless reshape (handles both directions)
            merged_sd[key] = saved_tensor.reshape(cur.shape)
            reshaped_keys.append((key, saved_tensor.shape, cur.shape))
        else:
            # Genuinely incompatible element counts — skip and warn
            if accelerator.is_main_process:
                logger.warning(
                    f"[CKPT LOAD] '{key}' has {saved_tensor.numel()} vs {cur.numel()} elements — cannot reshape, skipping."
                )

    missing, unexpected = unwrapped.load_state_dict(merged_sd, strict=False)
    if accelerator.is_main_process:
        for k, old_sh, new_sh in reshaped_keys:
            logger.info(f"[CKPT LOAD] Reshaped '{k}': {list(old_sh)} → {list(new_sh)}")
        if missing:
            logger.warning(f"[CKPT LOAD] Missing keys in checkpoint: {missing}")
        logger.info(
            f"[CKPT LOAD] Model loaded ({len(reshaped_keys)} weight(s) reshaped, {len(missing)} missing)."
        )

    # ── Optimizer state ───────────────────────────────────────────────────────
    opt_file = os.path.join(checkpoint_path, "optimizer.bin")
    if os.path.exists(opt_file):
        try:
            opt_state = torch.load(opt_file, map_location="cpu", weights_only=False)

            # Build param_index → current shape map (after any patch/revert)
            param_shapes = {
                idx: p.shape for idx, (_, p) in enumerate(unwrapped.named_parameters())
            }
            # Identify indices whose saved shape differs from current shape
            reshaped_param_indices = {
                idx
                for idx, (name, p) in enumerate(unwrapped.named_parameters())
                if name in saved_sd
                and saved_sd[name].shape != p.shape
                and saved_sd[name].numel() == p.numel()
            }

            for idx in reshaped_param_indices:
                if idx not in opt_state.get("state", {}):
                    continue
                target_shape = param_shapes[idx]
                for moment in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if moment in opt_state["state"][idx]:
                        try:
                            opt_state["state"][idx][moment] = opt_state["state"][idx][
                                moment
                            ].reshape(target_shape)
                        except RuntimeError:
                            # Reshape failed — delete so Adam re-initialises to zero
                            del opt_state["state"][idx][moment]

            optimizer.load_state_dict(opt_state)
            if accelerator.is_main_process:
                logger.info(
                    f"[CKPT LOAD] Optimizer loaded ({len(reshaped_param_indices)} moment tensor(s) reshaped)."
                )
        except Exception as e:
            if accelerator.is_main_process:
                logger.warning(
                    f"[CKPT LOAD] Optimizer load failed: {e}. Optimizer starts fresh (LR schedule preserved)."
                )

    # ── Scheduler state ───────────────────────────────────────────────────────
    sched_file = os.path.join(checkpoint_path, "scheduler.bin")
    if os.path.exists(sched_file):
        try:
            scheduler.load_state_dict(
                torch.load(sched_file, map_location="cpu", weights_only=False)
            )
            if accelerator.is_main_process:
                logger.info("[CKPT LOAD] Scheduler state loaded.")
        except Exception as e:
            if accelerator.is_main_process:
                logger.warning(f"[CKPT LOAD] Scheduler load failed: {e}")


def _save_checkpoint_conv3d_compat(save_path, unwrapped_model, accelerator):
    """
    Post-process model.safetensors after accelerator.save_state() to store
    patch_embed.proj.weight in Conv3d format [out, in, T, H, W] instead of
    Linear [out, in*T*H*W]. This makes every checkpoint loadable with the
    standard from_pretrained() API (inference, custom chat, external tools).
    The optimizer.bin is NOT touched — it stays in Linear format which is
    correct for training resume with --use_linear_patch.
    """
    from safetensors.torch import load_file, save_file

    model_file = os.path.join(save_path, "model.safetensors")
    if not os.path.exists(model_file):
        if accelerator.is_main_process:
            logger.warning(
                f"[SAVE COMPAT] model.safetensors not found at {save_path}, skipping reshape."
            )
        return

    # Get Conv3d target shape from vision config
    vis_model = None
    if hasattr(unwrapped_model, "model") and hasattr(unwrapped_model.model, "visual"):
        vis_model = unwrapped_model.model.visual
    elif hasattr(unwrapped_model, "visual"):
        vis_model = unwrapped_model.visual

    if vis_model is None:
        if accelerator.is_main_process:
            logger.warning(
                "[SAVE COMPAT] Could not locate vision model config, skipping reshape."
            )
        return

    cfg = vis_model.config
    conv3d_shape = (
        cfg.hidden_size,
        cfg.in_channels,
        cfg.temporal_patch_size,
        cfg.patch_size,
        cfg.patch_size,
    )

    saved_sd = load_file(model_file, device="cpu")
    reshaped = False
    for key in list(saved_sd.keys()):
        if "patch_embed.proj.weight" in key and saved_sd[key].ndim == 2:
            saved_sd[key] = saved_sd[key].reshape(conv3d_shape)
            reshaped = True

    if reshaped:
        save_file(saved_sd, model_file)
        if accelerator.is_main_process:
            logger.info(
                f"[SAVE COMPAT] patch_embed.proj.weight reshaped to Conv3d {conv3d_shape} "
                f"in {model_file} — checkpoint is from_pretrained() compatible."
            )


def evaluate(
    model,
    val_loader,
    kv_capture,
    mixed_transform,
    action_expert,
    accelerator,
    max_batches=50,
):
    """
    Validation loop: computes action expert flow-matching loss (not VLM text loss).
    Mirrors the training forward: VLM K/V capture → mixed_transform → expert.compute_loss.
    """
    model.eval()
    total_loss = torch.tensor(0.0, device=accelerator.device)
    num_batches = 0

    logger.info(f"Running evaluation on {max_batches} batches...")

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= max_batches:
                break
            if batch is None:
                continue

            continuous_actions = batch.pop("continuous_actions", None)
            if continuous_actions is None:
                continue
            continuous_actions = continuous_actions.to(accelerator.device)

            # VLM forward (backbone only — same as training)
            batch.pop("labels", None)
            kv_capture.reset()
            (model.module.model if hasattr(model, "module") else model.model)(**batch)

            K_stack, V_stack = kv_capture.stack()
            cos_vlm, sin_vlm = kv_capture.cos_sin()

            expert_module = (
                action_expert.module
                if hasattr(action_expert, "module")
                else action_expert
            )
            # Reproduce Qwen's post-`k_norm` post-RoPE K (Scenario-2 parity).
            K_stack = apply_mrope_to_k_stack(
                K_stack=K_stack,
                k_norms=kv_capture.k_norms,
                cos=cos_vlm.to(dtype=K_stack.dtype),
                sin=sin_vlm.to(dtype=K_stack.dtype),
                num_kv_heads=expert_module.num_kv_heads,
                head_dim=expert_module.head_dim,
            )
            mixed_cond = mixed_transform((K_stack, V_stack))

            attn_mask = batch.get("attention_mask")
            B = continuous_actions.shape[0]
            prefix_lens = (
                attn_mask.sum(dim=-1).long()
                if attn_mask is not None
                else torch.full((B,), K_stack.shape[2], device=K_stack.device, dtype=torch.long)
            )
            action_pids = build_action_mrope_position_ids(
                prefix_len=prefix_lens,
                chunk_size=expert_module.chunk_size,
                batch=B,
                device=accelerator.device,
            )
            cos_act, sin_act = compute_action_cos_sin(
                kv_capture.rotary_emb, action_pids, ref_tensor=K_stack[0],
            )

            action_loss = expert_module.compute_loss(
                continuous_actions.to(dtype=torch.bfloat16),
                mixed_cond=mixed_cond,
                cos_act=cos_act.to(dtype=torch.bfloat16),
                sin_act=sin_act.to(dtype=torch.bfloat16),
                num_samples=1,
                attention_mask=attn_mask,
            )

            total_loss += action_loss.detach().float()
            num_batches += 1

    model.train()

    if num_batches > 0:
        avg_loss = total_loss / num_batches
        avg_loss = accelerator.gather(avg_loss).mean().item()
        return avg_loss
    return 0.0


def train(args):
    with open("heartbeat.txt", "a") as f:
        f.write(f"[{datetime.now()}] PID {os.getpid()} - train() started\n")
    set_seed(args.seed)

    from accelerate import InitProcessGroupKwargs, DataLoaderConfiguration
    from datetime import timedelta

    from accelerate import DistributedDataParallelKwargs

    # static_graph=True is INCOMPATIBLE with gradient accumulation: accelerator.accumulate()
    # puts the DDP modules in no_sync() for the non-boundary micro-steps, which violates
    # static_graph's "identical graph every backward" contract and triggers
    # `expect_autograd_hooks_ INTERNAL ASSERT FAILED` (reducer.cpp). The dummy-batch fallback
    # also runs a different (VLM-only) graph than a real step. So we use
    # find_unused_parameters=True / static_graph=False in BOTH modes.
    ddp_kwargs = DistributedDataParallelKwargs(
        find_unused_parameters=True, static_graph=False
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

    if accelerator.is_main_process and not args.resume_from_checkpoint:
        _write_training_info(args)

    if accelerator.is_main_process:
        logger.info("=" * 60)
        logger.info("Training Configuration (v2)")
        logger.info(f"  Model Path: {args.model_path}")
        logger.info(f"  Batch Size: {args.batch_size} x {accelerator.num_processes}")
        logger.info("=" * 60)

    # 1. Load Processor
    model_path = os.path.abspath(args.model_path)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    # 2. Setup Action Tokens
    # NOTE: Bypass ProcessorMixin.from_pretrained() — it fails inside accelerate worker
    # subprocesses because (a) CWD is not src/ so the relative "tokenizer" path breaks,
    # and (b) the auto_map points to a local module not on the worker sys.path.
    # Instead: load tokenizer.json directly via PreTrainedTokenizerFast (no sentencepiece
    # needed) and read hyper-params from processor_config.json.
    import json as _json

    action_processor = None
    action_tok_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "tokenizer"
    )
    if os.path.exists(action_tok_path):
        try:
            _tok_json = os.path.join(action_tok_path, "tokenizer.json")
            _proc_cfg = os.path.join(action_tok_path, "processor_config.json")

            _bpe_tok = PreTrainedTokenizerFast(
                tokenizer_file=_tok_json,
                clean_up_tokenization_spaces=False,
            )
            with open(_proc_cfg) as _f:
                _cfg = _json.load(_f)

            action_processor = UniversalActionProcessor(
                bpe_tokenizer=_bpe_tok,
                scale=_cfg.get("scale", 10),
                vocab_size=_cfg.get("vocab_size", 2048),
                min_token=_cfg.get("min_token", 0),
                action_dim=_cfg.get("action_dim"),
                time_horizon=_cfg.get("time_horizon"),
            )
            logger.info(
                f"✓ Action processor loaded (vocab={_cfg.get('vocab_size', 2048)}, "
                f"scale={_cfg.get('scale', 10)}, min_token={_cfg.get('min_token', 0)})"
            )
        except Exception as e:
            logger.error(f"Failed to setup action tokens: {e}")

    # 3. Create Dataloader (Workers get the updated processor)
    # 3a. Train Loader (85%)
    train_loader = create_processed_dataloader(
        base_path=args.data_path,
        processor=processor,
        action_processor=action_processor,
        batch_size=args.batch_size,
        num_workers=args.workers,
        frames_per_episode=args.frames_per_episode,
        max_seq_length=args.max_seq_length,
        rank=accelerator.process_index,
        world_size=accelerator.num_processes,
        buffer_size=args.buffer_size,
        split="train",
        val_ratio=args.val_split_ratio,
        start_episode=args.start_episode,
        end_episode=args.end_episode,
        # [REVERTIBLE: A6 instruction-dropout — 2026-05-01]
        instruction_dropout_rate=args.instruction_dropout_rate,
        subtask_dropout_rate=args.subtask_dropout_rate,
        state_dropout_rate=args.state_dropout_rate,
    )

    # 3b. Validation Loader (15%)
    val_loader = create_processed_dataloader(
        base_path=args.data_path,
        processor=processor,
        action_processor=action_processor,
        batch_size=args.batch_size,
        num_workers=max(1, args.workers // 2),  # Use fewer workers for val
        frames_per_episode=args.frames_per_episode,
        max_seq_length=args.max_seq_length,
        rank=accelerator.process_index,
        world_size=accelerator.num_processes,
        buffer_size=args.val_buffer_size,
        split="val",
        val_ratio=args.val_split_ratio,
        start_episode=args.start_episode,
        end_episode=args.end_episode,
    )

    # 4. Load Model
    try:
        from transformers import Qwen3VLForConditionalGeneration
    except ImportError:
        logger.error("Qwen3VLForConditionalGeneration not found.")
        raise

    model_kwargs = {"torch_dtype": torch.bfloat16, "trust_remote_code": True}
    if args.use_flash_attention:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, **model_kwargs)

    # --- MODIFIED BY OPENCODE: Instantiate Action Expert ---
    # Behaviour-faithful (option 2): we mix the per-layer K and V tensors
    # captured via forward hooks on each Qwen3-VL decoder layer's
    # self_attn.k_proj / v_proj — see [src/kv_capture.py].
    # Layer count = number of decoder blocks (NOT +1 for embedding output).
    text_cfg = getattr(model.config, "text_config", model.config)
    num_layers = getattr(text_cfg, "num_hidden_layers", 28)
    hidden_size = getattr(text_cfg, "hidden_size", 2048)
    num_kv_heads = getattr(text_cfg, "num_key_value_heads", 8)
    head_dim = getattr(text_cfg, "head_dim", 128)
    kv_dim = num_kv_heads * head_dim  # Qwen3-VL: 8 × 128 = 1024

    # Register K/V capture hooks on the frozen VLM. The inner backbone is
    # `model.model` (Qwen3VLModel); KVCapture walks down to language_model.layers.
    inner_model = model.module.model if hasattr(model, "module") else model.model
    kv_capture = KVCapture(inner_model)
    if kv_capture.num_layers != num_layers:
        logger.warning(
            f"KVCapture found {kv_capture.num_layers} layers, config says "
            f"{num_layers}. Using captured count."
        )
        num_layers = kv_capture.num_layers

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

    # Scenario-2 (B1K joint-attention parity): head geometry matches Qwen3-VL-2B
    # (16 Q-heads × 128, 8 KV-heads × 128, GQA 2:1). cond_proj_k/v dropped —
    # VLM K/V is consumed directly via src/qwen_mrope.py:apply_mrope_to_k_stack
    # and KVMixedLayerTransform. MLP intermediate bumped 2304 → 2816 to keep
    # param budget close to the previous design.
    action_expert = FlowMatchingActionExpert(
        action_dim=14,
        chunk_size=30,
        hidden_dim=768,
        num_layers=expert_layers,
        num_q_heads=16,
        num_kv_heads=8,
        head_dim=128,
        mlp_dim=2304,        # must match train_full_training.py for checkpoint hand-off
        time_cond_dim=256,
    ).to(accelerator.device)

    action_expert.time_beta_alpha = float(args.time_beta_alpha)
    action_expert.time_beta_beta = float(args.time_beta_beta)
    logger.info(
        "[time sampler] Beta(%.2f, %.2f)",
        action_expert.time_beta_alpha,
        action_expert.time_beta_beta,
    )

    # Load correlation matrix
    try:
        # norm_stats_delta/ matches the KI dataset convention so the same pre-computed
        # files work for both action training and KI full training.
        base_dir = os.path.join(args.data_path, "norm_stats_delta")

        # MINUTE CHANGE: Control the cholesky path based on the flag
        cholesky_path = os.path.join(base_dir, "action_correlation_cholesky.npy")
        if getattr(args, "use_gaussian_noise", False):
            logger.info(
                "Using standard Gaussian noise (skipping correlation Cholesky matrix)."
            )
            cholesky_path = (
                ""  # This safely bypasses the os.path.exists() check inside load_stats
            )

        action_expert.load_stats(
            cholesky_path,
            os.path.join(base_dir, "delta_mu.npy"),
            os.path.join(base_dir, "delta_sigma.npy"),
            shrink_beta=0.5,
        )
        logger.info(f"Loaded Action Normalization Stats from {base_dir} successfully.")
    except Exception as e:
        logger.warning(f"Could not load correlation matrix: {e}")
    # -------------------------------------------------------

    # =========================================================================
    # CONV3D OPTIMIZATION: Replace Conv3d with equivalent Linear GEMM
    # Mathematically equivalent: Conv3d(k=stride=(2,14,14)) on exactly-patch-sized
    # input = matrix multiply. Weight is copied via .view(out_ch, -1).
    # =========================================================================
    if getattr(args, "use_linear_patch", False):
        import torch.nn as nn

        class Qwen3VLVisionPatchEmbedLinear(nn.Module):
            def __init__(self, config) -> None:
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

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                target_dtype = self.proj.weight.dtype
                hidden_states = hidden_states.view(-1, self.flattened_patch_dim)
                hidden_states = self.proj(hidden_states.to(dtype=target_dtype))
                return hidden_states

        # Correct Qwen3VL path: model.model.visual (not model.visual)
        vision_model = None
        if hasattr(model, "model") and hasattr(model.model, "visual"):
            vision_model = model.model.visual
        elif hasattr(model, "visual"):
            vision_model = model.visual

        if vision_model is not None and hasattr(vision_model, "patch_embed"):
            old_embed = vision_model.patch_embed
            old_conv = old_embed.proj
            new_embed = Qwen3VLVisionPatchEmbedLinear(vision_model.config)

            with torch.no_grad():
                # Reshape Conv3d [out, in, kT, kH, kW] → Linear [out, in*kT*kH*kW]
                # Same C-contiguous memory order → numerically identical forward pass
                new_embed.proj.weight.copy_(
                    old_conv.weight.view(old_conv.weight.size(0), -1)
                )
                if old_conv.bias is not None:
                    new_embed.proj.bias.copy_(old_conv.bias)

            new_embed.to(device=old_conv.weight.device, dtype=old_conv.weight.dtype)
            vision_model.patch_embed = new_embed

            if accelerator.is_main_process:
                logger.info(
                    f"✓ [OPTIMIZATION] Conv3d → Linear GEMM applied. "
                    f"patch_dim={new_embed.flattened_patch_dim}, embed_dim={new_embed.embed_dim}"
                )
        else:
            if accelerator.is_main_process:
                logger.error(
                    "❌ [OPTIMIZATION] Could not locate vision model for linear patch — training will be slow!"
                )

    elif getattr(args, "use_fast_conv3d", False):
        # BROKEN: use_fast_conv3d silently fails on Qwen3VL because it looks for
        # model.visual but Qwen3VL stores it at model.model.visual.
        # Kept for backward compatibility only — use --use_linear_patch instead.
        if accelerator.is_main_process:
            logger.warning(
                "⚠️  [OPTIMIZATION] --use_fast_conv3d does NOT work for Qwen3VL (wrong attribute path). "
                "Use --use_linear_patch for 10x speedup."
            )
    else:
        if accelerator.is_main_process:
            logger.info(
                "ℹ️  [INFO] Default Conv3D pipeline active. Add --use_linear_patch for ~10x speedup."
            )
    # =========================================================================

    # RESIZE EMBEDDINGS to match expanded vocabulary
    # model.resize_token_embeddings(len(processor.tokenizer), mean_resizing=False)
    # logger.info(f"✓ Resized model embeddings to {len(processor.tokenizer)}")

    if args.gradient_checkpointing and not args.freeze_vlm:
        # Gradient checkpointing saves activation memory by recomputing during backward.
        # ONLY useful when the VLM is being trained. With --freeze_vlm, the VLM never
        # does a backward pass, so checkpointing just re-runs forward for zero benefit
        # and causes ~5x slowdown (3s/step → 15s/step).
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.config.use_cache = False
        if accelerator.is_main_process:
            logger.info("✓ Gradient checkpointing enabled (VLM is trainable).")
    elif args.gradient_checkpointing and args.freeze_vlm:
        if accelerator.is_main_process:
            logger.info(
                "⚡ [SPEED] Skipping gradient checkpointing — VLM is frozen, "
                "no backward through VLM. This keeps step time ~3s instead of ~15s."
            )

    # --- SPEED OPTIMIZATION: Skip Logits Projection ---
    # If VLM is frozen and we don't need text loss, skipping the 151k vocabulary
    # projection saves ~10GB of VRAM and significantly speeds up the forward pass.
    if args.freeze_vlm:
        if accelerator.is_main_process:
            logger.info(
                "🚀 [SPEED] Logits projection bypass enabled (Expert-only mode)."
            )

    # --- Parameter Selection & Freezing ---
    trainable_params = []
    if args.freeze_vlm:
        for p in model.parameters():
            p.requires_grad = False
        if accelerator.is_main_process:
            logger.info(
                "❄️  [VLM FROZEN] VLM backbone weights are locked. Only training Action Expert."
            )
    else:
        trainable_params.append(
            {"params": model.parameters(), "lr": args.learning_rate}
        )

    # Action expert and mixed transform are always trained
    trainable_params.append(
        {
            "params": list(mixed_transform.parameters())
            + list(action_expert.parameters()),
            "lr": args.learning_rate * (1.0 if args.freeze_vlm else 5.0),
        }
    )

    optimizer = torch.optim.AdamW(trainable_params, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=args.max_steps
    )

    (
        model,
        mixed_transform,
        action_expert,
        optimizer,
        train_loader,
        scheduler,
        val_loader,
    ) = accelerator.prepare(
        model,
        mixed_transform,
        action_expert,
        optimizer,
        train_loader,
        scheduler,
        val_loader,
    )

    global_step = 0
    # RESUME LOGIC
    if args.resume_from_checkpoint:
        if accelerator.is_main_process:
            logger.info(f"Resuming from checkpoint: {args.resume_from_checkpoint}")

        t_load_start = time.time()
        _ckpt_abs = os.path.abspath(args.resume_from_checkpoint)

        # ── STEP 1: Load VLM model weights with Conv3d→Linear reshape ─────────
        # The checkpoint stores Conv3d format (for inference compat).
        # With --use_linear_patch, the model expects Linear format.
        # We reshape IN MEMORY — never modify checkpoint files on disk.
        from safetensors.torch import load_file as _st_load

        _model_st = os.path.join(_ckpt_abs, "model.safetensors")
        _saved_sd = _st_load(_model_st, device="cpu")
        _unwrapped = accelerator.unwrap_model(model)
        _current_sd = _unwrapped.state_dict()

        _merged = {}
        _reshaped = 0
        for _key, _saved_t in _saved_sd.items():
            if _key not in _current_sd:
                _merged[_key] = _saved_t
                continue
            _cur_t = _current_sd[_key]
            if _saved_t.shape == _cur_t.shape:
                _merged[_key] = _saved_t
            elif _saved_t.numel() == _cur_t.numel():
                _merged[_key] = _saved_t.reshape(_cur_t.shape)
                _reshaped += 1
            else:
                if accelerator.is_main_process:
                    logger.warning(
                        f"[CKPT] '{_key}' shape mismatch: {_saved_t.shape} vs {_cur_t.shape}, skipping"
                    )

        _unwrapped.load_state_dict(_merged, strict=False)
        del _saved_sd, _merged
        if accelerator.is_main_process:
            logger.info(f"[CKPT] VLM weights loaded ({_reshaped} reshaped)")

        # ── STEP 2: Load Action Expert and Mixed Transform ────────────────────
        _expert_path = os.path.join(_ckpt_abs, "action_expert.pth")
        _transform_path = os.path.join(_ckpt_abs, "mixed_transform.pth")

        if os.path.exists(_expert_path):
            accelerator.unwrap_model(action_expert).load_state_dict(
                torch.load(_expert_path, map_location="cpu", weights_only=True)
            )
            if accelerator.is_main_process:
                logger.info(f"[CKPT] Action Expert loaded from {_expert_path}")

        if os.path.exists(_transform_path):
            accelerator.unwrap_model(mixed_transform).load_state_dict(
                torch.load(_transform_path, map_location="cpu", weights_only=True)
            )
            if accelerator.is_main_process:
                logger.info(f"[CKPT] Mixed Transform loaded from {_transform_path}")

        # ── STEP 3: Load Optimizer state ──────────────────────────────────────
        _opt_path = os.path.join(_ckpt_abs, "optimizer.bin")
        if os.path.exists(_opt_path):
            try:
                _opt_sd = torch.load(_opt_path, map_location="cpu", weights_only=False)
                # Reshape any mismatched moment tensors (Conv3d↔Linear)
                _unwrapped = accelerator.unwrap_model(model)
                _param_shapes = {}
                _idx = 0
                for _name, _p in _unwrapped.named_parameters():
                    _param_shapes[_idx] = _p.shape
                    _idx += 1
                for _idx_s, _state in _opt_sd.get("state", {}).items():
                    if _idx_s in _param_shapes:
                        for _m in ("exp_avg", "exp_avg_sq"):
                            if (
                                _m in _state
                                and _state[_m].shape != _param_shapes[_idx_s]
                            ):
                                if _state[_m].numel() == _param_shapes[_idx_s].numel():
                                    _state[_m] = _state[_m].reshape(
                                        _param_shapes[_idx_s]
                                    )
                optimizer.load_state_dict(_opt_sd)
                if accelerator.is_main_process:
                    logger.info("[CKPT] Optimizer state loaded")
            except Exception as _e:
                if accelerator.is_main_process:
                    logger.warning(
                        f"[CKPT] Optimizer load failed: {_e} — starting fresh"
                    )

        # ── STEP 4: Load Scheduler state ──────────────────────────────────────
        # [REVERTIBLE: A6 instruction-dropout — 2026-05-01]
        # When --rebuild_lr_schedule is set, skip loading the saved scheduler.bin
        # (which was built for the original --max_steps) and instead use the
        # fresh scheduler built above with the *current* --max_steps. We then
        # fast-forward it to `global_step` so the LR profile reflects "we've
        # already done N steps of a new total-M schedule." Use this when
        # extending --max_steps mid-training; otherwise the loaded state would
        # decay LR on the old (shorter) schedule.
        _sched_path = os.path.join(_ckpt_abs, "scheduler.bin")
        if args.rebuild_lr_schedule:
            if accelerator.is_main_process:
                logger.info(
                    "[CKPT] --rebuild_lr_schedule set: skipping scheduler.bin; "
                    "using fresh cosine schedule for max_steps=%d (will fast-forward "
                    "to resumed global_step below)",
                    args.max_steps,
                )
        elif os.path.exists(_sched_path):
            try:
                scheduler.load_state_dict(
                    torch.load(_sched_path, map_location="cpu", weights_only=False)
                )
                if accelerator.is_main_process:
                    logger.info("[CKPT] Scheduler state loaded")
            except Exception as _e:
                if accelerator.is_main_process:
                    logger.warning(f"[CKPT] Scheduler load failed: {_e}")

        if accelerator.is_main_process:
            logger.info(f"✓ Checkpoint loaded in {time.time() - t_load_start:.1f}s")

        if accelerator.is_main_process:
            logger.info(
                f">>> CHECKPOINT LOAD COMPLETE in {time.time() - t_load_start:.2f} seconds."
            )

        # Restore global_step if it can be inferred from path
        try:
            step_str = os.path.basename(args.resume_from_checkpoint).split("-")[-1]
            global_step = int(step_str)
            if accelerator.is_main_process:
                logger.info(f"Resumed global_step: {global_step}")
        except Exception:
            if accelerator.is_main_process:
                logger.warning(
                    "Could not infer global_step from checkpoint path. Starting from 0."
                )

        # [REVERTIBLE: A6 instruction-dropout — 2026-05-01]
        # If the schedule was rebuilt above, advance it to `global_step` so the
        # LR returned at the next step matches "step global_step of an
        # args.max_steps cosine schedule with args.warmup_steps warmup."
        # NOTE: after accelerator.prepare(scheduler), the returned object is an
        # AcceleratedScheduler that wraps the original LambdaLR. Setting
        # `.last_epoch` on the wrapper does NOT propagate to the inner
        # LambdaLR — the wrapper holds its own attribute. We must reach the
        # underlying scheduler (`accelerator.unwrap_scheduler` or the
        # `.scheduler` attribute) and set `last_epoch` there, then call
        # `.step()` on the inner so its `_last_lr` is computed and the
        # optimizer.param_groups['lr'] are updated in-place.
        if args.rebuild_lr_schedule and global_step > 0:
            inner_sched = getattr(scheduler, "scheduler", scheduler)
            inner_sched.last_epoch = global_step - 1
            try:
                inner_sched.step()  # advances last_epoch → global_step, applies lambda
            except Exception as _e:
                if accelerator.is_main_process:
                    logger.warning(f"[CKPT] Scheduler fast-forward step failed: {_e}")
            if accelerator.is_main_process:
                cur_lrs = [g["lr"] for g in optimizer.param_groups]
                logger.info(
                    "[CKPT] Scheduler fast-forwarded to step %d / %d. Current LRs: %s",
                    global_step,
                    args.max_steps,
                    ", ".join(f"{lr:.3e}" for lr in cur_lrs),
                )

        if accelerator.is_main_process:
            _update_resume_info(args)

    # Surgical fp32 cast: RMSNorm.weight starts at 1.0 and k/v_coeffs start at
    # identity (~1.0). bf16 ULP at 1.0 ≈ 0.008 swallows Adam updates of
    # O(lr*grad) ~ 1e-4, so these params stagnate in pure bf16. Keeping them
    # in fp32 fixes the accumulation issue. Done AFTER checkpoint loading so a
    # resumed run also gets the cast (matching train_full_training.py:698-710).
    from action_expert import RMSNorm as _RMSNorm
    _unwrapped_expert = accelerator.unwrap_model(action_expert)
    for _m in _unwrapped_expert.modules():
        if isinstance(_m, _RMSNorm):
            _m.weight.data = _m.weight.data.float()
    _unwrapped_transform = accelerator.unwrap_model(mixed_transform)
    _unwrapped_transform.k_coeffs.data = _unwrapped_transform.k_coeffs.data.float()
    _unwrapped_transform.v_coeffs.data = _unwrapped_transform.v_coeffs.data.float()
    if accelerator.is_main_process:
        _n_fp32 = sum(1 for _m in _unwrapped_expert.modules() if isinstance(_m, _RMSNorm))
        logger.info(
            "fp32 cast applied: %d RMSNorm.weight tensors in action_expert, "
            "k_coeffs + v_coeffs in mixed_transform",
            _n_fp32,
        )

    # Track the starting step for "new config" relative metrics
    starting_step_for_new_config = global_step

    if args.use_wandb and accelerator.is_main_process:
        init_kwargs = {"wandb": {"name": args.wandb_name or "pretrain_run"}}
        if args.wandb_run_id:
            init_kwargs["wandb"]["id"] = args.wandb_run_id
            init_kwargs["wandb"]["resume"] = "allow"

        accelerator.init_trackers(
            project_name="Qwen3_Robotwin_Action_Expert_experimental",
            config=vars(args),
            init_kwargs=init_kwargs,
        )

    model.train()
    # if not args.resume_from_checkpoint:
    #     global_step = 0
    # Initialize total_loss as a tensor on the correct device
    total_loss = torch.tensor(0.0, device=accelerator.device)

    progress_bar = tqdm(
        total=args.max_steps,
        disable=not accelerator.is_main_process,
        desc="Training",
        initial=global_step,
    )

    if accelerator.is_main_process:
        print(">>> STARTING TRAINING LOOP", flush=True)

    dummy_batch_count = 0  # Track how many times we fallback
    grad_norm = 0.0  # Initialize to avoid UnboundLocalError

    # Track physical iteration timing
    iter_t0 = time.time()

    # --- EPOCH LOOP ---
    epoch = 0
    while global_step < args.max_steps:
        if accelerator.is_main_process:
            logger.info(f"Starting Epoch {epoch}")

        for batch_idx, batch in enumerate(train_loader):
            batch = {
                k: v.to(accelerator.device) if hasattr(v, "to") else v
                for k, v in batch.items()
            }

            if batch is None:
                continue

            with accelerator.accumulate(model, mixed_transform, action_expert):
                # Define loss variables outside try block to prevent UnboundLocalError if dummy batch triggers
                vlm_loss = torch.tensor(0.0, device=accelerator.device)
                action_loss = torch.tensor(0.0, device=accelerator.device)
                vlm_weighted = torch.tensor(0.0, device=accelerator.device)
                action_weighted = torch.tensor(0.0, device=accelerator.device)
                raw_action_loss = torch.tensor(0.0, device=accelerator.device)
                grad_norm = torch.tensor(0.0, device=accelerator.device)

                # Forward pass
                try:
                    # K/V are captured via forward hooks (kv_capture); no need for output_hidden_states.
                    # We extract continuous actions if available
                    continuous_actions = batch.pop("continuous_actions", None)
                    if continuous_actions is not None:
                        continuous_actions = continuous_actions.to(accelerator.device)

                    # SPEED FIX: If VLM is frozen and no labels are present, we bypass the LM head
                    # and call the backbone (model.model) directly to get hidden states.
                    # KV-capture hooks fire during this forward and populate kv_capture.K/V.
                    kv_capture.reset()
                    if args.freeze_vlm:
                        batch.pop("labels", None)
                        # model is a DDP-wrapped Qwen3VLForConditionalGeneration
                        # .model is the Qwen3VLModel backbone
                        outputs = (
                            model.module.model(**batch)
                            if hasattr(model, "module")
                            else model.model(**batch)
                        )
                        vlm_loss = torch.tensor(0.0, device=accelerator.device)
                    else:
                        outputs = model(**batch)
                        vlm_loss = outputs.loss

                    action_loss = torch.tensor(
                        0.0, device=accelerator.device, dtype=torch.bfloat16
                    )

                    # KV stack is always valid — VLM forward always runs kv_capture.
                    K_stack, V_stack = kv_capture.stack()  # [L, B, seq, kv_dim] pre-`k_norm` pre-RoPE
                    expert_module = accelerator.unwrap_model(action_expert)

                    # Scenario-2 / B1K parity: reproduce Qwen's post-`k_norm` post-RoPE K
                    # (verified bit-equivalent by scripts/test_mrope_consistency.py).
                    cos_vlm, sin_vlm = kv_capture.cos_sin()
                    K_stack = apply_mrope_to_k_stack(
                        K_stack=K_stack,
                        k_norms=kv_capture.k_norms,
                        cos=cos_vlm.to(dtype=K_stack.dtype),
                        sin=sin_vlm.to(dtype=K_stack.dtype),
                        num_kv_heads=expert_module.num_kv_heads,
                        head_dim=expert_module.head_dim,
                    )
                    attn_mask = batch.get("attention_mask")
                    seq_len = K_stack.shape[2]
                    prefix_lens_full = (
                        attn_mask.sum(dim=-1).long()
                        if attn_mask is not None
                        else torch.full(
                            (K_stack.shape[1],), seq_len,
                            device=K_stack.device, dtype=torch.long,
                        )
                    )

                    if continuous_actions is not None:
                        # --- Behaviour-faithful K/V mixing + joint-attention forward ---
                        mixed_cond = mixed_transform((K_stack, V_stack))
                        B = continuous_actions.shape[0]
                        action_pids = build_action_mrope_position_ids(
                            prefix_len=prefix_lens_full,
                            chunk_size=expert_module.chunk_size,
                            batch=B,
                            device=accelerator.device,
                        )
                        cos_act, sin_act = compute_action_cos_sin(
                            kv_capture.rotary_emb, action_pids, ref_tensor=K_stack[0],
                        )
                        action_loss = expert_module.compute_loss(
                            continuous_actions.to(dtype=torch.bfloat16),
                            mixed_cond=mixed_cond,
                            cos_act=cos_act.to(dtype=torch.bfloat16),
                            sin_act=sin_act.to(dtype=torch.bfloat16),
                            num_samples=1,
                            attention_mask=attn_mask,
                        )
                    else:
                        # No action data this batch. Dummy forward to keep DDP NCCL
                        # bucket order identical across ranks.
                        mixed_cond_dummy = mixed_transform(
                            (K_stack[:, :1], V_stack[:, :1])
                        )
                        dummy_pids = build_action_mrope_position_ids(
                            prefix_len=prefix_lens_full[:1],
                            chunk_size=expert_module.chunk_size,
                            batch=1,
                            device=accelerator.device,
                        )
                        cos_act_d, sin_act_d = compute_action_cos_sin(
                            kv_capture.rotary_emb, dummy_pids, ref_tensor=K_stack[0, :1],
                        )
                        action_loss = expert_module.compute_loss(
                            torch.zeros(
                                1, expert_module.chunk_size, expert_module.action_dim,
                                device=accelerator.device, dtype=torch.bfloat16,
                            ),
                            mixed_cond=mixed_cond_dummy,
                            cos_act=cos_act_d.to(dtype=torch.bfloat16),
                            sin_act=sin_act_d.to(dtype=torch.bfloat16),
                            num_samples=1,
                            attention_mask=attn_mask[:1] if attn_mask is not None else None,
                        ) * 0.0

                    raw_action_loss = action_loss.detach().clone()
                    # --- B1K Parity Weighting ---
                    vlm_weighted = vlm_loss * 0.1
                    action_weighted = action_loss * 1.0
                    loss = vlm_weighted + action_weighted
                    # ----------------------------
                    accelerator.backward(loss)

                    if accelerator.sync_gradients:
                        grad_norm = accelerator.clip_grad_norm_(
                            list(model.parameters())
                            + list(mixed_transform.parameters())
                            + list(action_expert.parameters()),
                            args.max_grad_norm,
                        )
                        if grad_norm is None:
                            grad_norm = 0.0

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                except Exception as e:
                    # Catch specific model forward errors (like shape mismatches) and skip batch
                    if accelerator.is_main_process:
                        print(
                            f"CRITICAL WARNING: Batch {batch_idx} caused error: {e}. Swapping with DUMMY BATCH to keep DDP alive.",
                            flush=True,
                        )

                    # Fallback to dummy batch to maintain DDP sync
                    dummy_batch_count += 1
                    if accelerator.is_main_process:
                        print(
                            f"WARNING: Dummy Batch Triggered! Total Count: {dummy_batch_count}",
                            flush=True,
                        )

                    dummy = create_dummy_batch()
                    for k in dummy:
                        dummy[k] = dummy[k].to(accelerator.device)

                    optimizer.zero_grad()

                    # CRITICAL FIX: Disable DDP sync for the dummy batch to prevent "Ready twice" errors
                    # or "Expected to have finished reduction" errors from the failed previous pass.
                    # We use no_sync() if available, but since we are inside accumulate(), it's tricky.
                    # Best approach here: just forward/backward with 0 loss and hope the reducer resets.

                    # Run dummy forward/backward (Zero Loss)
                    outputs = model(**dummy)
                    loss = outputs.loss * 0.0
                    accelerator.backward(loss)

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                    # Fall through to allow progress bar update

            if accelerator.sync_gradients:
                global_step += 1
                # Accumulate loss tensor (detached) to avoid synchronization
                total_loss += loss.detach()

                # LOGGING: Instantaneous Step Loss (Added per request)
                if accelerator.is_main_process:
                    # --- MODIFIED BY OPENCODE: New config tracking from step 0 ---
                    relative_step = max(0, global_step - starting_step_for_new_config)

                    logs = {
                        "train/loss_step": loss.detach().item(),
                        "train/vlm_loss_step_weighted": vlm_weighted.item(),
                        "train/action_loss_step_weighted": action_weighted.item(),
                        "train/action_loss_step_raw": raw_action_loss.item(),
                        "new_config_step": relative_step,
                    }
                    accelerator.log(logs, step=global_step)
                    # -------------------------------------------------------------

                progress_bar.update(1)

                if global_step % args.log_freq == 0:
                    # Only synchronize here
                    avg_loss = total_loss.item() / args.log_freq
                    gn = grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm
                    vl = vlm_loss.item()
                    al = (
                        action_loss.item()
                        if isinstance(action_loss, torch.Tensor)
                        else action_loss
                    )
                    if accelerator.is_main_process:
                        progress_bar.set_postfix(loss=f"{avg_loss:.4f}")
                    gn = grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm
                    vl = vlm_loss.item()
                    al = (
                        action_loss.item()
                        if isinstance(action_loss, torch.Tensor)
                        else action_loss
                    )
                    if accelerator.is_main_process:
                        # Log to WandB
                        # --- MODIFIED BY OPENCODE: New config tracking from step 0 ---
                        relative_step = max(
                            0, global_step - starting_step_for_new_config
                        )
                        logs_global = {
                            "train/loss": avg_loss,
                            "train/vlm_loss_weighted": vlm_weighted.item(),
                            "train/action_loss_weighted": action_weighted.item(),
                            "train/action_loss_raw": raw_action_loss.item(),
                            "train/dummy_batches": dummy_batch_count,
                            "train/grad_norm": gn,
                            "train/learning_rate": scheduler.get_last_lr()[0],
                            "train/global_step": global_step,
                            "new_config_step": relative_step,
                        }
                        accelerator.log(logs_global, step=global_step)
                    # Reset as tensor
                    total_loss = torch.tensor(0.0, device=accelerator.device)

                # BATCH_SIZE=4
                # GRAD_ACCUMULATION_STEPS=16
                # VALIDATION LOOP
                if global_step % args.eval_steps == 0 and global_step > 0:
                    val_loss = evaluate(
                        model,
                        val_loader,
                        kv_capture,
                        mixed_transform,
                        action_expert,
                        accelerator,
                        max_batches=50,
                    )
                    if accelerator.is_main_process:
                        logger.info(
                            f"Step {global_step}: Validation Loss: {val_loss:.4f}"
                        )
                        # --- MODIFIED BY OPENCODE: New config tracking from step 0 ---
                        # Previous code:
                        # accelerator.log({"val/loss": val_loss}, step=global_step)

                        relative_step = max(
                            0, global_step - starting_step_for_new_config
                        )
                        accelerator.log({"val/loss": val_loss}, step=global_step)
                        accelerator.log(
                            {
                                "val/loss_new_config": val_loss,
                                "new_config_step": relative_step,
                            },
                            step=global_step,
                        )
                        # -------------------------------------------------------------

                if global_step % args.save_steps == 0 and accelerator.is_main_process:
                    save_path = os.path.join(
                        args.output_dir, f"checkpoint-{global_step}"
                    )
                    accelerator.save_state(save_path)
                    if getattr(args, "use_linear_patch", False):
                        _save_checkpoint_conv3d_compat(
                            save_path, accelerator.unwrap_model(model), accelerator
                        )

                    # --- Save Action Expert and Transform separately ---
                    expert_path = os.path.join(save_path, "action_expert.pth")
                    transform_path = os.path.join(save_path, "mixed_transform.pth")
                    unwrapped_expert = accelerator.unwrap_model(action_expert)
                    unwrapped_transform = accelerator.unwrap_model(mixed_transform)
                    torch.save(unwrapped_expert.state_dict(), expert_path)
                    torch.save(unwrapped_transform.state_dict(), transform_path)
                    logger.info(f"Saved Action Expert weights to {expert_path}")

                    # --- FIX: Restore lm_head.weight + make checkpoint from_pretrained() ready ---
                    # Problem: Qwen3VL has tie_word_embeddings=True, so lm_head.weight shares
                    # storage with embed_tokens.weight. safetensors deduplication silently DROPS
                    # lm_head.weight from model.safetensors. from_pretrained() handles this via
                    # tie_weights(), but raw load_state_dict() would give uninitialised lm_head.
                    # We clone() it back so it exists as an explicit tensor in the checkpoint.
                    try:
                        from safetensors.torch import (
                            load_file as _st_load,
                            save_file as _st_save,
                        )
                        import shutil as _shutil

                        _model_st = os.path.join(save_path, "model.safetensors")
                        if os.path.exists(_model_st):
                            _sd = _st_load(_model_st, device="cpu")
                            _emb_key = next(
                                (k for k in _sd if "embed_tokens.weight" in k), None
                            )
                            _lm_key = next(
                                (k for k in _sd if "lm_head.weight" in k), None
                            )
                            if _emb_key and _lm_key is None:
                                # .clone() breaks the storage alias so safetensors stores it
                                _sd["lm_head.weight"] = _sd[_emb_key].clone()
                                _st_save(_sd, _model_st)
                                logger.info(
                                    f"[CKPT] lm_head.weight restored in {_model_st} "
                                    f"(tied from {_emb_key})"
                                )
                            else:
                                logger.info(
                                    "[CKPT] lm_head.weight already present — no patch."
                                )

                        # Copy config + tokenizer files so the checkpoint dir is
                        # from_pretrained() compatible for inference.
                        _orig = os.path.abspath(args.model_path)
                        for _fn in os.listdir(_orig):
                            if _fn.endswith((".json", ".tiktoken", ".model", ".py")):
                                _src = os.path.join(_orig, _fn)
                                _dst = os.path.join(save_path, _fn)
                                if not os.path.exists(_dst):
                                    _shutil.copy2(_src, _dst)
                        logger.info(
                            f"[CKPT] Config/tokenizer files copied — "
                            f"checkpoint is from_pretrained('{save_path}') ready."
                        )
                    except Exception as _e:
                        logger.warning(f"[CKPT POST-PROCESS] {_e}")

                if global_step >= args.max_steps:
                    break

            # --- PER-ITERATION LOGGING (Real-time Feedback) ---
            if accelerator.is_main_process:
                num_accum = args.gradient_accumulation_steps
                curr_it = (batch_idx % num_accum) + 1
                it_time = time.time() - iter_t0

                # Show only when a global step is completed (at the end of accumulation)
                if accelerator.sync_gradients:
                    gn = grad_norm.item() if hasattr(grad_norm, "item") else grad_norm
                    vl = vlm_loss.item()
                    al = (
                        action_loss.item()
                        if isinstance(action_loss, torch.Tensor)
                        else action_loss
                    )
                    print(
                        f"Step {global_step} | Total: {loss.item():.4f} | VLM_w: {vlm_weighted.item():.4f} | "
                        f"ActRaw: {raw_action_loss.item():.2f} | Act_w: {action_weighted.item():.4f} | "
                        f"Grad: {gn:.1f} | LR: {scheduler.get_last_lr()[0]:.2e}",
                        flush=True,
                    )
                iter_t0 = time.time()
            # ---------------------------------------------------

        epoch += 1

    if accelerator.is_main_process:
        logger.info("Training complete!")

    accelerator.end_training()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Path to the dataset directory",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to the model checkpoint or name",
    )
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--frames_per_episode", type=int, default=1)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--log_freq", type=int, default=1)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--action_loss_weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--buffer_size", type=int, default=100)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--use_flash_attention", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument(
        "--use_fast_conv3d",
        action="store_true",
        help="[DEPRECATED] Does not work for Qwen3VL (wrong attribute path). Use --use_linear_patch instead.",
    )
    parser.add_argument(
        "--use_linear_patch",
        action="store_true",
        help=(
            "Replace Conv3d patch embedding with Linear GEMM (~10x faster). "
            "Weight transfer is lossless (numerically identical forward pass). "
            "Checkpoint loading handles Conv3d↔Linear reshape automatically in both directions."
        ),
    )
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument(
        "--freeze_vlm", action="store_true", help="Freeze the VLM backbone."
    )
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument(
        "--num_expert_layers",
        type=int,
        default=None,
        help="Number of layers for the Action Expert (defaults to VLM depth).",
    )
    parser.add_argument(
        "--start_episode",
        type=int,
        default=None,
        help="Optional start episode index for subsetting dataset",
    )
    parser.add_argument(
        "--end_episode",
        type=int,
        default=None,
        help="Optional end episode index for subsetting dataset",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint directory",
    )
    parser.add_argument(
        "--wandb_run_id", type=str, default=None, help="WandB Run ID to resume"
    )
    parser.add_argument("--wandb_name", type=str, default=None, help="WandB Run Name")
    parser.add_argument(
        "--eval_steps", type=int, default=500, help="Run validation every X steps"
    )
    parser.add_argument(
        "--val_split_ratio",
        type=float,
        default=0.15,
        help="Ratio of data to use for validation",
    )
    parser.add_argument(
        "--description",
        type=str,
        default="",
        help="Description of the run for the training info file",
    )
    parser.add_argument(
        "--val_buffer_size",
        type=int,
        default=50,
        help="Shuffle buffer size for validation loader",
    )

    parser.add_argument(
        "--time_beta_alpha",
        type=float,
        default=1.5,
        help="Beta(alpha, beta) flow-matching time sampler (π0 recipe: 1.5).",
    )
    parser.add_argument(
        "--time_beta_beta",
        type=float,
        default=1.0,
        help="Beta(alpha, beta) flow-matching time sampler (π0 recipe: 1.0).",
    )

    # [REVERTIBLE: A6 instruction-dropout — 2026-05-01]
    # Drop instruction text / assistant subtask in the prompt (train split
    # only) to break the text-shortcut and force the action expert to use
    # vision tokens. Defaults are 0.0 (no dropout, original behavior).
    parser.add_argument(
        "--instruction_dropout_rate",
        type=float,
        default=0.0,
        help="A6: prob of blanking the natural-language instruction. 0.0=original.",
    )
    parser.add_argument(
        "--subtask_dropout_rate",
        type=float,
        default=0.0,
        help="Rate to drop out subtask instruction embeddings (e.g. 0.1)",
    )
    parser.add_argument(
        "--state_dropout_rate",
        type=float,
        default=0.0,
        help="Rate to zero out the initial state vector (e.g. 0.5)",
    )
    parser.add_argument(
        "--rebuild_lr_schedule",
        action="store_true",
        help="Force rebuild of LR scheduler when resuming from checkpoint",
    )
    parser.add_argument(
        "--use_gaussian_noise",
        action="store_true",
        help="Use standard Gaussian noise instead of correlation noise",
    )

    args = parser.parse_args()
    train(args)
