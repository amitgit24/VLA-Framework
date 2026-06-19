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
from dataset_qwen_pretraining import create_processed_dataloader, create_dummy_batch
from tokenizer.action_processor import UniversalActionProcessor

# File-based logging
file_handler = logging.FileHandler("train.log")
console_handler = logging.StreamHandler()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[file_handler, console_handler],
)
logger = logging.getLogger(__name__)


def _load_checkpoint_with_reshape(model, optimizer, scheduler, accelerator, checkpoint_path):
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
            logger.warning("[CKPT LOAD] model.safetensors not found; using accelerator.load_state()")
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
        logger.info(f"[CKPT LOAD] Model loaded ({len(reshaped_keys)} weight(s) reshaped, {len(missing)} missing).")

    # ── Optimizer state ───────────────────────────────────────────────────────
    opt_file = os.path.join(checkpoint_path, "optimizer.bin")
    if os.path.exists(opt_file):
        try:
            opt_state = torch.load(opt_file, map_location="cpu", weights_only=False)

            # Build param_index → current shape map (after any patch/revert)
            param_shapes = {
                idx: p.shape
                for idx, (_, p) in enumerate(unwrapped.named_parameters())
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
                            opt_state["state"][idx][moment] = (
                                opt_state["state"][idx][moment].reshape(target_shape)
                            )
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
            logger.warning(f"[SAVE COMPAT] model.safetensors not found at {save_path}, skipping reshape.")
        return

    # Get Conv3d target shape from vision config
    vis_model = None
    if hasattr(unwrapped_model, "model") and hasattr(unwrapped_model.model, "visual"):
        vis_model = unwrapped_model.model.visual
    elif hasattr(unwrapped_model, "visual"):
        vis_model = unwrapped_model.visual

    if vis_model is None:
        if accelerator.is_main_process:
            logger.warning("[SAVE COMPAT] Could not locate vision model config, skipping reshape.")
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


def evaluate(model, val_loader, accelerator, max_batches=50):
    """
    Runs a quick evaluation loop on the validation set.
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0

    logger.info(f"Running evaluation on {max_batches} batches...")

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= max_batches:
                break
            if batch is None:
                continue

            with accelerator.accumulate(
                model
            ):  # keeping for compatibility, though typically eval doesn't accumulate
                outputs = model(**batch)
                loss = outputs.loss
                total_loss += loss.detach().float()
                num_batches += 1

    model.train()

    if num_batches > 0:
        avg_loss = total_loss / num_batches
        # Gather across processes if needed, but for simple eval logging main process is usually enough approximation
        # or use accelerator.gather
        avg_loss = accelerator.gather(avg_loss).mean().item()
        return avg_loss
    return 0.0


def train(args):
    with open("heartbeat.txt", "a") as f:
        f.write(f"[{datetime.now()}] PID {os.getpid()} - train() started\n")
    set_seed(args.seed)

    from accelerate import InitProcessGroupKwargs, DataLoaderConfiguration
    from datetime import timedelta

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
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
        logger.info("Training Configuration (v2)")
        logger.info(f"  Model Path: {args.model_path}")
        logger.info(f"  Batch Size: {args.batch_size} x {accelerator.num_processes}")
        logger.info("=" * 60)

    # 1. Load Processor
    model_path = os.path.abspath(args.model_path)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    # 2. Setup Action Tokens
    action_processor = None
    action_tok_path = os.path.join(os.path.dirname(__file__), "tokenizer")
    if os.path.exists(action_tok_path):
        try:
            action_processor = UniversalActionProcessor.from_pretrained(action_tok_path)

            # EXPAND VOCABULARY: Add <bin_0> to <bin_4095> as special tokens
            # new_tokens = [f"<bin_{i}>" for i in range(4096)]
            # num_added = processor.tokenizer.add_special_tokens(
            #     {"additional_special_tokens": new_tokens}
            # )
            # logger.info(f"✓ Added {num_added} action tokens to tokenizer")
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
        cat_weights_json=getattr(args, "cat_weights_json", None),
        action_weights_json=getattr(args, "action_weights_json", None),
        subtask_weights_json=getattr(args, "subtask_weights_json", None),
        web_weights_json=getattr(args, "web_weights_json", None),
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
        buffer_size=min(10, args.buffer_size),
        split="val",
        val_ratio=args.val_split_ratio,
        cat_weights_json=getattr(args, "cat_weights_json", None),
        action_weights_json=getattr(args, "action_weights_json", None),
        subtask_weights_json=getattr(args, "subtask_weights_json", None),
        web_weights_json=getattr(args, "web_weights_json", None),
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
                    self.in_channels * self.temporal_patch_size * (self.patch_size ** 2)
                )
                self.proj = nn.Linear(self.flattened_patch_dim, self.embed_dim, bias=True)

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
            old_conv  = old_embed.proj
            new_embed = Qwen3VLVisionPatchEmbedLinear(vision_model.config)

            with torch.no_grad():
                # Reshape Conv3d [out, in, kT, kH, kW] → Linear [out, in*kT*kH*kW]
                # Same C-contiguous memory order → numerically identical forward pass
                new_embed.proj.weight.copy_(old_conv.weight.view(old_conv.weight.size(0), -1))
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
            logger.info("ℹ️  [INFO] Default Conv3D pipeline active. Add --use_linear_patch for ~10x speedup.")
    # =========================================================================

    # RESIZE EMBEDDINGS to match expanded vocabulary
    # model.resize_token_embeddings(len(processor.tokenizer), mean_resizing=False)
    # logger.info(f"✓ Resized model embeddings to {len(processor.tokenizer)}")

    if args.gradient_checkpointing:
        # Fix for DDP "Expected to mark a variable ready only once" error
        # This tells checkpointing NOT to use reentrant backward, which is safer for DDP
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.config.use_cache = False

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=args.max_steps
    )

    model, optimizer, train_loader, scheduler, val_loader = accelerator.prepare(
        model, optimizer, train_loader, scheduler, val_loader
    )

    global_step = 0
    # RESUME LOGIC
    if args.resume_from_checkpoint:
        if accelerator.is_main_process:
            logger.info(f"Resuming from checkpoint: {args.resume_from_checkpoint}")
            logger.info(">>> LOADING CHECKPOINT with shape-aware loader...")

        t_load_start = time.time()
        # Always use reshape-aware loader — handles Conv3d↔Linear transparently in both directions
        _load_checkpoint_with_reshape(
            model, optimizer, scheduler, accelerator,
            args.resume_from_checkpoint
        )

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

    # Track the starting step for "new config" relative metrics
    starting_step_for_new_config = global_step

    if args.use_wandb and accelerator.is_main_process:
        init_kwargs = {"wandb": {"name": args.wandb_name or "pretrain_run"}}
        if args.wandb_run_id:
            init_kwargs["wandb"]["id"] = args.wandb_run_id
            init_kwargs["wandb"]["resume"] = "allow"

        accelerator.init_trackers(
            project_name="QWEN_3_pretraining",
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

    # Track physical iteration timing
    iter_t0 = time.time()

    for batch_idx, batch in enumerate(train_loader):
        if accelerator.is_main_process:
            # print(f"DEBUG: Start Batch {batch_idx}", flush=True)
            pass

        if batch is None:
            continue

        with accelerator.accumulate(model):
            # Forward pass
            grad_norm = 0.0   # ensure defined even if the forward/backward raises below
            try:
                outputs = model(**batch)
                loss = outputs.loss
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(
                        model.parameters(), args.max_grad_norm
                    )
                    if grad_norm is None:
                        grad_norm = 0.0

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            except (RuntimeError, ValueError) as e:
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

        if accelerator.is_main_process:
            # print(f"DEBUG: End Batch {batch_idx}", flush=True)
            pass

        if accelerator.sync_gradients:
            global_step += 1
            if accelerator.is_main_process:
                # print(f"DEBUG: Completed Global Step {global_step}", flush=True)
                pass
            # Accumulate loss tensor (detached) to avoid synchronization
            total_loss += loss.detach()

            # LOGGING: Instantaneous Step Loss (Added per request)
            if accelerator.is_main_process:
                # --- MODIFIED BY OPENCODE: New config tracking from step 0 ---
                # Previous code:
                # accelerator.log({"train/loss_step": loss.detach().item()}, step=global_step)

                relative_step = max(0, global_step - starting_step_for_new_config)
                # Ensure the original metric continues matching the global_step x-axis
                # and explicitly pin the new metric to the relative step
                accelerator.log(
                    {"train/loss_step": loss.detach().item()}, step=global_step
                )
                accelerator.log(
                    {
                        "train/loss_step_new_config": loss.detach().item(),
                        "new_config_step": relative_step,
                    },
                    step=global_step,
                )
                # -------------------------------------------------------------

            progress_bar.update(1)

            if global_step % args.log_freq == 0:
                # Only synchronize here
                avg_loss = total_loss.item() / args.log_freq
                if accelerator.is_main_process:
                    progress_bar.set_postfix(loss=f"{avg_loss:.4f}")
                    # Log to WandB
                    # --- MODIFIED BY OPENCODE: New config tracking from step 0 ---
                    # Previous code:
                    # logs = { "train/loss": avg_loss, ... }
                    # accelerator.log(logs, step=global_step)

                    relative_step = max(0, global_step - starting_step_for_new_config)
                    logs_global = {
                        "train/loss": avg_loss,
                        "train/dummy_batches": dummy_batch_count,
                        "train/grad_norm": grad_norm.item()
                        if torch.is_tensor(grad_norm)
                        else grad_norm,
                        "train/learning_rate": scheduler.get_last_lr()[0],
                        "train/global_step": global_step,
                    }
                    accelerator.log(logs_global, step=global_step)

                    logs_relative = {
                        "train/loss_new_config": avg_loss,
                        "train/dummy_batches_new_config": dummy_batch_count,
                        "new_config_step": relative_step,
                    }
                    accelerator.log(logs_relative, step=global_step)
                    # -------------------------------------------------------------
                # Reset as tensor
                total_loss = torch.tensor(0.0, device=accelerator.device)

            # VALIDATION LOOP
            if global_step % args.eval_steps == 0 and global_step > 0:
                val_loss = evaluate(model, val_loader, accelerator, max_batches=50)
                if accelerator.is_main_process:
                    logger.info(f"Step {global_step}: Validation Loss: {val_loss:.4f}")
                    # --- MODIFIED BY OPENCODE: New config tracking from step 0 ---
                    # Previous code:
                    # accelerator.log({"val/loss": val_loss}, step=global_step)

                    relative_step = max(0, global_step - starting_step_for_new_config)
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
                save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                accelerator.save_state(save_path)
                if getattr(args, "use_linear_patch", False):
                    _save_checkpoint_conv3d_compat(save_path, accelerator.unwrap_model(model), accelerator)

            if global_step >= args.max_steps:
                break

        # --- PER-ITERATION LOGGING (Real-time Feedback) ---
        if accelerator.is_main_process:
            num_accum = args.gradient_accumulation_steps
            curr_it = (batch_idx % num_accum) + 1
            it_time = time.time() - iter_t0
            # Print every 4 iterations to avoid terminal spam but show movement
            if curr_it % 4 == 0 or curr_it == num_accum:
                print(
                    f"  > [Batch {batch_idx}] Accumulation {curr_it}/{num_accum} | Speed: {it_time:.2f}s/it | Loss: {loss.item():.4f}",
                    flush=True,
                )
            iter_t0 = time.time()
        # ---------------------------------------------------

    if accelerator.is_main_process:
        logger.info("Training complete!")

    accelerator.end_training()


if __name__ == "__main__":
    import sys as _sys
    _src_dir = os.path.dirname(os.path.abspath(__file__))
    _project_dir = os.path.dirname(_src_dir)
    if _project_dir not in _sys.path:
        _sys.path.insert(0, _project_dir)
    import paths as _paths

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_path",
        type=str,
        default=_paths.PRETRAIN_DATA,
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=_paths.BASE_MODEL,
    )
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--frames_per_episode", type=int, default=1)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--log_freq", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=100)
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
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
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
    parser.add_argument("--cat_weights_json", type=str, default=None)
    parser.add_argument("--action_weights_json", type=str, default=None)
    parser.add_argument("--subtask_weights_json", type=str, default=None)
    parser.add_argument("--web_weights_json", type=str, default=None)

    args = parser.parse_args()
    train(args)
