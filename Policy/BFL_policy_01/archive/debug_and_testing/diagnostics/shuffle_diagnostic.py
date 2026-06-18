#!/usr/bin/env python3
"""
Image-Shuffle Diagnostic for Vision-Grounding Collapse.

Computes the action-expert flow-matching val loss in three modes:

  baseline  - unshuffled, the reference loss
  shuffled  - pixel_values + image_grid_thw permuted across the batch
              (within buckets of equal total image-token count, so the number
              of image-token placeholders in input_ids still matches)
  zeroed    - pixel_values replaced with zeros (control: pure vision-blind loss)

If shuffled / baseline is close to 1.0, the model is ignoring vision and any
LR-schedule or k_coeffs intervention is the wrong tool. See the plan file at
~/.claude/plans/lets-go-one-by-goofy-eclipse.md for the decision rule.

Usage:
    python scripts/shuffle_diagnostic.py \\
        --data_path <DATA> --model_path <BASE_MODEL> \\
        --checkpoint <CHECKPOINT_DIR> [--max_batches 50]
"""

import argparse
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from accelerate.utils import set_seed
from safetensors.torch import load_file
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from action_expert import FlowMatchingActionExpert, KVMixedLayerTransform
from dataset import collate_processed_batch
from dataset_robotwin_action_training import RobotwinActionDataset
from kv_capture import KVCapture


def make_collate_with_boundaries(base_collate):
    """Wrap collate to also record per-sample image_grid_thw rows.

    Standard collate cats pixel_values and image_grid_thw across the batch
    and loses per-sample boundaries; we need them to permute correctly.
    """

    def collate(batch):
        items = [b for b in batch if b is not None]
        per_sample_grids = []
        for b in items:
            if "image_grid_thw" in b:
                per_sample_grids.append(b["image_grid_thw"].clone())
            else:
                per_sample_grids.append(None)
        out = base_collate(batch)
        if isinstance(out, dict):
            out["_per_sample_grids"] = per_sample_grids
        return out

    return collate


def patch_count(grid_rows):
    """Sum of t*h*w across each (t,h,w) row → number of pixel_values rows for that sample."""
    if grid_rows is None or grid_rows.numel() == 0:
        return 0
    return int(grid_rows.prod(dim=-1).sum().item())


def shuffle_within_buckets(per_sample_grids, generator):
    """Permute sample indices, but only between samples whose total image-token
    count matches. Returns (perm, in_bucket_mask).

    A sample with bucket size 1 cannot be shuffled with anything else; we
    leave it in place and mark it skipped so the caller can report coverage.
    """
    n = len(per_sample_grids)
    keys = []
    for g in per_sample_grids:
        if g is None:
            keys.append((0, 0))
        else:
            keys.append((tuple(g.shape), patch_count(g)))

    bucket_to_indices = {}
    for i, k in enumerate(keys):
        bucket_to_indices.setdefault(k, []).append(i)

    perm = list(range(n))
    in_bucket = [False] * n
    for k, idxs in bucket_to_indices.items():
        if len(idxs) < 2:
            continue
        sub = torch.tensor(idxs)
        rand = torch.randperm(len(idxs), generator=generator)
        # Reject identity to guarantee a real shuffle on small buckets.
        for _ in range(5):
            if not torch.equal(rand, torch.arange(len(idxs))):
                break
            rand = torch.randperm(len(idxs), generator=generator)
        permuted = sub[rand].tolist()
        for orig, new in zip(idxs, permuted):
            perm[orig] = new
            in_bucket[orig] = True
    return perm, in_bucket


def apply_shuffle(batch, perm, in_bucket):
    """Build a new batch dict where pixel_values and image_grid_thw are
    composed from samples in `perm` order. Text fields stay paired with
    the original sample index, so each sample sees a *wrong* image."""
    grids = batch["_per_sample_grids"]
    pv = batch["pixel_values"]

    lengths = [patch_count(g) for g in grids]
    offsets = [0]
    for L in lengths:
        offsets.append(offsets[-1] + L)
    pv_chunks = [pv[offsets[i]:offsets[i + 1]] for i in range(len(grids))]

    new_pv_chunks = []
    new_grid_rows = []
    for src_idx in perm:
        new_pv_chunks.append(pv_chunks[src_idx])
        if grids[src_idx] is not None:
            new_grid_rows.append(grids[src_idx])

    new_batch = {k: v for k, v in batch.items() if not k.startswith("_")}
    new_batch["pixel_values"] = torch.cat(new_pv_chunks, dim=0) if new_pv_chunks else pv
    if new_grid_rows:
        new_batch["image_grid_thw"] = torch.cat(new_grid_rows, dim=0)
    return new_batch, in_bucket


def apply_zero(batch):
    new_batch = {k: v for k, v in batch.items() if not k.startswith("_")}
    new_batch["pixel_values"] = torch.zeros_like(batch["pixel_values"])
    return new_batch


def apply_text_shuffle(batch, perm):
    """Permute text fields (input_ids/attention_mask/mm_token_type_ids) across
    the batch while keeping pixel_values, image_grid_thw, continuous_actions
    in original order. Result: each sample sees its own image but a *wrong*
    instruction. Loss is still computed against the original action target."""
    new_batch = {k: v for k, v in batch.items() if not k.startswith("_")}
    perm_t = torch.as_tensor(perm, dtype=torch.long)
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        if key in new_batch and torch.is_tensor(new_batch[key]):
            new_batch[key] = new_batch[key][perm_t]
    return new_batch


def to_device(batch, device):
    return {
        k: (v.to(device) if torch.is_tensor(v) else v)
        for k, v in batch.items()
    }


def run_one(model, kv_capture, mixed_transform, action_expert, batch, device,
            num_samples=4, predict_zero=False):
    """One forward → action loss. Mirrors evaluate() in train.py.

    If predict_zero=True, the expert's forward is monkey-patched to return
    zeros — measures the flow-matching loss floor (constant marginal predictor)
    using the same noise sampler, Beta time sampler, and weight schedule.
    The VLM forward + KV capture still run, so the timing harness is the same.
    """
    actions = batch.pop("continuous_actions").to(device)
    batch.pop("labels", None)
    batch_dev = to_device(batch, device)

    kv_capture.reset()
    inner = model.model
    inner(**batch_dev)

    K_stack, V_stack = kv_capture.stack()
    mixed_cond = mixed_transform((K_stack, V_stack))

    if predict_zero:
        orig_forward = action_expert.forward

        def _zero_forward(x_t, t, mixed_cond, attention_mask=None, **kwargs):
            # Accept and ignore any extra kwargs the real forward grew (e.g.,
            # fast_token_mask) so the floor measurement keeps working when
            # action_expert.py adds new conditioning channels.
            return torch.zeros_like(x_t)

        action_expert.forward = _zero_forward
        try:
            loss = action_expert.compute_loss(
                actions.to(dtype=torch.bfloat16),
                mixed_cond=mixed_cond,
                num_samples=num_samples,
                attention_mask=batch_dev.get("attention_mask"),
            )
        finally:
            action_expert.forward = orig_forward
    else:
        loss = action_expert.compute_loss(
            actions.to(dtype=torch.bfloat16),
            mixed_cond=mixed_cond,
            num_samples=num_samples,
            attention_mask=batch_dev.get("attention_mask"),
        )
    return loss.detach().float().item()


def main():
    default_data = os.environ.get("DATA_PATH", str(ROOT / "dataset" / "Robotwin"))
    default_model = os.environ.get(
        "MODEL_PATH", str(ROOT / "Qwen3-VL-2B-Instruct")
    )
    default_ckpt = os.environ.get(
        "CHECKPOINT",
        str(ROOT / "checkpoints/qwen_action_expert_b1k_300m_28layer/checkpoint-13000"),
    )

    p = argparse.ArgumentParser()
    p.add_argument("--data_path", type=str, default=default_data,
                   help=f"Robotwin data root. Default: $DATA_PATH or {default_data}")
    p.add_argument("--model_path", type=str, default=default_model,
                   help="Base Qwen3-VL dir (architecture + processor).")
    p.add_argument("--checkpoint", type=str, default=default_ckpt,
                   help="Checkpoint dir containing model.safetensors, "
                        "action_expert.pth, mixed_transform.pth.")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--max_seq_length", type=int, default=2048)
    p.add_argument("--val_buffer_size", type=int, default=100)
    p.add_argument("--val_split_ratio", type=float, default=0.15)
    p.add_argument("--start_episode", type=int, default=None)
    p.add_argument("--end_episode", type=int, default=None)
    p.add_argument("--num_expert_layers", type=int, default=None)
    p.add_argument("--max_batches", type=int, default=50)
    p.add_argument("--num_samples", type=int, default=4,
                   help="Flow-matching MC samples per loss eval (matches train.py default).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shuffle_mode", type=str, default="all",
                   choices=["all", "none", "shuffle", "zero", "text", "floor"])
    p.add_argument("--split", type=str, default="val", choices=["val", "train"],
                   help="Which deterministic split to evaluate on. "
                        "'train' = data the model was trained on; sanity check.")
    p.add_argument("--use_linear_patch", action="store_true")
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Processor + dataset
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    dataset = RobotwinActionDataset(
        root_dir=args.data_path,
        processor=processor,
        max_seq_length=args.max_seq_length,
        chunk_size=30,
        rank=0,
        world_size=1,
        split=args.split,
        val_ratio=args.val_split_ratio,
        buffer_size=args.val_buffer_size,
        start_episode=args.start_episode,
        end_episode=args.end_episode,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=make_collate_with_boundaries(collate_processed_batch),
    )

    # Model
    model_kwargs = {"torch_dtype": torch.bfloat16, "trust_remote_code": True}
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model_path, **model_kwargs)

    if args.use_linear_patch:
        import torch.nn as nn

        class _PatchEmbedLinear(nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.patch_size = cfg.patch_size
                self.temporal_patch_size = cfg.temporal_patch_size
                self.in_channels = cfg.in_channels
                self.embed_dim = cfg.hidden_size
                self.flattened_patch_dim = (
                    self.in_channels * self.temporal_patch_size * (self.patch_size ** 2)
                )
                self.proj = nn.Linear(self.flattened_patch_dim, self.embed_dim, bias=True)

            def forward(self, hidden_states):
                target_dtype = self.proj.weight.dtype
                hidden_states = hidden_states.view(-1, self.flattened_patch_dim)
                return self.proj(hidden_states.to(dtype=target_dtype))

        vis = model.model.visual
        old_embed = vis.patch_embed
        old_conv = old_embed.proj
        new_embed = _PatchEmbedLinear(vis.config)
        with torch.no_grad():
            new_embed.proj.weight.copy_(old_conv.weight.view(old_conv.weight.size(0), -1))
            if old_conv.bias is not None:
                new_embed.proj.bias.copy_(old_conv.bias)
        new_embed.to(device=old_conv.weight.device, dtype=old_conv.weight.dtype)
        vis.patch_embed = new_embed

    # Reload VLM weights from checkpoint (with shape-tolerant reshape)
    sd_path = os.path.join(args.checkpoint, "model.safetensors")
    if os.path.exists(sd_path):
        saved = load_file(sd_path, device="cpu")
        cur = model.state_dict()
        merged = {}
        for k, t in saved.items():
            if k in cur and t.shape != cur[k].shape and t.numel() == cur[k].numel():
                merged[k] = t.reshape(cur[k].shape)
            else:
                merged[k] = t
        model.load_state_dict(merged, strict=False)
        del saved, merged
    model.to(device).eval()

    # Action-expert + mixed transform
    text_cfg = getattr(model.config, "text_config", model.config)
    num_layers = getattr(text_cfg, "num_hidden_layers", 28)
    num_kv_heads = getattr(text_cfg, "num_key_value_heads", 8)
    head_dim = getattr(text_cfg, "head_dim", 128)
    kv_dim = num_kv_heads * head_dim

    kv_capture = KVCapture(model.model)
    if kv_capture.num_layers != num_layers:
        num_layers = kv_capture.num_layers
    expert_layers = args.num_expert_layers if args.num_expert_layers is not None else num_layers

    mixed_transform = KVMixedLayerTransform(
        num_vlm_layers=num_layers,
        num_expert_layers=expert_layers,
        kv_dim=kv_dim,
    ).to(device, dtype=torch.bfloat16)
    action_expert = FlowMatchingActionExpert(
        action_dim=14, chunk_size=30, hidden_dim=768,
        num_layers=expert_layers,
        num_q_heads=16, num_kv_heads=8, head_dim=128, mlp_dim=2816,
    ).to(device, dtype=torch.bfloat16)

    ae_path = os.path.join(args.checkpoint, "action_expert.pth")
    mt_path = os.path.join(args.checkpoint, "mixed_transform.pth")
    if os.path.exists(ae_path):
        action_expert.load_state_dict(torch.load(ae_path, map_location="cpu", weights_only=True))
        print(f"[load] action_expert  ← {ae_path}")
    if os.path.exists(mt_path):
        mixed_transform.load_state_dict(torch.load(mt_path, map_location="cpu", weights_only=True))
        print(f"[load] mixed_transform ← {mt_path}")

    # Norm stats (used inside compute_loss for some configurations)
    base_dir = os.path.join(args.data_path, "norm_stats")
    try:
        action_expert.load_stats(
            os.path.join(base_dir, "action_correlation_cholesky.npy"),
            os.path.join(base_dir, "action_mu.npy"),
            os.path.join(base_dir, "action_sigma.npy"),
        )
    except Exception as e:
        print(f"[warn] load_stats: {e}")

    action_expert.eval()
    mixed_transform.eval()

    # Loop
    g = torch.Generator()
    g.manual_seed(args.seed)

    losses = {"baseline": [], "shuffled": [], "zeroed": [], "text_shuffled": [], "floor": []}
    bucket_hist_logged = False
    samples_seen = 0
    samples_in_bucket = 0

    modes = ["baseline"]
    if args.shuffle_mode in ("all", "shuffle"):
        modes.append("shuffled")
    if args.shuffle_mode in ("all", "zero"):
        modes.append("zeroed")
    if args.shuffle_mode in ("all", "text"):
        modes.append("text_shuffled")
    if args.shuffle_mode in ("all", "floor"):
        modes.append("floor")

    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= args.max_batches:
                break
            if batch is None or "pixel_values" not in batch:
                continue

            grids = batch["_per_sample_grids"]
            B = batch["continuous_actions"].shape[0]
            samples_seen += B

            if not bucket_hist_logged:
                from collections import Counter
                hist = Counter(
                    (tuple(g.shape) if g is not None else None, patch_count(g))
                    for g in grids
                )
                print(f"[batch 0] image-grid bucket histogram: {dict(hist)}")
                bucket_hist_logged = True

            # Baseline
            base_batch = {k: v for k, v in batch.items() if not k.startswith("_")}
            base_actions = base_batch["continuous_actions"].clone()
            l_base = run_one(model, kv_capture, mixed_transform, action_expert,
                             base_batch, device, args.num_samples)
            losses["baseline"].append(l_base)

            if "shuffled" in modes:
                perm, in_bucket = shuffle_within_buckets(grids, g)
                samples_in_bucket += sum(in_bucket)
                shuf_batch, _ = apply_shuffle(
                    {**batch, "continuous_actions": base_actions.clone()}, perm, in_bucket
                )
                l_shuf = run_one(model, kv_capture, mixed_transform, action_expert,
                                 shuf_batch, device, args.num_samples)
                losses["shuffled"].append(l_shuf)

            if "zeroed" in modes:
                z_batch = apply_zero({**batch, "continuous_actions": base_actions.clone()})
                l_zero = run_one(model, kv_capture, mixed_transform, action_expert,
                                 z_batch, device, args.num_samples)
                losses["zeroed"].append(l_zero)

            if "text_shuffled" in modes:
                # Reuse bucket-aware perm so the (now-wrong) text's image-token
                # count still matches the (original) pixel_values' patch count.
                perm_txt, _ = shuffle_within_buckets(grids, g)
                t_batch = apply_text_shuffle(
                    {**batch, "continuous_actions": base_actions.clone()}, perm_txt
                )
                l_txt = run_one(model, kv_capture, mixed_transform, action_expert,
                                t_batch, device, args.num_samples)
                losses["text_shuffled"].append(l_txt)

            if "floor" in modes:
                f_batch = {**batch, "continuous_actions": base_actions.clone()}
                f_batch = {k: v for k, v in f_batch.items() if not k.startswith("_")}
                l_floor = run_one(model, kv_capture, mixed_transform, action_expert,
                                  f_batch, device, args.num_samples,
                                  predict_zero=True)
                losses["floor"].append(l_floor)

            line = f"[{i:03d}]  baseline={l_base:.5f}"
            if "shuffled" in modes:
                line += f"  shuffled={losses['shuffled'][-1]:.5f}"
            if "zeroed" in modes:
                line += f"  zeroed={losses['zeroed'][-1]:.5f}"
            if "text_shuffled" in modes:
                line += f"  text_shuf={losses['text_shuffled'][-1]:.5f}"
            if "floor" in modes:
                line += f"  floor={losses['floor'][-1]:.5f}"
            print(line)

    print()
    print("=" * 60)
    print(f"Samples seen:        {samples_seen}")
    print(f"Samples in bucket:   {samples_in_bucket}  "
          f"(rest were singletons that could not be shuffled)")
    print("-" * 60)

    def avg(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    base = avg(losses["baseline"])
    print(f"loss_baseline:  {base:.5f}")
    if losses["shuffled"]:
        shuf = avg(losses["shuffled"])
        print(f"loss_shuffled:  {shuf:.5f}    "
              f"Δ={shuf - base:+.5f}    ratio={shuf / base:.3f}")
    if losses["zeroed"]:
        z = avg(losses["zeroed"])
        print(f"loss_zeroed:    {z:.5f}    "
              f"Δ={z - base:+.5f}    ratio={z / base:.3f}")
    if losses["text_shuffled"]:
        t = avg(losses["text_shuffled"])
        print(f"loss_text_shuf: {t:.5f}    "
              f"Δ={t - base:+.5f}    ratio={t / base:.3f}")
    if losses["floor"]:
        f_loss = avg(losses["floor"])
        print(f"loss_floor:     {f_loss:.5f}    "
              f"(predict-zero floor; baseline/floor = {base / f_loss:.3f})")
        gap = f_loss - base
        if gap > 0:
            print(f"  → model has improved {gap:.4f} ({(gap/f_loss)*100:.1f}%) "
                  f"below the marginal floor")
    print("=" * 60)
    print()
    print("Decision rule (see plan):")
    print("  ratio < 1.05  → vision essentially unused (BC-marginal collapse confirmed)")
    print("  1.05–1.25     → vision used but weakly")
    print("  > 1.25        → vision is doing real work; collapse hypothesis wrong")


if __name__ == "__main__":
    main()
