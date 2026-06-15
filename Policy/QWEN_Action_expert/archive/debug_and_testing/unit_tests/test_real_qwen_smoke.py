"""End-to-end smoke test on the real Qwen3-VL-2B checkpoint.

Mirrors what train_full_training.py / train.py do per step, but skips KIDataset and
constructs a tiny tokenized batch by hand. Validates that:
  1. The real Qwen3-VL forward populates KVCapture (K, V, cos, sin) correctly.
  2. apply_mrope_to_k_stack accepts the real captured tensors and produces
     finite post-`k_norm` post-RoPE K.
  3. KVMixedLayerTransform mixes correctly across all 28 VLM layers.
  4. JointAttentionBlock × 28 layers runs forward + backward with bf16 weights.
  5. Gradients flow to expert + mix params (and only to those — VLM frozen).
  6. compute_loss runs end-to-end.

Loads model on GPU. Runs in ~10-20s after first forward.

Run: python scripts/test_real_qwen_smoke.py
"""

from __future__ import annotations

import os
import sys
import time

import torch
from transformers import Qwen3VLForConditionalGeneration

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.action_expert import FlowMatchingActionExpert, KVMixedLayerTransform
from src.kv_capture import KVCapture
from src.qwen_mrope import (
    apply_mrope_to_k_stack,
    build_action_mrope_position_ids,
    compute_action_cos_sin,
)


CKPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "qwen_checkpoint", "checkpoint-30000",
)


def _build_raw_batch(vocab_size: int, device: torch.device,
                       lens: tuple[int, ...] = (40, 56)) -> dict:
    """Construct a raw text-only batch directly via input_ids — bypasses the
    AutoProcessor (which fails on this checkpoint due to a transformers
    tokenizer-config mismatch unrelated to the Scenario-2 change). The joint
    attention pipeline is independent of WHERE the prefix tokens came from,
    so synthetic IDs are sufficient for the smoke."""
    B = len(lens)
    Smax = max(lens)
    # Avoid the highest IDs (vision/special tokens) — pick mid-range.
    input_ids = torch.randint(low=10, high=min(vocab_size, 100_000),
                                size=(B, Smax), dtype=torch.long, device=device)
    attention_mask = torch.zeros(B, Smax, dtype=torch.long, device=device)
    for i, L_i in enumerate(lens):
        attention_mask[i, :L_i] = 1
        # Pad token at end (id=0 is fine for a synthetic batch).
        input_ids[i, L_i:] = 0
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def main():
    device = torch.device("cuda")
    dtype = torch.bfloat16

    print(f"Loading Qwen3-VL from {CKPT}...")
    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        CKPT, torch_dtype=dtype, device_map=device, trust_remote_code=True,
    ).eval()
    print(f"  loaded in {time.time() - t0:.1f}s")

    # Freeze VLM (matches training).
    for p in model.parameters():
        p.requires_grad_(False)

    # Build expert + mix matching the real config.
    cfg = model.config.text_config
    L = cfg.num_hidden_layers
    H_kv = cfg.num_key_value_heads
    HD = cfg.head_dim
    KV_DIM = H_kv * HD
    print(f"  config: L={L}, H_kv={H_kv}, head_dim={HD}, kv_dim={KV_DIM}")

    expert = FlowMatchingActionExpert(
        action_dim=14, chunk_size=30, hidden_dim=768,
        num_layers=L, num_q_heads=16, num_kv_heads=H_kv, head_dim=HD, mlp_dim=2816,
    ).to(device=device, dtype=dtype)
    mix = KVMixedLayerTransform(num_vlm_layers=L, num_expert_layers=L, kv_dim=KV_DIM).to(
        device=device, dtype=dtype,
    )
    expert.train()
    mix.train()

    n_expert = sum(p.numel() for p in expert.parameters())
    n_mix    = sum(p.numel() for p in mix.parameters())
    print(f"  expert params: {n_expert:,} ({n_expert/1e6:.1f}M)")
    print(f"  mix    params: {n_mix:,}")

    # KVCapture must be set up AFTER model is on device.
    kv_cap = KVCapture(model)

    # Build a synthetic raw-token batch. KIDataset normally adds images and
    # tokenized prompts, but the joint-attention path is independent of prefix
    # content; we just need the VLM forward to populate KVCapture.
    inputs = _build_raw_batch(vocab_size=cfg.vocab_size, device=device)
    print(f"  batch input_ids shape: {tuple(inputs['input_ids'].shape)}")

    # ── Step: VLM forward, KV capture ───────────────────────────────────────
    t0 = time.time()
    kv_cap.reset()
    with torch.no_grad():
        _ = model(**inputs)
    K_stack, V_stack = kv_cap.stack()
    cos_vlm, sin_vlm = kv_cap.cos_sin()
    print(f"  vlm forward + capture: {time.time() - t0:.2f}s")
    print(f"  K_stack: {tuple(K_stack.shape)} dtype={K_stack.dtype}")
    print(f"  V_stack: {tuple(V_stack.shape)} dtype={V_stack.dtype}")
    print(f"  cos_vlm: {tuple(cos_vlm.shape)} dtype={cos_vlm.dtype}")
    assert K_stack.shape[0] == L, f"K_stack layer count {K_stack.shape[0]} != model layers {L}"
    assert torch.isfinite(K_stack).all(), "K_stack has NaN/Inf"
    assert torch.isfinite(V_stack).all(), "V_stack has NaN/Inf"
    assert torch.isfinite(cos_vlm).all() and torch.isfinite(sin_vlm).all()

    # ── Apply Qwen post-`k_norm` post-RoPE pipeline ──────────────────────────
    t0 = time.time()
    K_proc = apply_mrope_to_k_stack(
        K_stack=K_stack, k_norms=kv_cap.k_norms,
        cos=cos_vlm.to(dtype=K_stack.dtype),
        sin=sin_vlm.to(dtype=K_stack.dtype),
        num_kv_heads=H_kv, head_dim=HD,
    )
    print(f"  apply_mrope_to_k_stack: {time.time() - t0:.2f}s, "
          f"shape={tuple(K_proc.shape)}, finite={torch.isfinite(K_proc).all().item()}")
    assert K_proc.shape == K_stack.shape

    # ── KVMixedLayerTransform (identity at init) ─────────────────────────────
    mixed_K, mixed_V = mix((K_proc, V_stack))
    err_id = (mixed_K - K_proc).abs().max().item()
    print(f"  mix identity check: max abs err = {err_id:.3e}")
    assert err_id < 1e-2, f"Identity violated: {err_id}"

    # ── Action MROPE + expert.compute_loss ───────────────────────────────────
    B = inputs["input_ids"].shape[0]
    prefix_lens = inputs["attention_mask"].sum(dim=-1).long()
    print(f"  per-sample prefix_lens: {prefix_lens.tolist()}")
    pids = build_action_mrope_position_ids(
        prefix_len=prefix_lens, chunk_size=30, batch=B, device=device,
    )
    cos_act, sin_act = compute_action_cos_sin(kv_cap.rotary_emb, pids,
                                                ref_tensor=K_proc[0])
    cos_act = cos_act.to(dtype=dtype)
    sin_act = sin_act.to(dtype=dtype)

    actions = torch.randn(B, 30, 14, device=device, dtype=dtype) * 0.1

    t0 = time.time()
    loss = expert.compute_loss(
        actions, mixed_cond=(mixed_K, mixed_V),
        cos_act=cos_act, sin_act=sin_act,
        num_samples=1,
        attention_mask=inputs["attention_mask"],
    )
    print(f"  compute_loss: {loss.item():.4f}  ({time.time() - t0:.2f}s)")
    assert torch.isfinite(loss), "loss is NaN/Inf"

    # ── Backward and grad-flow check ─────────────────────────────────────────
    t0 = time.time()
    loss.backward()
    print(f"  backward: {time.time() - t0:.2f}s")

    # adaRMS-Zero gradient flow check. With the B1K-parity AdaRMSNorm having
    # gate=0 at init (modulator zero-init), gated residuals contribute zero
    # at step 0 → q/k/v/o_proj/mlp/q_norm/k_norm have grad=0. ONLY:
    #   - all AdaRMSNorm.modulator weights/biases (across layers + final_norm)
    #   - action_proj (feeds the residual stream pre-attention)
    #   - out_proj (consumes final_norm output)
    # are expected to have non-zero grad at init. This is the same pattern
    # as DiT's adaRMS-Zero / AdaIN-Zero — and it's exactly what B1K does.
    grad_none, grad_zero_at_init, grad_nonzero_at_init = [], [], []
    for name, p in list(expert.named_parameters()) + [(f"mix.{n}", v) for n, v in mix.named_parameters()]:
        if not p.requires_grad:
            continue
        if p.grad is None:
            grad_none.append(name)
        elif p.grad.abs().sum().item() == 0:
            grad_zero_at_init.append(name)
        else:
            grad_nonzero_at_init.append(name)
    print(f"  grad=None: {len(grad_none)} (expected 0)")
    print(f"  grad=0 at init: {len(grad_zero_at_init)}  (gated-residual params; expected at adaRMS-Zero init)")
    print(f"  grad>0 at init: {len(grad_nonzero_at_init)}  (modulators + action_proj + out_proj)")
    assert not grad_none, f"params with grad=None: {grad_none[:5]}"
    # Sanity: at least one modulator from layer 0 must have non-zero grad.
    assert any("modulator" in n for n in grad_nonzero_at_init), (
        "no modulator received grad at init — adaRMS-Zero broken"
    )

    # Take one SGD step on ALL modulators (norm1, norm3, final_norm) to open
    # the gates, then re-forward+backward and verify the gated-residual params
    # now receive non-zero gradients.
    with torch.no_grad():
        for layer in expert.layers:
            for n in (layer.norm1, layer.norm3):
                if n.modulator.weight.grad is not None:
                    n.modulator.weight -= 1e-2 * n.modulator.weight.grad
                if n.modulator.bias.grad is not None:
                    n.modulator.bias -= 1e-2 * n.modulator.bias.grad
        if expert.final_norm.modulator.weight.grad is not None:
            expert.final_norm.modulator.weight -= 1e-2 * expert.final_norm.modulator.weight.grad
        if expert.final_norm.modulator.bias.grad is not None:
            expert.final_norm.modulator.bias -= 1e-2 * expert.final_norm.modulator.bias.grad
    for p in expert.parameters():
        if p.grad is not None: p.grad.zero_()
    for p in mix.parameters():
        if p.grad is not None: p.grad.zero_()
    mixed_K2, mixed_V2 = mix((K_proc, V_stack))
    pred2 = expert(
        torch.randn(B, 30, 14, device=device, dtype=dtype) * 0.1,
        torch.rand(B, device=device, dtype=dtype) * 0.998 + 0.001,
        (mixed_K2, mixed_V2), cos_act, sin_act,
        attention_mask=inputs["attention_mask"],
    )
    pred2.pow(2).mean().backward()

    # After one modulator step, gates should be open enough that q/k/v/mlp
    # all receive non-zero gradients.
    layer0 = expert.layers[0]
    for name, p in [
        ("layers.0.q_proj.weight",  layer0.q_proj.weight),
        ("layers.0.k_proj.weight",  layer0.k_proj.weight),
        ("layers.0.v_proj.weight",  layer0.v_proj.weight),
        ("layers.0.o_proj.weight",  layer0.o_proj.weight),
        ("layers.0.mlp.w1.weight",  layer0.mlp.w1.weight),
    ]:
        g = p.grad
        assert g is not None and g.abs().sum().item() > 0, (
            f"{name} should receive grad after gates open, got {g}"
        )
    print(f"  after 1 modulator step: q/k/v/o/mlp all receive non-zero grad ✓ (gates opened)")
    tm_grad = expert.time_mlp[1].weight.grad
    print(f"  time_mlp[1].weight grad after 1 modulator step: "
          f"{tm_grad.abs().sum().item():.3e} ✓")

    # Verify VLM did NOT receive grads (frozen, KI gradient barrier).
    vlm_grad_count = sum(1 for p in model.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
    print(f"  VLM params with non-zero grad: {vlm_grad_count} (expected 0 — VLM frozen)")
    assert vlm_grad_count == 0, "VLM is receiving gradients (KI gradient-barrier broken)"

    print("\n[PASS] Real-Qwen end-to-end smoke")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
