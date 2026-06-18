"""Smoke + identity-at-step-0 test for the joint-attention FlowMatchingActionExpert.

Builds a small expert (4 layers, full Qwen3-VL-2B head geometry) plus fake
"already Qwen-processed" K/V tensors and verifies:
  1. Forward pass runs cleanly, output shape = [B, chunk, action_dim].
  2. Output is finite (no NaN / Inf).
  3. KVMixedLayerTransform's identity-at-step-0 actually produces VLM-K-equal
     mixed K (no random projection bridge between VLM and expert).
  4. compute_loss runs end-to-end with cos_act/sin_act plumbed in.

Runs on CPU in a few seconds — no checkpoint, no real Qwen.
"""

from __future__ import annotations

import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.action_expert import (
    FlowMatchingActionExpert,
    KVMixedLayerTransform,
)
from src.qwen_mrope import (
    build_action_mrope_position_ids,
    compute_action_cos_sin,
)


def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    # Mirror Qwen3-VL-2B head config; small layer count for speed.
    L_VLM, L_EXP = 4, 4
    NUM_KV_HEADS, NUM_Q_HEADS, HEAD_DIM = 8, 16, 128
    KV_DIM = NUM_KV_HEADS * HEAD_DIM    # 1024
    HIDDEN = 768
    CHUNK, ACTION_DIM = 30, 14
    B, PREFIX = 2, 17

    expert = FlowMatchingActionExpert(
        action_dim=ACTION_DIM,
        chunk_size=CHUNK,
        hidden_dim=HIDDEN,
        num_layers=L_EXP,
        num_q_heads=NUM_Q_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        mlp_dim=2816,
    ).to(device=device, dtype=dtype)

    mix = KVMixedLayerTransform(
        num_vlm_layers=L_VLM, num_expert_layers=L_EXP, kv_dim=KV_DIM
    ).to(device=device, dtype=dtype)

    # Fake "already Qwen-processed" K/V stacks (shape and dtype as expected).
    K_processed = torch.randn(L_VLM, B, PREFIX, KV_DIM, device=device, dtype=dtype) * 0.1
    V_raw       = torch.randn(L_VLM, B, PREFIX, KV_DIM, device=device, dtype=dtype) * 0.1

    # Identity-at-step-0 check: KVMixedLayerTransform inits to identity.
    with torch.no_grad():
        mixed_K, mixed_V = mix((K_processed, V_raw))
    # mixed[i] should equal K_processed[i] (and V_raw[i]) at step 0 because
    # identity coeffs and zero biases. Allow tiny fp slack.
    err_k = (mixed_K - K_processed).abs().max().item()
    err_v = (mixed_V - V_raw).abs().max().item()
    print(f"[identity@0] mixed_K vs K_processed max abs err = {err_k:.3e}")
    print(f"[identity@0] mixed_V vs V_raw       max abs err = {err_v:.3e}")
    assert err_k < 1e-6, "KVMixedLayerTransform is not identity at init for K!"
    assert err_v < 1e-6, "KVMixedLayerTransform is not identity at init for V!"

    # Build fake action MROPE cos/sin via Qwen's rotary_emb.
    cfg = Qwen3VLTextConfig(
        hidden_size=2048, num_attention_heads=NUM_Q_HEADS, num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM, max_position_embeddings=4096, rope_theta=5_000_000,
        rope_scaling={"rope_type": "default", "mrope_interleaved": True,
                      "mrope_section": [24, 20, 20]},
        attention_bias=False, rms_norm_eps=1e-6, vocab_size=151936,
    )
    rotary = Qwen3VLTextRotaryEmbedding(config=cfg).to(device)
    action_pids = build_action_mrope_position_ids(prefix_len=PREFIX, chunk_size=CHUNK,
                                                   batch=B, device=device)  # [3, B, chunk]
    ref = torch.empty(0, device=device, dtype=dtype)
    cos_act, sin_act = compute_action_cos_sin(rotary, action_pids, ref)
    print(f"[mrope] cos_act={tuple(cos_act.shape)} sin_act={tuple(sin_act.shape)}")
    assert cos_act.shape == (B, CHUNK, HEAD_DIM)

    # Forward pass.
    x_t = torch.randn(B, CHUNK, ACTION_DIM, device=device, dtype=dtype) * 0.1
    t = torch.rand(B, device=device, dtype=dtype) * 0.998 + 0.001
    attn_mask_hf = torch.ones(B, PREFIX, device=device, dtype=torch.long)
    fast_mask = torch.zeros(B, PREFIX, device=device, dtype=torch.bool)

    out = expert(
        x_t, t, (mixed_K, mixed_V), cos_act, sin_act,
        attention_mask=attn_mask_hf, fast_token_mask=fast_mask,
    )
    print(f"[forward] out shape = {tuple(out.shape)}")
    assert out.shape == (B, CHUNK, ACTION_DIM)
    assert torch.isfinite(out).all(), "Output contains NaN or Inf!"
    print(f"[forward] out stats: mean={out.mean().item():.3e} std={out.std().item():.3e}")

    # compute_loss smoke.
    actions = torch.randn(B, CHUNK, ACTION_DIM, device=device, dtype=dtype) * 0.1
    loss = expert.compute_loss(
        actions, (mixed_K, mixed_V), cos_act, sin_act,
        num_samples=1,
        attention_mask=attn_mask_hf,
        fast_token_mask=fast_mask,
    )
    print(f"[loss] {loss.item():.6f}")
    assert torch.isfinite(loss), "Loss is NaN or Inf!"
    loss.backward()
    print(f"[backward] OK")

    # Param count.
    n_params = sum(p.numel() for p in expert.parameters() if p.requires_grad)
    n_params += sum(p.numel() for p in mix.parameters() if p.requires_grad)
    print(f"[params] expert + mix = {n_params:,} ({n_params/1e6:.1f}M)")

    print("\n[PASS] joint-attention forward + backward smoke test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
