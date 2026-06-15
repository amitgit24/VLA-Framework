"""MROPE consistency gate test for the Scenario-2 (B1K-parity) joint attention.

Proves that we can reproduce Qwen3-VL's internal post-RoPE K from the K we
capture via `KVCapture` (post-k_proj, pre-k_norm, pre-RoPE), using only:
  - the captured K [B, seq, num_kv_heads * head_dim]
  - the captured (cos, sin) from the model's rotary_emb
  - the layer's k_norm weights

This is the gate test from the plan. If it fails, the joint-attention design
fails — the action expert would see VLM keys at the wrong phase.

Runs in ~1 second on CPU with a tiny synthetic config that mirrors the real
Qwen3-VL-2B mrope_section=[24, 20, 20], head_dim=128, num_kv_heads=8 layout.

Usage:
    python scripts/test_mrope_consistency.py
"""

import torch

from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextAttention,
    Qwen3VLTextRotaryEmbedding,
    Qwen3VLTextRMSNorm,
    apply_rotary_pos_emb,
)
import transformers.models.qwen3_vl.modeling_qwen3_vl as qwen3_vl_mod


def _build_tiny_config() -> Qwen3VLTextConfig:
    """Tiny config matching real Qwen3-VL-2B MROPE structure: head_dim=128,
    num_kv_heads=8, mrope_section=[24, 20, 20], rope_theta=5e6. We shrink
    hidden_size and num_attention_heads to keep the test cheap."""
    return Qwen3VLTextConfig(
        hidden_size=2048,
        intermediate_size=2048,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=4096,
        rope_theta=5_000_000,
        rope_scaling={
            "rope_type": "default",
            "mrope_interleaved": True,
            "mrope_section": [24, 20, 20],
        },
        attention_bias=False,
        rms_norm_eps=1e-6,
        vocab_size=151936,
        attn_implementation="eager",
    )


def _build_position_ids(batch: int, seq: int, device: torch.device) -> torch.Tensor:
    """Text-style MROPE position_ids: all 3 channels equal (T==H==W)."""
    base = torch.arange(seq, device=device).unsqueeze(0).expand(batch, -1)  # [B, seq]
    return base.unsqueeze(0).expand(3, -1, -1).contiguous()  # [3, B, seq]


def _reproduce_post_rope_k(
    pre_norm_k_flat: torch.Tensor,  # [B, seq, num_kv_heads * head_dim]
    k_norm: Qwen3VLTextRMSNorm,
    cos: torch.Tensor,  # [B, seq, head_dim]
    sin: torch.Tensor,  # [B, seq, head_dim]
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Production-equivalent reproduction of Qwen's post-RoPE K from the
    captured pre-norm K. This is exactly what the joint-attention block in
    `action_expert.py` will do at every layer."""
    B, S, _ = pre_norm_k_flat.shape
    # Reshape to per-head layout: [B, seq, num_kv_heads, head_dim]
    k = pre_norm_k_flat.view(B, S, num_kv_heads, head_dim)
    # k_norm operates on head_dim (per-head normalization) — Qwen3VLTextRMSNorm
    # was constructed with hidden_size=head_dim, so it RMS-norms over the last
    # axis exactly.
    k = k_norm(k)
    # Transpose to attention-friendly [B, num_kv_heads, seq, head_dim]
    k = k.transpose(1, 2)
    # Use the same apply_rotary_pos_emb that Qwen3VLTextAttention.forward uses.
    # We need a query tensor of matching shape but only K's output matters; pass
    # zeros for q so we don't waste time.
    q_dummy = torch.zeros_like(k)
    _, k_rot = apply_rotary_pos_emb(q_dummy, k, cos, sin)
    return k_rot  # [B, num_kv_heads, seq, head_dim]


def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32  # use fp32 for the test — bf16 would mask precision issues

    config = _build_tiny_config()
    B, S = 2, 17
    H = config.num_key_value_heads     # 8
    D = config.head_dim                 # 128
    HID = config.hidden_size            # 2048

    # Build a single attention layer (Qwen3-VL's). Initialize randomly.
    attn = Qwen3VLTextAttention(config, layer_idx=0).to(device=device, dtype=dtype)
    rotary_emb = Qwen3VLTextRotaryEmbedding(config=config).to(device=device)
    attn.eval()

    # Inputs.
    hidden_states = torch.randn(B, S, HID, device=device, dtype=dtype)
    position_ids = _build_position_ids(B, S, device)            # [3, B, S]
    cos, sin = rotary_emb(hidden_states, position_ids)           # each [B, S, D]
    # Build a causal mask Qwen3VLTextAttention expects.
    attn_mask = torch.zeros(B, 1, S, S, device=device, dtype=dtype)
    causal = torch.triu(torch.ones(S, S, device=device, dtype=torch.bool), diagonal=1)
    attn_mask = attn_mask.masked_fill(causal, torch.finfo(dtype).min)

    # --- Capture mechanisms ---
    # (a) Hook k_proj to capture pre-norm pre-RoPE K (this is what KVCapture does).
    captured = {}
    def k_proj_hook(_module, _inputs, output):
        captured["pre_norm_k"] = output.detach().clone()
    attn.k_proj.register_forward_hook(k_proj_hook)

    # (b) Monkey-patch apply_rotary_pos_emb to also record its post-RoPE K
    #     output. We restore after the forward so the test is self-contained.
    real_apply_rope = qwen3_vl_mod.apply_rotary_pos_emb
    def apply_rope_recording(q, k, cos_, sin_, position_ids=None, unsqueeze_dim=1):
        q_out, k_out = real_apply_rope(q, k, cos_, sin_, position_ids, unsqueeze_dim)
        captured["post_rope_k_truth"] = k_out.detach().clone()
        return q_out, k_out
    qwen3_vl_mod.apply_rotary_pos_emb = apply_rope_recording

    try:
        with torch.no_grad():
            attn(hidden_states, position_embeddings=(cos, sin), attention_mask=attn_mask)
    finally:
        qwen3_vl_mod.apply_rotary_pos_emb = real_apply_rope

    # --- Reproduce externally ---
    pre_norm_k_flat = captured["pre_norm_k"]   # [B, S, H*D] (post k_proj, pre k_norm)
    truth = captured["post_rope_k_truth"]       # [B, H, S, D]

    reproduced = _reproduce_post_rope_k(
        pre_norm_k_flat=pre_norm_k_flat,
        k_norm=attn.k_norm,
        cos=cos,
        sin=sin,
        num_kv_heads=H,
        head_dim=D,
    )

    # Compare.
    assert reproduced.shape == truth.shape, (reproduced.shape, truth.shape)
    abs_err = (reproduced - truth).abs()
    rel_err = abs_err / truth.abs().clamp_min(1e-6)
    max_abs = abs_err.max().item()
    mean_abs = abs_err.mean().item()
    max_rel = rel_err.max().item()
    cosine = torch.nn.functional.cosine_similarity(
        reproduced.flatten(), truth.flatten(), dim=0
    ).item()

    print("=== MROPE Consistency Test ===")
    print(f"Shapes: reproduced={tuple(reproduced.shape)}, truth={tuple(truth.shape)}")
    print(f"Max abs error : {max_abs:.3e}")
    print(f"Mean abs error: {mean_abs:.3e}")
    print(f"Max rel error : {max_rel:.3e}")
    print(f"Cosine sim    : {cosine:.10f}")

    # In fp32 with deterministic ops, the reproduction should be bit-identical
    # (same function, same inputs). Allow a tiny tolerance for any non-deterministic
    # reduction order in matmul kernels.
    tolerance = 1e-5
    if max_abs < tolerance:
        print(f"\n[PASS] Reproduction matches Qwen's internal post-RoPE K within {tolerance:.0e}.")
        return 0
    else:
        print(f"\n[FAIL] Reproduction error {max_abs:.3e} exceeds tolerance {tolerance:.0e}.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
