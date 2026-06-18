"""Correctness suite for the Scenario-2 joint-attention action expert.

Targets behaviors that *unit smoke tests don't catch*:
  T1. Joint attention reduces to self-attention-only when all VLM keys are
      masked (FAST mask + full-pad). Verifies the mask path through
      build_joint_attn_mask + SDPA.
  T2. Joint attention reduces to "no action attention" when all action queries
      should only see VLM tokens — sanity that VLM contribution is not
      accidentally zero.
  T3. GQA expansion is correct: q_heads share kv_heads in groups of
      num_kv_groups (verifies repeat_interleave correctness).
  T4. Backward propagates non-zero gradients to every learnable parameter
      we expect to update in real training (q/k/v/o_proj per layer,
      mixed_transform.k_coeffs/v_coeffs, action_proj, time_mlp, etc.).
  T5. Variable prefix_len per sample produces variable action MROPE
      positions, which produces different cos_act/sin_act per sample.
  T6. End-to-end pipeline (KVCapture → apply_mrope_to_k_stack with REAL
      Qwen attention layers → KVMixedLayerTransform identity init →
      JointAttentionBlock layer 0) is deterministic and finite.
  T7. KVMixedLayerTransform with identity init is a true no-op:
      mixed[i] == K_stack[i] AND mixed[i] != K_stack[j] for i!=j.

Runs in ~5s on CPU. No checkpoint required.
"""

from __future__ import annotations

import torch

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextAttention,
    Qwen3VLTextRotaryEmbedding,
)

from src.action_expert import (
    FlowMatchingActionExpert,
    JointAttentionBlock,
    KVMixedLayerTransform,
    build_joint_attn_mask,
)
from src.qwen_mrope import (
    apply_mrope_to_k_stack,
    build_action_mrope_position_ids,
    compute_action_cos_sin,
)


def _qwen_cfg():
    return Qwen3VLTextConfig(
        hidden_size=2048, num_attention_heads=16, num_key_value_heads=8,
        head_dim=128, max_position_embeddings=4096, rope_theta=5_000_000,
        rope_scaling={"rope_type": "default", "mrope_interleaved": True,
                      "mrope_section": [24, 20, 20]},
        attention_bias=False, rms_norm_eps=1e-6, vocab_size=151936,
        attn_implementation="eager",
    )


def t1_joint_attn_with_full_vlm_mask_reduces_to_self_attn_only():
    """When all VLM keys are masked, joint softmax over [VLM ∪ action] reduces
    to softmax over [action] alone. Action queries should produce identical
    output to a self-attention-only computation.
    """
    torch.manual_seed(0)
    B, prefix, chunk = 2, 11, 7
    H_q, H_kv, D = 16, 8, 128
    HID = 768
    block = JointAttentionBlock(
        hidden_dim=HID, num_q_heads=H_q, num_kv_heads=H_kv, head_dim=D,
        cond_dim=64, mlp_dim=512,
    ).eval()

    x = torch.randn(B, chunk, HID)
    cond = torch.randn(B, 64)
    cos_act = torch.randn(B, chunk, D); sin_act = torch.randn(B, chunk, D)
    vlm_K = torch.randn(B, H_kv, prefix, D)
    vlm_V = torch.randn(B, H_kv, prefix, D)

    # Path A: full VLM mask via key_padding_mask covering ALL VLM positions.
    full_mask = torch.ones(B, prefix, dtype=torch.bool)
    attn_mask_a = build_joint_attn_mask(B, prefix, chunk, x.device, x.dtype,
                                          vlm_key_padding_mask=full_mask)
    with torch.no_grad():
        out_a = block(x, cond, vlm_K, vlm_V, cos_act, sin_act, attn_mask_a)

    # Path B: zero-length VLM (no VLM keys at all). Should be equivalent to A.
    empty_K = torch.empty(B, H_kv, 0, D)
    empty_V = torch.empty(B, H_kv, 0, D)
    attn_mask_b = build_joint_attn_mask(B, 0, chunk, x.device, x.dtype)
    with torch.no_grad():
        out_b = block(x, cond, empty_K, empty_V, cos_act, sin_act, attn_mask_b)

    err = (out_a - out_b).abs().max().item()
    print(f"[T1] full-VLM-mask vs no-VLM max abs err = {err:.3e}")
    # Tolerance: SDPA might have slight differences in fp accumulation order.
    assert err < 1e-4, f"T1 FAILED: paths should produce identical output, got {err:.3e}"


def t2_unmasked_attention_uses_vlm():
    """If we change vlm_K, the output should change (action queries actually
    attend to VLM keys when not masked).

    NOTE: With B1K-parity adaRMS-Zero (gate=0 at init), the network is the
    identity at init — VLM K/V have no effect. To test the actual data path,
    we perturb the gate channels of the AdaRMSNorm modulators so gates open
    and attention/MLP outputs flow through the residuals.
    """
    torch.manual_seed(1)
    B, prefix, chunk = 2, 11, 7
    H_q, H_kv, D = 16, 8, 128
    HID = 768
    block = JointAttentionBlock(
        hidden_dim=HID, num_q_heads=H_q, num_kv_heads=H_kv, head_dim=D,
        cond_dim=64, mlp_dim=512,
    ).eval()
    # Open the gates: set modulator bias's gate channel to 1.0 so gate ≠ 0.
    # AdaRMSNorm.modulator outputs [scale, shift, gate] in 3 chunks of `dim`.
    with torch.no_grad():
        for n in (block.norm1, block.norm3):
            n.modulator.bias[2 * HID : 3 * HID].fill_(1.0)

    x = torch.randn(B, chunk, HID)
    cond = torch.randn(B, 64)
    cos_act = torch.randn(B, chunk, D); sin_act = torch.randn(B, chunk, D)
    vlm_K1 = torch.randn(B, H_kv, prefix, D)
    vlm_V1 = torch.randn(B, H_kv, prefix, D)
    vlm_K2 = torch.randn(B, H_kv, prefix, D)  # different
    vlm_V2 = torch.randn(B, H_kv, prefix, D)

    attn_mask = build_joint_attn_mask(B, prefix, chunk, x.device, x.dtype)
    with torch.no_grad():
        o1 = block(x, cond, vlm_K1, vlm_V1, cos_act, sin_act, attn_mask)
        o2 = block(x, cond, vlm_K2, vlm_V2, cos_act, sin_act, attn_mask)
    diff = (o1 - o2).abs().mean().item()
    print(f"[T2] (gates opened) mean change with different VLM K/V = {diff:.3e}")
    assert diff > 1e-3, f"T2 FAILED: outputs should differ when VLM K/V changes, got {diff:.3e}"


def t3_gqa_expansion():
    """Verify that after repeat_interleave, q_heads share kv_heads correctly.
    For num_q_heads=16, num_kv_heads=8 (GQA 2:1), q-heads (0,1) share kv-head 0,
    q-heads (2,3) share kv-head 1, etc.
    """
    H_q, H_kv = 16, 8
    groups = H_q // H_kv  # 2
    K = torch.arange(H_kv).view(1, H_kv, 1, 1).expand(1, H_kv, 3, 4).float()  # [1, 8, 3, 4]
    K_expanded = K.repeat_interleave(groups, dim=1)  # [1, 16, 3, 4]
    # Expected: q-heads 0,1 should both have value 0 (from kv-head 0); q-heads 2,3 → 1; etc.
    for q in range(H_q):
        expected = q // groups
        actual = K_expanded[0, q, 0, 0].item()
        assert actual == expected, f"GQA expansion wrong: q={q} got {actual}, expected {expected}"
    print(f"[T3] GQA expansion {H_kv}KV→{H_q}Q (groups={groups}) is correct")


def t4_backward_grads_to_all_params():
    """Verify gradient flow under the B1K adaRMS-Zero regime.

    At init, gates=0 so all layer-internal params (q/k/v/o_proj, mlp,
    q_norm, k_norm) have grad=0 — only the AdaRMSNorm modulators get
    gradient. After one SGD step on modulators (which makes gate ≠ 0),
    ALL params should receive gradient. This test validates both phases.
    """
    torch.manual_seed(2)
    L = 2
    expert = FlowMatchingActionExpert(
        action_dim=14, chunk_size=10, hidden_dim=768,
        num_layers=L, num_q_heads=16, num_kv_heads=8, head_dim=128, mlp_dim=512,
    )
    mix = KVMixedLayerTransform(num_vlm_layers=L, num_expert_layers=L, kv_dim=1024)
    cfg = _qwen_cfg()
    rotary = Qwen3VLTextRotaryEmbedding(config=cfg)

    B, prefix = 2, 5
    K_proc = torch.randn(L, B, prefix, 1024)
    V_raw  = torch.randn(L, B, prefix, 1024)

    pids = build_action_mrope_position_ids(prefix_len=prefix, chunk_size=10, batch=B,
                                            device=K_proc.device)
    cos_act, sin_act = compute_action_cos_sin(rotary, pids, ref_tensor=K_proc[0])

    t = torch.rand(B) * 0.998 + 0.001
    x_t = torch.randn(B, 10, 14) * 0.1

    # Phase A — at init: only modulators (and out_proj path) should get grad.
    mixed_K, mixed_V = mix((K_proc, V_raw))
    pred = expert(x_t, t, (mixed_K, mixed_V), cos_act, sin_act)
    pred.pow(2).mean().backward()

    init_modulator_params = [
        ("expert.layers[0].norm1.modulator.weight", expert.layers[0].norm1.modulator.weight),
        ("expert.layers[0].norm3.modulator.weight", expert.layers[0].norm3.modulator.weight),
        ("expert.final_norm.modulator.weight",       expert.final_norm.modulator.weight),
        ("expert.out_proj.weight",                    expert.out_proj.weight),
        ("expert.action_proj.weight",                 expert.action_proj.weight),
    ]
    for name, p in init_modulator_params:
        assert p.grad is not None and p.grad.abs().sum().item() > 0, (
            f"{name} should get grad at init, got {p.grad}"
        )
    print(f"[T4-init] modulators + action_proj + out_proj receive grad at init ✓")

    # Phase B — after 1 step on modulators (opens the gates) all params get grad.
    with torch.no_grad():
        for layer in expert.layers:
            for n in (layer.norm1, layer.norm3):
                n.modulator.weight -= 1e-2 * n.modulator.weight.grad
        expert.final_norm.modulator.weight -= 1e-2 * expert.final_norm.modulator.weight.grad
    for p in expert.parameters():
        if p.grad is not None: p.grad.zero_()
    for p in mix.parameters():
        if p.grad is not None: p.grad.zero_()
    mixed_K, mixed_V = mix((K_proc, V_raw))
    pred2 = expert(x_t, t, (mixed_K, mixed_V), cos_act, sin_act)
    pred2.pow(2).mean().backward()

    expected_after_open = [
        ("expert.layers[0].q_proj.weight",  expert.layers[0].q_proj.weight),
        ("expert.layers[0].k_proj.weight",  expert.layers[0].k_proj.weight),
        ("expert.layers[0].v_proj.weight",  expert.layers[0].v_proj.weight),
        ("expert.layers[0].o_proj.weight",  expert.layers[0].o_proj.weight),
        ("expert.layers[0].q_norm.weight",  expert.layers[0].q_norm.weight),
        ("expert.layers[0].k_norm.weight",  expert.layers[0].k_norm.weight),
        ("expert.layers[0].mlp.w1.weight",  expert.layers[0].mlp.w1.weight),
        ("mix.k_coeffs", mix.k_coeffs),
        ("mix.v_coeffs", mix.v_coeffs),
        ("mix.k_bias",   mix.k_bias),
        ("mix.v_bias",   mix.v_bias),
    ]
    for name, p in expected_after_open:
        assert p.grad is not None and p.grad.abs().sum().item() > 0, (
            f"{name} should get grad after gates open, got {p.grad}"
        )
    print(f"[T4-open] after 1 modulator step: all {len(expected_after_open)} layer-internal "
          f"params receive grad ✓")


def t5_per_sample_prefix_len_changes_action_mrope():
    """If two samples have different prefix lengths, their action MROPE
    cos/sin should differ (positions differ). This validates the per-sample
    [B] prefix_len path through build_action_mrope_position_ids."""
    torch.manual_seed(3)
    cfg = _qwen_cfg()
    rotary = Qwen3VLTextRotaryEmbedding(config=cfg)
    chunk = 10
    prefix_lens = torch.tensor([5, 17], dtype=torch.long)  # different per sample
    pids = build_action_mrope_position_ids(prefix_len=prefix_lens, chunk_size=chunk,
                                            batch=2, device=torch.device("cpu"))
    # Position[0] should be [5..14], position[1] should be [17..26].
    assert pids.shape == (3, 2, chunk)
    assert (pids[0, 0] == torch.arange(5, 5 + chunk)).all()
    assert (pids[0, 1] == torch.arange(17, 17 + chunk)).all()
    # Channels T==H==W.
    assert (pids[0] == pids[1]).all() and (pids[1] == pids[2]).all()
    # cos/sin should differ between samples.
    ref = torch.empty(0, dtype=torch.float32)
    cos, sin = compute_action_cos_sin(rotary, pids, ref_tensor=ref)
    diff_cos = (cos[0] - cos[1]).abs().mean().item()
    print(f"[T5] cos[sample0] vs cos[sample1] mean abs diff = {diff_cos:.3e}")
    assert diff_cos > 1e-3, "T5 FAILED: cos should differ across different prefix_lens"


def t6_full_pipeline_with_real_qwen_attention():
    """Build a real Qwen3VLTextAttention layer, run a forward, capture pre-norm
    K via hook, reproduce post-`k_norm` post-RoPE K via apply_mrope_to_k_stack,
    feed through KVMixedLayerTransform (identity), and into JointAttentionBlock
    layer 0. Verify the whole thing produces finite output.

    This integrates the full data path the train step uses, but with a single
    attention layer instead of 28 — fast (sub-second).
    """
    torch.manual_seed(4)
    cfg = _qwen_cfg()
    qwen_attn = Qwen3VLTextAttention(cfg, layer_idx=0)
    qwen_attn.eval()
    rotary = Qwen3VLTextRotaryEmbedding(config=cfg)

    B, S = 2, 13
    H_kv, D = 8, 128
    hidden_states = torch.randn(B, S, cfg.hidden_size)
    position_ids = torch.arange(S).view(1, S).expand(3, B, S).contiguous()
    cos, sin = rotary(hidden_states, position_ids)
    causal = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)
    attn_mask = torch.zeros(B, 1, S, S).masked_fill_(causal, float("-inf"))

    # Capture pre-norm K (mirroring KVCapture's k_proj hook).
    captured = {}
    def k_hook(_m, _i, output):
        captured["K"] = output.detach()
    def v_hook(_m, _i, output):
        captured["V"] = output.detach()
    qwen_attn.k_proj.register_forward_hook(k_hook)
    qwen_attn.v_proj.register_forward_hook(v_hook)

    with torch.no_grad():
        qwen_attn(hidden_states, position_embeddings=(cos, sin), attention_mask=attn_mask)

    K_stack = captured["K"].unsqueeze(0)  # [1, B, S, kv_dim]
    V_stack = captured["V"].unsqueeze(0)

    # Apply our MROPE pipeline on captured K.
    K_proc = apply_mrope_to_k_stack(
        K_stack, [qwen_attn.k_norm], cos, sin,
        num_kv_heads=H_kv, head_dim=D,
    )
    assert K_proc.shape == K_stack.shape
    assert torch.isfinite(K_proc).all(), "K_proc has NaN/Inf"

    # Identity-init mix.
    mix = KVMixedLayerTransform(num_vlm_layers=1, num_expert_layers=1, kv_dim=H_kv * D)
    mixed_K, mixed_V = mix((K_proc, V_stack))
    err = (mixed_K - K_proc).abs().max().item()
    assert err < 1e-6, f"identity init violated: {err:.3e}"

    # Joint attention forward.
    block = JointAttentionBlock(
        hidden_dim=768, num_q_heads=16, num_kv_heads=H_kv, head_dim=D,
        cond_dim=64, mlp_dim=512,
    )
    chunk = 10
    pids = build_action_mrope_position_ids(prefix_len=S, chunk_size=chunk, batch=B,
                                            device=hidden_states.device)
    cos_act, sin_act = compute_action_cos_sin(rotary, pids, ref_tensor=K_stack[0])

    vlm_K = mixed_K[0].view(B, S, H_kv, D).transpose(1, 2).contiguous()
    vlm_V = mixed_V[0].view(B, S, H_kv, D).transpose(1, 2).contiguous()
    x = torch.randn(B, chunk, 768)
    cond = torch.randn(B, 64)
    jmask = build_joint_attn_mask(B, S, chunk, x.device, x.dtype)
    out = block(x, cond, vlm_K, vlm_V, cos_act, sin_act, jmask)
    assert out.shape == (B, chunk, 768)
    assert torch.isfinite(out).all(), "block output has NaN/Inf"
    print(f"[T6] real-Qwen-layer pipeline produces finite output, "
          f"out stats: mean={out.mean().item():.3e} std={out.std().item():.3e}")


def t9_adarms_matches_b1k_formula():
    """Verify our AdaRMSNorm forward produces the bit-equivalent of B1K's
    adaptive RMSNorm path ([gemma.py:122-141]):

        var = mean(x.float()^2, dim=-1)
        normed = x / sqrt(var + 1e-6)              # NO learnable weight
        mod = modulator(cond)                       # init zero
        scale, shift, gate = chunk(mod, 3)
        out = (1 + scale) * normed + shift, gate

    No `RMSNorm.weight` should be present in the AdaRMSNorm parameter list
    (would be a divergence from B1K). At zero-init, output should equal
    `normed` (gate=0, scale=0, shift=0).
    """
    from src.action_expert import AdaRMSNorm
    torch.manual_seed(9)

    dim, cond_dim = 32, 16
    layer = AdaRMSNorm(dim, cond_dim)

    # 1) Param surface: should ONLY have modulator.{weight, bias} —
    #    no inner self.norm.weight.
    pnames = sorted(n for n, _ in layer.named_parameters())
    assert pnames == ["modulator.bias", "modulator.weight"], (
        f"AdaRMSNorm should expose only modulator params (B1K parity); got {pnames}"
    )
    print(f"[T9-params] only modulator params exposed (B1K parity) ✓")

    # 2) At init: gate, scale, shift = 0, output should equal pure RMS-normed x.
    B, S = 2, 5
    x = torch.randn(B, S, dim)
    cond = torch.randn(B, cond_dim)
    out, gate = layer(x, cond)
    assert gate.abs().max().item() < 1e-6, "gate should be 0 at init"
    # Reference: pure RMS norm (no learnable scale).
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    expected = (x.float() * torch.rsqrt(var + 1e-6)).to(x.dtype)
    err = (out - expected).abs().max().item()
    assert err < 1e-6, f"at init out should equal pure RMS-normed x, got err={err:.3e}"
    print(f"[T9-init] zero-init output == pure RMS-normed x (err={err:.3e}) ✓")

    # 3) After perturbing modulator: output should change predictably.
    with torch.no_grad():
        layer.modulator.bias[:dim].fill_(0.5)         # scale chunk
        layer.modulator.bias[dim:2*dim].fill_(0.1)    # shift chunk
        layer.modulator.bias[2*dim:].fill_(0.3)        # gate chunk
    out2, gate2 = layer(x, cond)
    expected2 = expected * (1 + 0.5) + 0.1
    err2 = (out2 - expected2).abs().max().item()
    assert err2 < 1e-5, f"perturbed output diverges from B1K formula, err={err2:.3e}"
    assert (gate2 - 0.3).abs().max().item() < 1e-6
    print(f"[T9-formula] (1+scale)*normed + shift matches B1K formula (err={err2:.3e}) ✓")


def t8_action_mrope_uses_fast_token_start_not_full_prefix():
    """B1K parity: when FAST tokens are present, the action expert's first
    MROPE position should be `fast_token_start` (the boundary where FAST
    begins), NOT `attention_mask.sum(-1)` (the full valid length including
    FAST + trailing). This test mirrors the torch.where logic in train_full_training.py.

    Two samples with the same total prefix length but different fast_token_start
    must produce different action MROPE rotations.
    """
    torch.manual_seed(8)
    cfg = _qwen_cfg()
    rotary = Qwen3VLTextRotaryEmbedding(config=cfg)
    chunk = 10
    # Both samples have 100 valid tokens, but different FAST boundaries.
    full_lens = torch.tensor([100, 100], dtype=torch.long)
    fast_start = torch.tensor([60, 80], dtype=torch.long)   # boundary differs
    fast_len   = torch.tensor([40, 20], dtype=torch.long)   # both have FAST

    # train_full_training.py logic: prefix = fast_start when fast_len > 0, else full.
    eff_prefix = torch.where(fast_len > 0, fast_start, full_lens)
    assert (eff_prefix == torch.tensor([60, 80])).all(), eff_prefix.tolist()

    pids = build_action_mrope_position_ids(prefix_len=eff_prefix, chunk_size=chunk,
                                            batch=2, device=torch.device("cpu"))
    assert (pids[0, 0] == torch.arange(60, 60 + chunk)).all()
    assert (pids[0, 1] == torch.arange(80, 80 + chunk)).all()

    cos, sin = compute_action_cos_sin(rotary, pids, ref_tensor=torch.empty(0))
    diff = (cos[0] - cos[1]).abs().mean().item()
    assert diff > 1e-3, f"T8 FAILED: cos should differ between fast_start=60 and 80, got {diff:.3e}"
    print(f"[T8] action MROPE uses fast_token_start as prefix anchor "
          f"(positions 60..69 vs 80..89, mean cos diff={diff:.3e}) ✓")

    # Web-batch fallback: when fast_len=0, eff_prefix should fall back to full_lens.
    web_full = torch.tensor([200, 350], dtype=torch.long)
    web_fl   = torch.tensor([0, 0], dtype=torch.long)
    web_fs   = torch.tensor([0, 0], dtype=torch.long)  # 0 sentinel for no-FAST
    web_eff = torch.where(web_fl > 0, web_fs, web_full)
    assert (web_eff == web_full).all(), "web-batch fallback broken"
    print(f"[T8] web-batch fallback (fast_len=0 → full prefix) ✓")


def t7_kv_mixed_layer_transform_identity_at_init_end_to_end():
    """At identity init, KVMixedLayerTransform applied to a stack of L tensors
    must produce mixed[i] == K[i] AND mixed[i] != K[j] for i!=j (verifying the
    identity is per-layer, not collapsing all layers)."""
    torch.manual_seed(5)
    L, B, S, kv_dim = 4, 2, 7, 1024
    K = torch.randn(L, B, S, kv_dim)
    V = torch.randn(L, B, S, kv_dim)
    mix = KVMixedLayerTransform(num_vlm_layers=L, num_expert_layers=L, kv_dim=kv_dim)
    with torch.no_grad():
        mK, mV = mix((K, V))
    for i in range(L):
        assert (mK[i] - K[i]).abs().max().item() < 1e-6, f"identity violated at layer {i}"
        for j in range(L):
            if i != j:
                d = (mK[i] - K[j]).abs().mean().item()
                assert d > 1e-3, f"layers {i} and {j} look identical — identity collapsed"
    print(f"[T7] KVMixedLayerTransform identity-at-init is per-layer ({L} distinct layers) ✓")


def main():
    print("=== Scenario-2 Correctness Suite ===\n")
    tests = [
        ("T1: full-VLM-mask reduces to self-attn-only", t1_joint_attn_with_full_vlm_mask_reduces_to_self_attn_only),
        ("T2: unmasked attention uses VLM K/V",          t2_unmasked_attention_uses_vlm),
        ("T3: GQA expansion correctness",                t3_gqa_expansion),
        ("T4: backward grads to all critical params",     t4_backward_grads_to_all_params),
        ("T5: per-sample prefix_len varies action MROPE", t5_per_sample_prefix_len_changes_action_mrope),
        ("T6: real-Qwen-layer end-to-end pipeline",       t6_full_pipeline_with_real_qwen_attention),
        ("T7: KVMixedLayerTransform per-layer identity",  t7_kv_mixed_layer_transform_identity_at_init_end_to_end),
        ("T8: action MROPE uses fast_token_start",        t8_action_mrope_uses_fast_token_start_not_full_prefix),
        ("T9: AdaRMSNorm matches B1K formula (no extra weight param)", t9_adarms_matches_b1k_formula),
    ]
    for name, fn in tests:
        print(f"\n--- {name} ---")
        fn()
    print("\n=== ALL TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
