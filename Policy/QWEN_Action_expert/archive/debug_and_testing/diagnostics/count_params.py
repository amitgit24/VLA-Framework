#!/usr/bin/env python3
"""
Accurate parameter count for the KI training action expert.
Run from the repo root:
  python scripts/count_params.py
"""
import sys, os
# Add both repo root (so `src` package is found) and src/ (so action_expert
# can `from src.qwen_mrope` resolve correctly via the package prefix).
_repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _repo)           # for `import src.action_expert` style
sys.path.insert(0, os.path.join(_repo, 'src'))  # for bare `import action_expert`

# Stub out qwen_mrope's heavy dependency so we can instantiate without a full
# Qwen install — only the nn.Module structure matters for counting.
import types
_stub = types.ModuleType('src.qwen_mrope')
def _stub_apply(*a, **kw): return a[0], a[1]   # passthrough stubs
_stub.apply_mrope_to_qk = _stub_apply
_stub.apply_mrope_to_k_stack = _stub_apply
_stub.build_action_mrope_position_ids = lambda **k: None
_stub.compute_action_cos_sin = lambda *a, **k: (None, None)
sys.modules['src.qwen_mrope'] = _stub
sys.modules['qwen_mrope'] = _stub

import torch
from action_expert import FlowMatchingActionExpert, KVMixedLayerTransform

# ─── Architecture constants from train_full_training.py ─────────────────────────────────
#   Qwen3-VL-2B text config:
#     num_hidden_layers = 28
#     num_key_value_heads = 8
#     head_dim = 128
ACTION_DIM      = 14
CHUNK_SIZE      = 30
HIDDEN_DIM      = 768
NUM_LAYERS      = 28        # expert layers (= num_hidden_layers from Qwen3-VL-2B)
NUM_Q_HEADS     = 16
NUM_KV_HEADS    = 8
HEAD_DIM        = 128
MLP_DIM         = 2304
TIME_COND_DIM   = 256       # bottleneck dim (was 768 = hidden_dim)

# KVMixedLayerTransform dimensions
NUM_VLM_LAYERS  = 28        # Qwen3-VL-2B has 28 transformer layers
NUM_EXPERT_LAYERS = 28      # same as expert layers
KV_DIM          = NUM_KV_HEADS * HEAD_DIM   # 8 * 128 = 1024

# ─── Instantiate ─────────────────────────────────────────────────────────────
action_expert = FlowMatchingActionExpert(
    action_dim=ACTION_DIM,
    chunk_size=CHUNK_SIZE,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    num_q_heads=NUM_Q_HEADS,
    num_kv_heads=NUM_KV_HEADS,
    head_dim=HEAD_DIM,
    mlp_dim=MLP_DIM,
    time_cond_dim=TIME_COND_DIM,
)

mixed_transform = KVMixedLayerTransform(
    num_vlm_layers=NUM_VLM_LAYERS,
    num_expert_layers=NUM_EXPERT_LAYERS,
    kv_dim=KV_DIM,
)

# ─── Count helpers ────────────────────────────────────────────────────────────
def count_params(module, name=""):
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable

def section(title):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")

# ─── Detailed breakdown ───────────────────────────────────────────────────────
section("FlowMatchingActionExpert — Component Breakdown")

# 1. time_mlp
p_tmlp, _ = count_params(action_expert.time_mlp)
# breakdown sub-components
sin_params = 0  # SinusoidalPosEmb has no nn.Parameters
lin0 = action_expert.time_mlp[1]
lin0_p = lin0.weight.numel() + lin0.bias.numel()
lin1 = action_expert.time_mlp[3]
lin1_p = lin1.weight.numel() + lin1.bias.numel()
print(f"  time_mlp                    : {p_tmlp:>12,}  params")
print(f"    SinusoidalPosEmb({HIDDEN_DIM})  :            0  (pure computation)")
print(f"    Linear({HIDDEN_DIM}\u2192{TIME_COND_DIM}) [+bias]   : {lin0_p:>12,}  (bottleneck compress)")
print(f"    Linear({TIME_COND_DIM}\u2192{TIME_COND_DIM}) [+bias]     : {lin1_p:>12,}")

# 2. action_proj
p_ap = action_expert.action_proj.weight.numel() + action_expert.action_proj.bias.numel()
print(f"\n  action_proj Linear({ACTION_DIM}→{HIDDEN_DIM}): {p_ap:>12,}")

# 3. Per-layer breakdown
print(f"\n  Per JointAttentionBlock (×{NUM_LAYERS} layers):")
layer0 = action_expert.layers[0]

# norm1 (AdaRMSNorm) — no separate RMSNorm sub-module (strict B1K parity);
# only the modulator Linear(cond_dim→dim*3) exists.
n1_mod = layer0.norm1.modulator.weight.numel() + layer0.norm1.modulator.bias.numel()
n1_tot = n1_mod
print(f"    norm1 (AdaRMSNorm):       {n1_tot:>12,}")
print(f"      modulator Linear({TIME_COND_DIM}→{HIDDEN_DIM*3}): {n1_mod:>6,}  (no separate per-dim weight, B1K parity)")

# norm3 (AdaRMSNorm) — same shape
n3_tot = n1_tot
print(f"    norm3 (AdaRMSNorm):       {n3_tot:>12,}  (same as norm1)")

# q_proj
qp = layer0.q_proj.weight.numel()
print(f"    q_proj Linear({HIDDEN_DIM}→{NUM_Q_HEADS*HEAD_DIM}, no bias): {qp:>6,}")

# k_proj
kp = layer0.k_proj.weight.numel()
print(f"    k_proj Linear({HIDDEN_DIM}→{NUM_KV_HEADS*HEAD_DIM}, no bias) : {kp:>6,}")

# v_proj
vp = layer0.v_proj.weight.numel()
print(f"    v_proj Linear({HIDDEN_DIM}→{NUM_KV_HEADS*HEAD_DIM}, no bias) : {vp:>6,}")

# o_proj
op = layer0.o_proj.weight.numel()
print(f"    o_proj Linear({NUM_Q_HEADS*HEAD_DIM}→{HIDDEN_DIM}, no bias): {op:>6,}")

# q_norm, k_norm
qn = layer0.q_norm.weight.numel()
kn = layer0.k_norm.weight.numel()
print(f"    q_norm RMSNorm({HEAD_DIM}):           {qn:>6,}")
print(f"    k_norm RMSNorm({HEAD_DIM}):           {kn:>6,}")

# SwiGLU
w1 = layer0.mlp.w1.weight.numel()
w2 = layer0.mlp.w2.weight.numel()
w3 = layer0.mlp.w3.weight.numel()
swiglu_tot = w1 + w2 + w3
print(f"    SwiGLU MLP:               {swiglu_tot:>12,}")
print(f"      w1 Linear({HIDDEN_DIM}→{MLP_DIM}, no bias): {w1:>6,}")
print(f"      w2 Linear({MLP_DIM}→{HIDDEN_DIM}, no bias): {w2:>6,}")
print(f"      w3 Linear({HIDDEN_DIM}→{MLP_DIM}, no bias): {w3:>6,}")

per_block = count_params(layer0)[0]
print(f"\n    ── Per-block total         : {per_block:>12,}")
print(f"    ── × {NUM_LAYERS} layers total          : {per_block*NUM_LAYERS:>12,}")

# 4. final_norm
fn_p = count_params(action_expert.final_norm)[0]
print(f"\n  final_norm (AdaRMSNorm):    {fn_p:>12,}")

# 5. out_proj
outp = action_expert.out_proj.weight.numel() + action_expert.out_proj.bias.numel()
print(f"  out_proj Linear({HIDDEN_DIM}→{ACTION_DIM}):   {outp:>12,}")

# ─── Total expert ─────────────────────────────────────────────────────────────
total_expert, train_expert = count_params(action_expert)

section("FlowMatchingActionExpert — Total")
print(f"  Total params                : {total_expert:>12,}  ({total_expert/1e6:.3f} M)")
print(f"  Trainable params            : {train_expert:>12,}  ({train_expert/1e6:.3f} M)")
print(f"  Memory @ bf16               : {total_expert*2/1024**2:>10.1f} MB")
print(f"  Memory @ fp32               : {total_expert*4/1024**2:>10.1f} MB")

# ─── KVMixedLayerTransform ────────────────────────────────────────────────────
section("KVMixedLayerTransform — Component Breakdown")
kc = mixed_transform.k_coeffs.numel()
vc = mixed_transform.v_coeffs.numel()
kb = mixed_transform.k_bias.numel()
vb = mixed_transform.v_bias.numel()
print(f"  k_coeffs [{NUM_EXPERT_LAYERS}×{NUM_VLM_LAYERS}]       : {kc:>12,}")
print(f"  v_coeffs [{NUM_EXPERT_LAYERS}×{NUM_VLM_LAYERS}]       : {vc:>12,}")
print(f"  k_bias   [{NUM_EXPERT_LAYERS}×{KV_DIM}]   : {kb:>12,}")
print(f"  v_bias   [{NUM_EXPERT_LAYERS}×{KV_DIM}]   : {vb:>12,}")
total_mix, _ = count_params(mixed_transform)
print(f"\n  Total params                : {total_mix:>12,}  ({total_mix/1e6:.3f} M)")
print(f"  Memory @ fp32               : {total_mix*4/1024**2:>10.1f} MB  (kept fp32 in train_full_training.py)")

# ─── Combined action group ────────────────────────────────────────────────────
section("Action Optimizer Group (expert + mixed_transform)")
total_action = total_expert + total_mix
print(f"  action_expert               : {total_expert:>12,}  ({total_expert/1e6:.3f} M)")
print(f"  mixed_transform             : {total_mix:>12,}  ({total_mix/1e6:.3f} M)")
print(f"  ── TOTAL                    : {total_action:>12,}  ({total_action/1e6:.3f} M)")
mem_bf16 = (total_expert * 2 + total_mix * 4) / 1024**2
print(f"  Mixed memory (exp@bf16 + mix@fp32): {mem_bf16:.1f} MB")

# ─── Sanity check via named params ───────────────────────────────────────────
section("Sanity — per-submodule named breakdown of action_expert")
subs = {}
for name, p in action_expert.named_parameters():
    top = name.split('.')[0]
    subs[top] = subs.get(top, 0) + p.numel()
for k, v in sorted(subs.items(), key=lambda x: -x[1]):
    print(f"  {k:<30} : {v:>12,}  ({v/1e6:.3f} M)")

print(f"\n{'='*60}")
print(f"  FINAL ANSWER")
print(f"{'='*60}")
print(f"  FlowMatchingActionExpert    : {total_expert/1e6:.3f} M params")
print(f"  KVMixedLayerTransform       : {total_mix/1e6:.3f} M params")
print(f"  Action optimizer group TOTAL: {total_action/1e6:.3f} M params")
print(f"{'='*60}\n")
