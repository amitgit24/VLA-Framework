"""MROPE utilities for the joint-attention action expert.

Centralizes the math the JointAttentionBlock needs to bring captured Qwen3-VL
K/V tensors into the same post-`k_norm` post-RoPE space the action expert
consumes — and to rotate the action expert's own Q/K at action positions
using the same Qwen MROPE basis.

Why this lives outside transformers
-----------------------------------
The captured K from KVCapture is post-`k_proj` but PRE-`k_norm` and PRE-RoPE
(see `src/kv_capture.py`). Reproducing Qwen's full pipeline in our consumer
code is verified bit-equivalent to Qwen's internal pipeline by
`scripts/test_mrope_consistency.py`. We do it here, exactly once per forward,
on the captured stack, before the cross-layer mix and joint attention.

Why MROPE is extended to action tokens
--------------------------------------
B1K applies the same RoPE basis to action tokens with positions
`prefix_len + cumsum(suffix_mask) - 1`. We do the same with text-style
position_ids `[T=p, H=p, W=p]` — all three channels equal — which makes
Qwen3-VL's interleaved MROPE collapse to standard RoPE at position `p`.
"""

from __future__ import annotations

from typing import Sequence

import torch

from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    apply_rotary_pos_emb,
    rotate_half,
)


def build_action_mrope_position_ids(
    prefix_len: torch.Tensor | int,
    chunk_size: int,
    batch: int,
    device: torch.device,
) -> torch.Tensor:
    """Text-style MROPE position_ids for the action chunk.

    Args:
        prefix_len : per-sample prefix length. Either an int (uniform across
                     batch) or a [B] LongTensor (one prefix length per sample,
                     to match variable-length VLM prefixes after FAST tokens).
        chunk_size : number of action tokens (typically 30).
        batch      : batch size.
        device     : torch device.

    Returns:
        position_ids of shape [3, B, chunk_size] with all three MROPE
        channels equal to `prefix_len + offset`. The `[3, ...]` layout matches
        what Qwen3VLTextRotaryEmbedding.forward expects (T/H/W channels).
    """
    offset = torch.arange(chunk_size, device=device)             # [chunk]
    if isinstance(prefix_len, int):
        base = (prefix_len + offset).unsqueeze(0).expand(batch, -1)  # [B, chunk]
    else:
        # [B] + [chunk] → [B, chunk]
        base = prefix_len.to(device=device, dtype=torch.long).view(-1, 1) + offset.view(1, -1)
    return base.unsqueeze(0).expand(3, -1, -1).contiguous()       # [3, B, chunk]


@torch.no_grad()
def compute_action_cos_sin(
    rotary_emb: torch.nn.Module,
    action_position_ids: torch.Tensor,
    ref_tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Qwen's `Qwen3VLTextRotaryEmbedding` to get (cos, sin) for the
    action positions.

    `ref_tensor` is just used to pick dtype/device — Qwen's rotary_emb takes
    an `x` argument purely for those, then computes cos/sin from position_ids.
    """
    cos, sin = rotary_emb(ref_tensor, action_position_ids)
    return cos, sin


def apply_mrope_to_k_stack(
    K_stack: torch.Tensor,
    k_norms: Sequence[torch.nn.Module],
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Per-layer k_norm + MROPE on the captured pre-norm K stack.

    This is the consumer-side reproduction of Qwen3VLTextAttention's K
    pipeline (modeling_qwen3_vl.py:429-433):
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        cos, sin = position_embeddings
        _, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    Critical: k_norm is non-linear (RMSNorm) and per-layer, so it must run
    BEFORE the cross-layer KVMixedLayerTransform. RoPE order does not matter
    relative to the cross-layer linear mix, but we apply it here together
    with k_norm to keep the per-layer pipeline grouped.

    Args:
        K_stack      : [L, B, seq, num_kv_heads * head_dim] captured pre-norm K
        k_norms      : list of L nn.Module's, one per VLM layer (Qwen3VLTextRMSNorm)
        cos, sin     : [B, seq, head_dim] — shared across layers, from
                       Qwen's rotary_emb(_, vlm_position_ids)
        num_kv_heads : 8 for Qwen3-VL-2B
        head_dim     : 128

    Returns:
        K_processed_stack : [L, B, seq, num_kv_heads * head_dim] post-norm
                            post-RoPE, in the same flat layout the existing
                            KVMixedLayerTransform consumes.
    """
    L, B, S, kv_dim = K_stack.shape
    assert kv_dim == num_kv_heads * head_dim, (
        f"K_stack last dim {kv_dim} != num_kv_heads*head_dim "
        f"({num_kv_heads}*{head_dim}={num_kv_heads*head_dim})"
    )
    assert len(k_norms) == L, f"k_norms count {len(k_norms)} != K_stack layers {L}"

    # KI defense-in-depth: kv_capture.py detaches hook outputs, but a future
    # refactor that drops that detach would silently leak action-FM gradients
    # into the frozen VLM. Assert the invariant, then detach as a no-op.
    assert K_stack.grad_fn is None, (
        "KI invariant violated: K_stack entered apply_mrope_to_k_stack with "
        "an autograd graph (grad_fn is not None). The action loss would "
        "backprop into the frozen VLM. Check that kv_capture.py hooks call "
        ".detach() on k_proj/v_proj outputs."
    )
    K_stack = K_stack.detach()

    cos_b = cos.unsqueeze(1)  # [B, 1, S, head_dim]  — broadcast over heads
    sin_b = sin.unsqueeze(1)

    out = []
    for i in range(L):
        k = K_stack[i].view(B, S, num_kv_heads, head_dim)

        # KI-safe k_norm: functional RMSNorm with a *detached* weight so the
        # action FM loss cannot backprop into the VLM's k_norm.weight. The
        # VLM's own CE forward still runs the unmodified Qwen3VLTextAttention
        # path and continues to train k_norm.weight from CE only.
        norm = k_norms[i]
        weight = norm.weight.detach()
        eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
        in_dtype = k.dtype
        k_fp = k.to(torch.float32)
        k_fp = k_fp * torch.rsqrt(k_fp.pow(2).mean(-1, keepdim=True) + eps)
        k = (k_fp * weight.to(torch.float32)).to(in_dtype)

        k = k.transpose(1, 2)                   # [B, kv_heads, S, head_dim]
        k = k * cos_b + rotate_half(k) * sin_b  # MROPE
        k = k.transpose(1, 2).contiguous()      # [B, S, kv_heads, head_dim]
        out.append(k.view(B, S, kv_dim))
    return torch.stack(out, dim=0)


def apply_mrope_to_qk(
    q: torch.Tensor,    # [B, num_q_heads, S, head_dim]
    k: torch.Tensor,    # [B, num_kv_heads, S, head_dim]
    cos: torch.Tensor,  # [B, S, head_dim]
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate (q, k) at the positions encoded in cos/sin. Thin wrapper over
    transformers' `apply_rotary_pos_emb` — pinned here so the action expert
    has a single import surface for MROPE."""
    return apply_rotary_pos_emb(q, k, cos, sin)


def reshape_v_for_attn(
    V_stack: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Reshape captured V from `[L, B, seq, kv_heads*head_dim]` to
    `[L, B, kv_heads, seq, head_dim]` — V has no normalization or RoPE;
    only a per-head reshape is needed before joint attention. Returned
    layout matches what SDPA expects when batched."""
    L, B, S, kv_dim = V_stack.shape
    assert kv_dim == num_kv_heads * head_dim
    return V_stack.view(L, B, S, num_kv_heads, head_dim).permute(0, 1, 3, 2, 4).contiguous()
