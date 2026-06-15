"""
Forward-hook utility to capture per-layer K and V projection outputs from a
frozen HuggingFace Qwen3-VL backbone.

Behaviour's KVCacheTransform mixes the per-layer K and V tensors that each
VLM transformer block produces. HuggingFace's `output_hidden_states=True`
only returns the post-residual hidden states, not the per-layer K/V. This
helper registers forward hooks on every decoder layer's `self_attn.k_proj`
and `self_attn.v_proj` modules so we can grab K_j and V_j for every j.

Captures are post-`k_proj` but PRE-`k_norm` and PRE-RoPE. The consumer
(`src/qwen_mrope.py` → `apply_mrope_to_k_stack`) reproduces the rest of
Qwen3-VL's K pipeline (per-layer k_norm + MROPE) on the captured stack —
verified bit-exact against Qwen's internal pipeline by
`scripts/test_mrope_consistency.py`. This keeps the hook target a clean
nn.Linear module and lets the consumer choose MROPE positions freely (so
the same MROPE basis can be extended to action tokens at
`prefix_len + offset`).

For Scenario-2 (joint-attention) consumption we also need the captured
MROPE (cos, sin) — those live on the model's single shared
`Qwen3VLTextRotaryEmbedding`. `KVCapture` registers a forward hook on it
to record cos/sin per VLM forward, alongside the per-layer K/V.
"""

from typing import List, Optional

import torch
import torch.nn as nn


def _find_text_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Walk the model tree to find the language model's `.layers` ModuleList.

    Tries the canonical Qwen3-VL paths first; falls back to a structural
    search for the deepest ModuleList of homogeneous decoder blocks.
    """
    candidate_paths = [
        # Qwen3VLForConditionalGeneration → .model (Qwen3VLModel) → .language_model → .layers
        ("model", "language_model", "layers"),
        # Sometimes wrapped already
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
    ]
    for path in candidate_paths:
        obj = model
        try:
            for attr in path:
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj

    # Structural fallback: deepest non-empty ModuleList whose first child has
    # a `self_attn` attribute (signature of a decoder layer).
    best: Optional[nn.ModuleList] = None
    for module in model.modules():
        if isinstance(module, nn.ModuleList) and len(module) > 0:
            first = module[0]
            if hasattr(first, "self_attn"):
                best = module
    if best is not None:
        return best
    raise RuntimeError(
        "KVCapture: could not locate Qwen3-VL decoder layers under the model. "
        "Check the model wrapping and add a path to candidate_paths."
    )


def _find_rotary_emb(model: nn.Module, layers: nn.ModuleList) -> Optional[nn.Module]:
    """Find the model's `Qwen3VLTextRotaryEmbedding` — there's exactly one,
    shared across all text decoder layers, attached to the text model."""
    candidate_paths = [
        ("model", "language_model", "rotary_emb"),
        ("language_model", "model", "rotary_emb"),
        ("language_model", "rotary_emb"),
        ("model", "rotary_emb"),
    ]
    for path in candidate_paths:
        obj = model
        try:
            for attr in path:
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if isinstance(obj, nn.Module):
            return obj
    # Structural fallback: the parent of `layers` typically owns rotary_emb.
    parent = getattr(layers, "_parent", None)  # not standard, just in case
    if parent is not None and hasattr(parent, "rotary_emb"):
        return parent.rotary_emb
    return None


class KVCapture:
    """Registers forward hooks on every text decoder layer's k_proj and v_proj
    AND on the model's shared Qwen3VLTextRotaryEmbedding to also capture
    (cos, sin) per VLM forward.

    Usage
    -----
        kv = KVCapture(model)             # registers hooks
        kv.reset()                         # clear before each forward
        outputs = model(**batch)           # captures fire during this call
        K_stack, V_stack = kv.stack()      # [L, B, seq, kv_dim]
        cos, sin = kv.cos_sin()            # [B, seq, head_dim] each
        k_norms = kv.k_norms               # list of L Qwen3VLTextRMSNorm modules

    The hooks call `.detach()` so the VLM autograd graph is dropped (the VLM
    is frozen anyway). Gradients still flow into the mixed-layer transform
    parameters through the einsum that consumes K_stack / V_stack.

    The `k_norms` accessor returns references to the per-layer
    `self_attn.k_norm` modules — needed by the joint-attention consumer in
    `src/qwen_mrope.py:apply_mrope_to_k_stack` to reproduce Qwen's
    post-`k_norm` post-RoPE K stack from the captured pre-norm K.
    """

    def __init__(self, model: nn.Module):
        self.layers = _find_text_decoder_layers(model)
        self.num_layers = len(self.layers)
        self.K: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.V: List[Optional[torch.Tensor]] = [None] * self.num_layers
        # MROPE state captured per forward.
        self._cos: Optional[torch.Tensor] = None
        self._sin: Optional[torch.Tensor] = None
        self._handles = []
        # K/V hooks per layer + collect per-layer k_norm references.
        self.k_norms: List[nn.Module] = []
        for i, layer in enumerate(self.layers):
            attn = getattr(layer, "self_attn", None)
            if attn is None or not (hasattr(attn, "k_proj") and hasattr(attn, "v_proj")):
                raise RuntimeError(
                    f"KVCapture: decoder layer {i} has no self_attn.k_proj/v_proj. "
                    "Hook target not found — Qwen3-VL internal API may have changed."
                )
            self._handles.append(attn.k_proj.register_forward_hook(self._make_hook(self.K, i)))
            self._handles.append(attn.v_proj.register_forward_hook(self._make_hook(self.V, i)))
            k_norm = getattr(attn, "k_norm", None)
            if k_norm is None:
                raise RuntimeError(
                    f"KVCapture: decoder layer {i} has no self_attn.k_norm. "
                    "Joint-attention consumer needs per-layer k_norm — Qwen3-VL "
                    "internal API may have changed."
                )
            self.k_norms.append(k_norm)
        # Rotary-embedding hook to capture (cos, sin) per forward.
        self.rotary_emb = _find_rotary_emb(model, self.layers)
        if self.rotary_emb is None:
            raise RuntimeError(
                "KVCapture: could not locate Qwen3VLTextRotaryEmbedding on the model. "
                "Joint-attention needs (cos, sin) for the VLM portion."
            )
        self._handles.append(self.rotary_emb.register_forward_hook(self._make_rotary_hook()))

    @staticmethod
    def _make_hook(slot: list, i: int):
        def hook(module, inputs, output):
            # k_proj / v_proj output: [B, seq, kv_heads * head_dim]
            slot[i] = output.detach()
        return hook

    def _make_rotary_hook(self):
        def hook(module, inputs, output):
            # Qwen3VLTextRotaryEmbedding.forward returns (cos, sin), each
            # [B, seq, head_dim] for the captured VLM positions.
            cos, sin = output
            self._cos = cos.detach()
            self._sin = sin.detach()
        return hook

    def reset(self) -> None:
        for i in range(self.num_layers):
            self.K[i] = None
            self.V[i] = None
        self._cos = None
        self._sin = None

    def stack(self) -> tuple[torch.Tensor, torch.Tensor]:
        if any(k is None for k in self.K) or any(v is None for v in self.V):
            missing = [i for i, k in enumerate(self.K) if k is None]
            raise RuntimeError(
                f"KVCapture.stack(): captures missing for layers {missing}. "
                "Did you forget to call kv.reset() before forward, or did the "
                "frozen-VLM bypass take a path that skipped self_attn?"
            )
        # [L, B, seq, kv_dim]
        K_stack = torch.stack(self.K, dim=0)
        V_stack = torch.stack(self.V, dim=0)
        return K_stack, V_stack

    def cos_sin(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Captured (cos, sin) from the last VLM forward — each [B, seq, head_dim]."""
        if self._cos is None or self._sin is None:
            raise RuntimeError(
                "KVCapture.cos_sin(): rotary_emb capture missing. "
                "Did you forget to call kv.reset() before forward, or did the "
                "VLM forward skip rotary_emb (e.g., empty sequence)?"
            )
        return self._cos, self._sin

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
