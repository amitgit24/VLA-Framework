import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from src.qwen_mrope import apply_mrope_to_qk

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return self._norm(x.float()).type_as(x) * self.weight

class AdaRMSNorm(nn.Module):
    """Adaptive RMSNorm — strict adaptation of B1K's adaptive `RMSNorm`
    ([gemma.py:122-141], the `cond is not None` branch).

    Pseudocode (matches the adaptive branch of B1K's RMSNorm verbatim):
      var = mean(x.float()^2, dim=-1, keepdim=True)
      normed = x / sqrt(var + 1e-6)             # NO learnable per-dim weight
      mod = Linear(cond_dim → 3*dim, init=zeros)(cond)
      scale, shift, gate = split(mod, 3, dim=-1)
      out = (1 + scale) * normed + shift
      return out, gate

    Critical detail vs the non-adaptive RMSNorm: in B1K's adaptive path
    there is NO `self.param("scale")` learnable per-dim weight before the
    modulator. The full scale comes from `(1 + scale_from_cond)`, not from
    `weight * (1 + scale_from_cond)`. The earlier version of this class
    composed a `RMSNorm(dim)` (which has its own ones-init weight) with the
    modulator, giving an extra learnable per-dim parameter that B1K does
    not have. Removed for strict parity.

    The `gate` is consumed by gated residual `x + y * gate` in the calling
    JointAttentionBlock — at zero-init, gate=0 → residual contribution=0 →
    the network at step 0 outputs only its action embedding (B1K's adaRMS-Zero,
    the RMSNorm-based counterpart to DiT's adaLN-Zero).
    """
    def __init__(self, dim, cond_dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        # 3 chunks: scale, shift, gate (B1K parity — matches gemma.py:138).
        self.modulator = nn.Linear(cond_dim, dim * 3)
        # Zero-init → at step 0: scale=0, shift=0, gate=0 (adaRMS-Zero).
        nn.init.zeros_(self.modulator.weight)
        nn.init.zeros_(self.modulator.bias)

    def forward(self, x, cond):
        # Variance + reciprocal sqrt computed in fp32 for stability, then
        # cast back to x's dtype — same recipe as B1K (gemma.py:127-128).
        in_dtype = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(dim=-1, keepdim=True)
        normed = (x_f * torch.rsqrt(var + self.eps)).to(in_dtype)

        mod = self.modulator(cond).unsqueeze(1)            # [B, 1, dim*3]
        scale, shift, gate = torch.chunk(mod, 3, dim=-1)   # each [B, 1, dim]
        scale = scale.to(in_dtype)
        shift = shift.to(in_dtype)
        gate = gate.to(in_dtype)
        out = normed * (1 + scale) + shift
        return out, gate

class SwiGLU(nn.Module):
    """SwiGLU MLP as used in Gemma/Llama."""
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False) # Gate
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)  # Down
        self.w3 = nn.Linear(dim, hidden_dim, bias=False) # Up

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

def build_joint_attn_mask(
    batch: int,
    prefix_len: int,
    chunk: int,
    device,
    dtype,
    vlm_key_padding_mask=None,   # [B, prefix_len] BoolTensor, True = mask
):
    """Build a [B, 1, chunk, prefix_len + chunk] additive attention mask for
    the joint-attention block. -inf = mask, 0 = attend.

    Layout:
      cols [0 .. prefix_len-1]                : VLM prefix keys
      cols [prefix_len .. prefix_len+chunk-1] : action keys

    Action queries see all non-padded VLM prefix keys plus all action keys
    (full bidirectional attention within the action chunk).
    """
    neg_inf = torch.finfo(dtype).min
    mask = torch.zeros(batch, 1, chunk, prefix_len + chunk, device=device, dtype=dtype)

    if vlm_key_padding_mask is not None:
        vlm_mask = vlm_key_padding_mask.to(device=device, dtype=torch.bool)
        mask[..., :prefix_len] = mask[..., :prefix_len].masked_fill(
            vlm_mask.view(batch, 1, 1, prefix_len), neg_inf
        )
    return mask


class JointAttentionBlock(nn.Module):
    """B1K-parity joint-attention block.

    Replaces the previous separate self-attn → cross-attn design with a
    single softmax over [VLM_prefix ∪ action_tokens]. Head geometry matches
    Qwen3-VL (16 Q-heads × 128, 8 KV-heads × 128, GQA 2:1) so VLM K/V — already
    post-`k_norm` post-RoPE per `src/qwen_mrope.py:apply_mrope_to_k_stack` —
    can be concatenated along the sequence axis with the action expert's
    own K/V (rotated at action positions via MROPE).

    Inputs to forward:
      - x                  : [B, chunk, hidden_dim]
      - time_cond          : [B, cond_dim]
      - vlm_K, vlm_V       : [B, num_kv_heads, prefix_len, head_dim]
      - cos_act, sin_act   : [B, chunk, head_dim]   (Qwen MROPE for action positions)
      - attn_mask          : [B, 1, chunk, prefix_len + chunk] additive

    Pre-norm pattern with two residual streams (joint-attn, MLP). The previous
    separate self-attn / cross-attn was three norms + two attentions per layer;
    this is two norms + one attention.
    """

    def __init__(
        self,
        hidden_dim: int = 768,
        num_q_heads: int = 16,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        cond_dim: int = 256,
        mlp_dim: int = 2304,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        assert num_q_heads % num_kv_heads == 0, (
            f"num_q_heads ({num_q_heads}) must be a multiple of "
            f"num_kv_heads ({num_kv_heads}) for GQA."
        )
        self.hidden_dim = hidden_dim
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_kv_groups = num_q_heads // num_kv_heads

        self.norm1 = AdaRMSNorm(hidden_dim, cond_dim)
        self.norm3 = AdaRMSNorm(hidden_dim, cond_dim)

        self.q_proj = nn.Linear(hidden_dim, num_q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_dim, bias=False)

        # Per-head RMSNorms matching Qwen's q_norm / k_norm pattern (norm
        # operates on the head-dim slice). Same RMSNorm class as elsewhere
        # in this file — normalizes over the last dim of any shape.
        self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps)

        self.mlp = SwiGLU(hidden_dim, mlp_dim)

    def forward(self, x, time_cond, vlm_K, vlm_V, cos_act, sin_act, attn_mask):
        B, chunk, _ = x.shape
        H_q, H_kv, D = self.num_q_heads, self.num_kv_heads, self.head_dim

        # --- 1. Joint-attention sub-block (gated residual / adaRMS-Zero) ---
        h, gate_attn = self.norm1(x, time_cond)                          # [B, chunk, hidden], gate [B,1,hidden]
        q = self.q_proj(h).view(B, chunk, H_q, D).transpose(1, 2)        # [B, H_q,  chunk, D]
        k = self.k_proj(h).view(B, chunk, H_kv, D).transpose(1, 2)       # [B, H_kv, chunk, D]
        v = self.v_proj(h).view(B, chunk, H_kv, D).transpose(1, 2)       # [B, H_kv, chunk, D]
        q = self.q_norm(q)
        k = self.k_norm(k)
        # Rotate action Q and K at action positions (MROPE). VLM K/V already
        # have the per-layer k_norm + MROPE applied upstream by the consumer
        # in src/qwen_mrope.py:apply_mrope_to_k_stack.
        q, k = apply_mrope_to_qk(q, k, cos_act, sin_act)
        # Concatenate VLM K/V (post-norm post-RoPE) with action K/V.
        K_joint = torch.cat([vlm_K, k], dim=2)                            # [B, H_kv, prefix_len+chunk, D]
        V_joint = torch.cat([vlm_V, v], dim=2)                            # [B, H_kv, prefix_len+chunk, D]
        # GQA expansion: each KV head shared by num_kv_groups Q heads.
        K_joint = K_joint.repeat_interleave(self.num_kv_groups, dim=1)
        V_joint = V_joint.repeat_interleave(self.num_kv_groups, dim=1)
        # Single softmax (additive mask: 0=attend, -inf=mask).
        attn_out = F.scaled_dot_product_attention(
            q, K_joint, V_joint,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
        )                                                                  # [B, H_q, chunk, D]
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, chunk, H_q * D)
        # Gated residual (B1K parity: x + post_attn * gate; gate=0 at init).
        x = x + self.o_proj(attn_out) * gate_attn

        # --- 2. MLP sub-block (gated residual) ---
        h, gate_mlp = self.norm3(x, time_cond)
        x = x + self.mlp(h) * gate_mlp
        return x

class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embedding for the flow-matching time scalar `t ∈ [0, 1]`.

    B1K parity: log-spaced periods from `min_period=4e-3` to `max_period=4.0`
    (see openpi/src/openpi/models/pi0.py:48 `posemb_sincos`). The previous
    implementation used the NLP-style 1..10000 period range, which leaves
    most frequency channels effectively constant over `t ∈ [0, 1]`. The
    flow-time tuned range gives proper coverage:
      shortest period = 4e-3 → ~250 cycles over [0, 1] (high-frequency)
      longest period  = 4.0  → ~0.25 cycles over [0, 1]   (low-frequency)
    """
    def __init__(self, dim: int, min_period: float = 4e-3, max_period: float = 4.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"SinusoidalPosEmb dim must be even, got {dim}")
        self.dim = dim
        self.min_period = min_period
        self.max_period = max_period

    def forward(self, x):
        device = x.device
        dtype = x.dtype
        half = self.dim // 2
        # B1K formula:
        #   fraction = linspace(0, 1, half)
        #   period   = min_period * (max_period / min_period) ** fraction
        fraction = torch.linspace(0.0, 1.0, half, device=device, dtype=torch.float32)
        period = self.min_period * (self.max_period / self.min_period) ** fraction
        sinusoid = x.float()[:, None] * (1.0 / period * 2 * math.pi)[None, :]
        emb = torch.cat((torch.sin(sinusoid), torch.cos(sinusoid)), dim=-1)
        return emb.to(dtype)

class FlowMatchingActionExpert(nn.Module):
    """
    B1K-Parity Flow Matching Action Expert (joint-attention, Scenario-2).

    Head geometry matches Qwen3-VL-2B:
      - hidden_dim = 768
      - num_q_heads = 16, num_kv_heads = 8, head_dim = 128 (GQA 2:1)
    so VLM K/V (post-`k_norm` post-RoPE, see src/qwen_mrope.py) can be
    concatenated along the sequence axis with the action expert's own K/V
    (rotated at action positions) and consumed by a single softmax per layer
    via JointAttentionBlock.

    Param-budget reconciliation: time-cond bottleneck (768→256) + SwiGLU
    MLP reduced to 2304 (3× hidden_dim) cuts the expert from ~416M to ~315M
    params while keeping the attention geometry and joint-attn design intact.

    Other ingredients unchanged from the previous expert:
      - 28 layers, AdaRMSNorm on time conditioning, SwiGLU MLP
      - Correlated noise (per-embodiment Cholesky stack)
      - Per-(timestep,dim) action stats for inference de-normalisation
      - Beta(1.5, 1) time sampling for the FM loss
    """

    def __init__(
        self,
        action_dim: int = 14,
        chunk_size: int = 30,
        hidden_dim: int = 768,
        num_layers: int = 28,
        num_q_heads: int = 16,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        mlp_dim: int = 2304,
        time_cond_dim: int = 256,
    ):
        super().__init__()
        assert hidden_dim == 768, "Plan anchors hidden_dim=768 for param-budget."
        assert num_q_heads * head_dim >= hidden_dim, "Q projection must not lose dim."
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        # Time conditioning:
        #   SinusoidalPosEmb(768) — full hidden_dim frequencies, rich t∈[0,1] coverage
        #   Linear(768 → 768)     — full-width mixing
        #   SiLU
        #   Linear(768 → 256)     — compress to bottleneck
        #   SiLU
        # Output: 256-dim cond → AdaRMSNorm modulator Linear(256→2304).
        self.time_cond_dim = time_cond_dim

        # 1. Time conditioning MLP — B1K-tuned sinusoidal periods (4e-3, 4.0)
        # for flow time `t ∈ [0, 1]`. Sinusoidal embedding stays at hidden_dim
        # (768) for frequency richness, then compressed to the bottleneck dim.
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(hidden_dim, min_period=4e-3, max_period=4.0),  # 768 freqs
            nn.Linear(hidden_dim, hidden_dim),       # 768 → 768
            nn.SiLU(),
            nn.Linear(hidden_dim, time_cond_dim),    # 768 → 256  (bottleneck)
            nn.SiLU(),
        )

        # 2. Action token projection (no cond_proj_k/v — VLM K/V are consumed
        # directly in the joint-attention head layout via src/qwen_mrope.py).
        # No learned positional embedding either: B1K uses RoPE only on action
        # tokens ([pi_behavior.py:661] `action_expert_tokens = action_tokens`).
        # MROPE inside JointAttentionBlock is the sole positional encoding.
        self.action_proj = nn.Linear(action_dim, hidden_dim)

        # 3. Joint-attention transformer layers.
        self.layers = nn.ModuleList([
            JointAttentionBlock(
                hidden_dim=hidden_dim,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                cond_dim=time_cond_dim,
                mlp_dim=mlp_dim,
            )
            for _ in range(num_layers)
        ])
        
        # 4. Final Head — B1K parity: final_norm is AdaRMSNorm with time
        # conditioning ([gemma.py:420] uses the same RMSNorm-with-cond as the
        # per-layer norms; only the [0]-th return value is consumed since
        # there's no residual at the output).
        self.final_norm = AdaRMSNorm(hidden_dim, time_cond_dim)
        self.out_proj = nn.Linear(hidden_dim, action_dim)

        # NOTE: no learned `pos_emb` — B1K uses RoPE only on action tokens
        # ([pi_behavior.py:661]). Dropping it is one fewer source of position
        # signal duplication; MROPE inside JointAttentionBlock handles position.
        
        # Correlated Noise (B1K strategy).
        # Two regimes supported:
        #   • single Cholesky (legacy / pooled)  — `noise_cholesky` of shape [D, D]
        #   • per-embodiment stack (KI joint)    — `noise_cholesky_stack` of shape
        #     [N_emb, D, D] with parallel name list `embodiment_names`. Caller
        #     passes a `[B] LongTensor embodiment_id` to `generate_noise` /
        #     `compute_loss` and we gather the right L per sample.
        # When neither buffer is loaded, sampling falls back to identity noise.
        self.register_buffer("noise_cholesky", None, persistent=False)
        self.register_buffer("noise_cholesky_stack", None, persistent=False)
        self.embodiment_names = []
        # Per-(timestep, dim) action statistics stored on the model so that
        # inference can denormalise predictions back into raw joint-position
        # actions. The dataset normalises actions for training.
        # Single-embodiment (legacy / pooled) regime: action_mu / action_sigma
        # are [chunk_size, action_dim]. Per-embodiment regime: action_mu_stack /
        # action_sigma_stack are [N_emb, chunk_size, action_dim], indexed by
        # embodiment_id in denormalize_actions.
        self.register_buffer("action_mu", None, persistent=False)
        self.register_buffer("action_sigma", None, persistent=False)
        self.register_buffer("action_mu_stack", None, persistent=False)
        self.register_buffer("action_sigma_stack", None, persistent=False)
        # Per-dim delta mask. True → dim was trained on (action - state) deltas
        # (must add `state` back at inference). False → dim was trained on
        # absolute action values (gripper commands), no state add at inference.
        # Default RoboTwin layout: 6 left arm | 1 LG | 6 right arm | 1 RG.
        default_mask = torch.tensor(
            [True] * 6 + [False] + [True] * 6 + [False], dtype=torch.bool
        )
        self.register_buffer("delta_mask", default_mask, persistent=False)

        # Flow-matching time sampler (π0 recipe: Beta(1.5, 1) biases mass toward
        # larger t, focusing capacity on the denoising regime that matters at
        # inference). Settable from the training script if you want to retune.
        self.time_beta_alpha = 1.5
        self.time_beta_beta = 1.0

    def load_stats(self, cholesky_path, mu_path=None, sigma_path=None, shrink_beta=0.5):
        """Load action normalization stats and correlation matrix (Cholesky).

        - cholesky_path : action_correlation_cholesky.npy from
                          behavior-1k-solution/scripts/compute_norm_stats.py
        - mu_path       : action_mu.npy [chunk_size, action_dim]
        - sigma_path    : action_sigma.npy [chunk_size, action_dim]
        - shrink_beta   : Ledoit-Wolf shrinkage applied to the loaded L before
                          re-Cholesky: Σ_reg = β·Σ + (1−β)·I. Default 0.5
                          matches behaviour-1k's legacy path. Pass 1.0 to use
                          the saved L as-is (consistent with load_per_embodiment_cholesky
                          when CHOLESKY_SHRINK_BETA=1.0 in ki.env).

        The dataset uses mu/sigma to z-score deltas before feeding them to
        compute_loss. The model itself does not apply mu/sigma during training
        — it just stores them so inference (predict → denormalise → reconstruct
        absolute action via state + delta) can be implemented self-contained.
        """
        import os
        import numpy as np

        if os.path.exists(cholesky_path):
            try:
                L_np = np.load(cholesky_path)
                L = torch.from_numpy(L_np).float()
                if shrink_beta < 1.0:
                    Sigma = L @ L.T
                    I = torch.eye(L.shape[0], device=L.device)
                    Sigma_reg = shrink_beta * Sigma + (1.0 - shrink_beta) * I
                    L = torch.linalg.cholesky(Sigma_reg)
                self.noise_cholesky = L.to(
                    self.out_proj.weight.device, dtype=torch.bfloat16
                )
            except Exception as e:
                print(f"Warning: Failed to load correlation matrix from {cholesky_path}: {e}")

        if mu_path is not None and os.path.exists(mu_path):
            try:
                mu_np = np.load(mu_path).astype(np.float32)
                self.action_mu = torch.from_numpy(mu_np).to(
                    self.out_proj.weight.device, dtype=torch.float32
                )
            except Exception as e:
                print(f"Warning: Failed to load action_mu from {mu_path}: {e}")

        if sigma_path is not None and os.path.exists(sigma_path):
            try:
                sigma_np = np.load(sigma_path).astype(np.float32)
                sigma_np = np.maximum(sigma_np, 1e-6)
                self.action_sigma = torch.from_numpy(sigma_np).to(
                    self.out_proj.weight.device, dtype=torch.float32
                )
            except Exception as e:
                print(f"Warning: Failed to load action_sigma from {sigma_path}: {e}")

    def load_per_embodiment_cholesky(self, cholesky_paths: dict, shrink_beta: float = 0.5):
        """Load a per-embodiment Cholesky stack and matching mu/sigma stats.

        Args:
            cholesky_paths : OrderedDict-like mapping {embodiment_name: path_to_cholesky.npy}.
                             Each .npy file must contain a [D, D] Cholesky factor of an
                             already-shrunk Σ_reg (re-Cholesky inline if not).
                             The order in this dict defines the index used by
                             `embodiment_id` (id 0 = first key, etc.).
            shrink_beta    : if a loaded matrix is the *raw* L (pre-shrinkage), we
                             reconstruct Σ = L L^T, apply Σ_reg = β·Σ + (1−β)·I,
                             and re-Cholesky. Pass shrink_beta=1.0 to skip.

        Mu / sigma loading: for each Cholesky path we also try to load
        `action_mu.npy` and `action_sigma.npy` from the same directory and
        stack them in the same embodiment order. Required at inference time
        for `denormalize_actions`. Per-embodiment regimes that lack mu/sigma
        files leave the stacks unset, which makes `denormalize_actions` raise
        when called — training itself still works.
        """
        import os
        import numpy as np

        names = []
        stacked = []
        mu_stack = []
        sigma_stack = []
        have_all_mu_sigma = True
        for name, path in cholesky_paths.items():
            if not os.path.exists(path):
                print(f"[per-emb chol] missing {path} — skipping {name}")
                continue
            L_np = np.load(path)
            L = torch.from_numpy(L_np).float()
            if shrink_beta < 1.0:
                Sigma = L @ L.T
                I = torch.eye(L.shape[0])
                Sigma_reg = shrink_beta * Sigma + (1.0 - shrink_beta) * I
                L = torch.linalg.cholesky(Sigma_reg)
            names.append(name)
            stacked.append(L)

            stats_dir = os.path.dirname(path)
            mu_path = os.path.join(stats_dir, "action_mu.npy")
            sigma_path = os.path.join(stats_dir, "action_sigma.npy")
            if os.path.exists(mu_path) and os.path.exists(sigma_path):
                mu_stack.append(torch.from_numpy(np.load(mu_path).astype(np.float32)))
                sigma_stack.append(
                    torch.from_numpy(
                        np.maximum(np.load(sigma_path).astype(np.float32), 1e-6)
                    )
                )
            else:
                have_all_mu_sigma = False
                print(f"[per-emb chol] mu/sigma missing for {name} in {stats_dir} — "
                      "denormalize_actions will be unavailable at inference.")
        if not stacked:
            print("[per-emb chol] no matrices loaded — falling back to identity noise.")
            return
        # All Choleskies must share the same shape (chunk*dim)².
        shapes = {tuple(t.shape) for t in stacked}
        assert len(shapes) == 1, f"Cholesky shape mismatch across embodiments: {shapes}"
        stack = torch.stack(stacked, dim=0).to(
            self.out_proj.weight.device, dtype=torch.bfloat16
        )
        self.noise_cholesky_stack = stack
        self.embodiment_names = names

        if have_all_mu_sigma and len(mu_stack) == len(stacked):
            mu_shapes = {tuple(t.shape) for t in mu_stack}
            sig_shapes = {tuple(t.shape) for t in sigma_stack}
            assert len(mu_shapes) == 1 and len(sig_shapes) == 1, (
                f"mu/sigma shape mismatch across embodiments: mu={mu_shapes}, sigma={sig_shapes}"
            )
            self.action_mu_stack = torch.stack(mu_stack, dim=0).to(
                self.out_proj.weight.device, dtype=torch.float32
            )
            self.action_sigma_stack = torch.stack(sigma_stack, dim=0).to(
                self.out_proj.weight.device, dtype=torch.float32
            )
            print(f"[per-emb stats] loaded mu/sigma stacks "
                  f"shape={tuple(self.action_mu_stack.shape)}")

        print(f"[per-emb chol] loaded {len(names)} matrices for {names}, "
              f"stack={tuple(stack.shape)}")

    def generate_noise(self, shape, device, dtype, embodiment_id=None):
        """Generate (optionally) correlated noise.

        Resolution order:
          1. `noise_cholesky_stack` + `embodiment_id` → per-sample Cholesky lookup
             (shape [N_emb, D, D]). Each row uses its own L matrix.
          2. `noise_cholesky` (legacy [D, D]) → single matrix applied to the batch.
          3. Neither → identity noise (plain N(0, I)).
        """
        noise = torch.randn(shape, device=device, dtype=dtype)
        b, h, d = shape

        if self.noise_cholesky_stack is not None and embodiment_id is not None:
            stack = self.noise_cholesky_stack.to(device=device, dtype=dtype)
            L_per = stack[embodiment_id.to(device=device, dtype=torch.long)]  # [B, D*H, D*H]
            noise_flat = noise.view(b, -1).unsqueeze(1)                       # [B, 1, D*H]
            # eps @ L.T per sample → einsum("bij,bkj->bki") with k=1
            noise_flat = torch.einsum("bij,bjk->bik", noise_flat, L_per.transpose(-1, -2))
            return noise_flat.squeeze(1).view(b, h, d)

        if self.noise_cholesky is not None:
            noise_flat = noise.view(b, -1)
            noise_flat = noise_flat @ self.noise_cholesky.to(device=device, dtype=dtype).T
            return noise_flat.view(b, h, d)

        return noise

    def denormalize_actions(self, normalised_pred, current_state, embodiment_id=None):
        """Inverse of the dataset's mixed delta+absolute z-score transform.

        Args:
            normalised_pred : [B, chunk_size, action_dim] — model output
            current_state   : [B, action_dim] — proprioception at the chunk start
            embodiment_id   : optional [B] LongTensor selecting per-embodiment
                              mu/sigma from `action_mu_stack` / `action_sigma_stack`.
                              Required in the per-embodiment regime; ignored when
                              only the legacy single-embodiment `action_mu` /
                              `action_sigma` are loaded.

        For each dim d:
            de-zscored[b, t, d] = normalised_pred[b, t, d] * sigma[t, d] + mu[t, d]
            if delta_mask[d] is True (arm joint):
                action[b, t, d] = de-zscored[b, t, d] + current_state[b, d]
            else (gripper, absolute target):
                action[b, t, d] = de-zscored[b, t, d]

        Returns absolute joint-position / gripper actions of shape
        [B, chunk_size, action_dim] suitable for the controller.
        """
        T = normalised_pred.shape[1]
        out_dtype = normalised_pred.dtype
        device = normalised_pred.device

        if self.action_mu_stack is not None and self.action_sigma_stack is not None:
            if embodiment_id is None:
                raise RuntimeError(
                    "Per-embodiment mu/sigma stacks are loaded but no embodiment_id "
                    "was passed to denormalize_actions."
                )
            emb_idx = embodiment_id.to(device=device, dtype=torch.long)
            mu = self.action_mu_stack[emb_idx][:, :T].to(out_dtype)       # [B, T, D]
            sigma = self.action_sigma_stack[emb_idx][:, :T].to(out_dtype) # [B, T, D]
        elif self.action_mu is not None and self.action_sigma is not None:
            mu = self.action_mu[:T].to(out_dtype)                          # [T, D]
            sigma = self.action_sigma[:T].to(out_dtype)                    # [T, D]
        else:
            raise RuntimeError(
                "No action mu/sigma loaded — call load_stats(..., mu_path, sigma_path) "
                "or load_per_embodiment_cholesky(...) with mu/sigma files alongside "
                "each Cholesky."
            )

        de_zscored = normalised_pred * sigma + mu                          # [B, T, D]
        # Add current state only on dims where the dataset subtracted it.
        mask = self.delta_mask.to(device)                                  # [D] bool
        state_add = current_state.unsqueeze(1) * mask                      # zero on gripper dims
        return de_zscored + state_add                                      # [B, T, D]

    def forward(
        self,
        x_t,
        t,
        mixed_cond,
        cos_act,
        sin_act,
        attention_mask=None,
    ):
        """Joint-attention forward (Scenario-2 / B1K parity).

        Args:
          x_t            : [B, chunk_size, action_dim] noisy actions.
          t              : [B] flow-matching time in (0, 1).
          mixed_cond     : (mixed_K, mixed_V), each
                           [num_expert_layers, B, prefix_len, kv_heads * head_dim],
                           produced by KVMixedLayerTransform on the
                           POST-`k_norm` POST-RoPE K stack from
                           `src/qwen_mrope.py:apply_mrope_to_k_stack`. V is just
                           the captured `v_proj` output (no normalization, no RoPE).
          cos_act, sin_act : [B, chunk_size, head_dim] — Qwen MROPE for action
                             positions, computed by `src/qwen_mrope.py:compute_action_cos_sin`.
          attention_mask : optional [B, prefix_len] HF mask (1=valid, 0=pad)
                           covering the VLM prefix.
        """
        mixed_k, mixed_v = mixed_cond
        B, chunk, _ = x_t.shape
        prefix_len = mixed_k.shape[2]
        H_kv, D = self.num_kv_heads, self.head_dim

        # 1. Time conditioning.
        t_cond = self.time_mlp(t.to(self.out_proj.weight.dtype))

        # 2. Action token embedding. B1K parity: no learned positional bias —
        #    MROPE inside JointAttentionBlock is the sole positional encoding
        #    for action tokens ([pi_behavior.py:661]).
        x = self.action_proj(x_t)

        # 3. Build joint attention mask once (shape [B, 1, chunk, prefix_len + chunk]).
        vlm_key_padding_mask = (attention_mask == 0) if attention_mask is not None else None
        attn_mask = build_joint_attn_mask(
            batch=B,
            prefix_len=prefix_len,
            chunk=chunk,
            device=x.device,
            dtype=x.dtype,
            vlm_key_padding_mask=vlm_key_padding_mask,
        )

        # 4. Pass through joint-attention layers.
        for i, layer in enumerate(self.layers):
            # Reshape per-layer VLM K/V from flat [B, prefix_len, kv_heads*head_dim]
            # to [B, kv_heads, prefix_len, head_dim] (SDPA layout).
            vlm_K = mixed_k[i].view(B, prefix_len, H_kv, D).transpose(1, 2).contiguous()
            vlm_V = mixed_v[i].view(B, prefix_len, H_kv, D).transpose(1, 2).contiguous()
            x = layer(
                x,
                t_cond,
                vlm_K, vlm_V,
                cos_act, sin_act,
                attn_mask,
            )

        # 5. Output head — final_norm is AdaRMSNorm; gate is unused at the
        #    output (no further residual). Matches gemma.py:420 `[0]` indexing.
        x, _ = self.final_norm(x, t_cond)
        return self.out_proj(x)

    def compute_loss(self, actions, mixed_cond, cos_act, sin_act, num_samples=1,
                     attention_mask=None, embodiment_id=None):
        """Plain Flow Matching MSE loss with correlated noise.

        Time sampling follows the π0 recipe (Beta(1.5, 1) by default):
            t = Beta(alpha, beta) * 0.999 + 0.001
        which biases mass toward larger t (closer to noise) — empirically
        helps π0/Pi0-style flow-matching policies focus capacity on the
        denoising regime that matters most at inference.
        """
        batch_size = actions.shape[0]
        device = actions.device
        dtype = actions.dtype

        # Beta(alpha, beta) sampler. Recreated if alpha/beta changed or device moved.
        alpha = float(self.time_beta_alpha)
        beta = float(self.time_beta_beta)
        need_new_sampler = (
            not hasattr(self, "_beta_sampler")
            or self._beta_sampler.concentration1.device != device
            or float(self._beta_sampler.concentration1.item()) != alpha
            or float(self._beta_sampler.concentration0.item()) != beta
        )
        if need_new_sampler:
            self._beta_sampler = torch.distributions.Beta(
                torch.tensor(alpha, device=device),
                torch.tensor(beta, device=device),
            )

        total_loss = 0
        for _ in range(num_samples):
            t = self._beta_sampler.sample((batch_size,)) * 0.999 + 0.001
            noise = self.generate_noise(actions.shape, device, dtype,
                                        embodiment_id=embodiment_id)

            t_expanded = t.view(-1, 1, 1).to(dtype)
            x_t = (1 - t_expanded) * actions + t_expanded * noise
            target = noise - actions

            pred = self.forward(x_t, t, mixed_cond, cos_act, sin_act,
                                attention_mask=attention_mask)
            total_loss += F.mse_loss(pred.float(), target.float())

        return total_loss / num_samples

class KVMixedLayerTransform(nn.Module):
    """Behaviour-style cross-layer mix on the VLM's per-layer K and V tensors.

    Fully faithful adaptation of behaviour's KVCacheTransform
    ([behavior-1k-solution/src/b1k/models/pi_behavior.py:35-90]).

    Inputs (Scenario-2 / B1K parity wiring):
      • K_stack : POST-`k_norm` POST-RoPE per-layer K from Qwen, produced
        by `src/qwen_mrope.py:apply_mrope_to_k_stack` — shape
        [L_vlm, B, prefix_len, kv_heads * head_dim], flat layout.
      • V_stack : raw `v_proj` output captured by `src/kv_capture.py` —
        same shape; V has no normalization or RoPE in Qwen3VL.

    Properties (unchanged from previous wiring; just operates on a different
    input regime now that head geometry matches Qwen3VL — no cond_proj
    required downstream):
      • two independent unconstrained linear coefficient matrices
        (k_coeffs, v_coeffs), each [L_expert, L_vlm], init = identity
      • two independent per-layer biases (k_bias, v_bias), each
        [L_expert, kv_dim], init = zeros
      • forward(K_stack, V_stack) → (mixed_k, mixed_v) — both
        [L_expert, B, prefix_len, kv_heads * head_dim], directly consumed
        by JointAttentionBlock (after a per-layer reshape to
        [B, kv_heads, prefix_len, head_dim] inside the expert forward).

    Identity init combined with already-Qwen-processed K/V means the
    expert at step 0 sees the exact pretrained Qwen K/V — the
    "identity-at-step-0" prior described in the plan.

    The cross-layer einsum is a linear combination, so it commutes with
    the per-layer RoPE (RoPE rotates each position by the same angle
    across all layers). The non-linear `k_norm` is applied before this
    transform (per-layer), so the mix sees already-normed K's.
    """
    def __init__(self, num_vlm_layers, num_expert_layers, kv_dim):
        super().__init__()
        if num_expert_layers == num_vlm_layers:
            init = torch.eye(num_vlm_layers)
        else:
            init = torch.zeros(num_expert_layers, num_vlm_layers)
            init[:, -1] = 1.0
        self.k_coeffs = nn.Parameter(init.clone())
        self.v_coeffs = nn.Parameter(init.clone())
        self.k_bias = nn.Parameter(torch.zeros(num_expert_layers, kv_dim))
        self.v_bias = nn.Parameter(torch.zeros(num_expert_layers, kv_dim))

    def forward(self, kv_stacks):
        K_stack, V_stack = kv_stacks  # each [L_vlm, B, seq, kv_dim]
        mixed_k = torch.einsum('ij,jb...->ib...', self.k_coeffs, K_stack)
        mixed_k = mixed_k + self.k_bias.view(-1, 1, 1, self.k_bias.shape[-1])
        mixed_v = torch.einsum('ij,jb...->ib...', self.v_coeffs, V_stack)
        mixed_v = mixed_v + self.v_bias.view(-1, 1, 1, self.v_bias.shape[-1])
        return mixed_k, mixed_v


# Backwards-compatible alias.
MixedLayerTransform = KVMixedLayerTransform
