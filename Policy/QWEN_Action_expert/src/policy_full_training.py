import os
import torch
import numpy as np
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
import torch.nn as nn

class Qwen3RobotPolicyKI:
    """Inference policy for KI-trained Scenario-2 (B1K joint-attention) action expert.

    Wires the trained FlowMatchingActionExpert + KVMixedLayerTransform
    together with the frozen Qwen3-VL backbone. Includes KI-specific logic:
      - Per-embodiment Cholesky matrices.
      - Vision Conv3d -> Linear patch swap (optional).
      - Modified Action Expert architecture (mlp_dim=2304, time_cond_dim=256).

    Inference data flow per call to predict():
      1. Build [vision + instruction] prompt → run model.generate()
         to produce the subtask text token-by-token (cached, fast).
      2. Construct a single full prompt [prefix + subtask + <|im_end|>]
         and run a SINGLE forward pass with KVCapture active to grab
         pre-`k_norm` pre-RoPE K, V per VLM layer plus the model's cos/sin.
      3. apply_mrope_to_k_stack to reproduce Qwen's post-`k_norm` post-RoPE K.
      4. KVMixedLayerTransform mixes across VLM layers → (mixed_K, mixed_V).
      5. Compute action MROPE (cos_act, sin_act) at positions
         [prefix_len + offset]_3 (text-style).
      6. Euler integration of the flow-matching ODE through the joint-attention
         action expert. Inpainting from the previous chunk uses the same math
         as before (Σ_UO Σ_OO^-1 correction), now per-embodiment.
    """

    def __init__(
        self,
        checkpoint_path,
        action_expert_path=None,
        mixed_transform_path=None,
        stats_dir=None,
        embodiment_cholesky_paths=None,
        cholesky_shrink_beta=0.5,
        use_linear_patch=False,
        num_expert_layers=None,
        device="cuda",
        dtype=torch.bfloat16,
    ):
        self.device = device
        self.dtype = dtype

        # 1. Load VLM.
        if not os.path.exists(os.path.join(checkpoint_path, "config.json")):
            raise FileNotFoundError(
                f"config.json not found in '{checkpoint_path}'. "
                "Copy config.json, tokenizer files, and preprocessor configs from the base model "
                "into the checkpoint directory before running inference."
            )

        print(f"Loading Qwen3-VL from {checkpoint_path}...")
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            checkpoint_path,
            torch_dtype=dtype,
            device_map=device,
            trust_remote_code=True,
        ).eval()

        self.processor = AutoProcessor.from_pretrained(checkpoint_path, trust_remote_code=True)
        
        # KI: Cap vision tokens.
        self.processor.image_processor.size["shortest_edge"] = 4 * 32 * 32    # 4,096 px min
        self.processor.image_processor.size["longest_edge"]  = 256 * 32 * 32  # 262,144 px max

        # KI: Conv3d -> Linear patch swap
        if use_linear_patch:
            class Qwen3VLVisionPatchEmbedLinear(nn.Module):
                def __init__(self, config):
                    super().__init__()
                    self.patch_size = config.patch_size
                    self.temporal_patch_size = config.temporal_patch_size
                    self.in_channels = config.in_channels
                    self.embed_dim = config.hidden_size
                    self.flattened_patch_dim = (
                        self.in_channels * self.temporal_patch_size * (self.patch_size**2)
                    )
                    self.proj = nn.Linear(
                        self.flattened_patch_dim, self.embed_dim, bias=True
                    )

                def forward(self, h):
                    target_dtype = self.proj.weight.dtype
                    h = h.view(-1, self.flattened_patch_dim)
                    return self.proj(h.to(dtype=target_dtype))

            vision_model = self.model.model.visual if hasattr(self.model.model, "visual") else None
            if vision_model is not None and hasattr(vision_model, "patch_embed"):
                old = vision_model.patch_embed.proj
                new_embed = Qwen3VLVisionPatchEmbedLinear(vision_model.config)
                with torch.no_grad():
                    new_embed.proj.weight.copy_(old.weight.view(old.weight.size(0), -1))
                    if old.bias is not None:
                        new_embed.proj.bias.copy_(old.bias)
                new_embed.to(device=old.weight.device, dtype=old.weight.dtype)
                vision_model.patch_embed = new_embed
                print("✓ Conv3d → Linear patch applied to vision model")

        # 2. Build action expert + KV transform
        from action_expert import FlowMatchingActionExpert, KVMixedLayerTransform
        from kv_capture import KVCapture
        from qwen_mrope import (
            apply_mrope_to_k_stack,
            build_action_mrope_position_ids,
            compute_action_cos_sin,
        )
        self._apply_mrope_to_k_stack = apply_mrope_to_k_stack
        self._build_action_mrope_position_ids = build_action_mrope_position_ids
        self._compute_action_cos_sin = compute_action_cos_sin

        if hasattr(self.model.config, 'text_config'):
            vlm_num_layers = self.model.config.text_config.num_hidden_layers
            num_kv_heads = self.model.config.text_config.num_key_value_heads
            head_dim = self.model.config.text_config.head_dim
        else:
            vlm_num_layers = getattr(self.model.config, 'num_hidden_layers', 28)
            num_kv_heads = getattr(self.model.config, 'num_key_value_heads', 8)
            head_dim = getattr(self.model.config, 'head_dim', 128)
        kv_dim = num_kv_heads * head_dim
        
        expert_num_layers = num_expert_layers if num_expert_layers is not None else vlm_num_layers

        self.kv_capture = KVCapture(self.model.model)
        self.mixed_transform = KVMixedLayerTransform(
            num_vlm_layers=vlm_num_layers,
            num_expert_layers=expert_num_layers,
            kv_dim=kv_dim,
        ).to(device, dtype=dtype).eval()

        # KI architecture params: mlp_dim=2304, time_cond_dim=256, 16 Q heads, 8 KV heads
        self.action_expert = FlowMatchingActionExpert(
            action_dim=14,
            chunk_size=30,
            hidden_dim=768,
            num_layers=expert_num_layers,
            num_q_heads=16,
            num_kv_heads=8,
            head_dim=128,
            mlp_dim=2304,
            time_cond_dim=256,
        ).to(device, dtype=dtype).eval()
        
        # Auto-detect .pth files from checkpoint_path when not explicitly supplied.
        if action_expert_path is None:
            candidate = os.path.join(checkpoint_path, "action_expert.pth")
            if os.path.exists(candidate):
                action_expert_path = candidate

        if mixed_transform_path is None:
            candidate = os.path.join(checkpoint_path, "mixed_transform.pth")
            if os.path.exists(candidate):
                mixed_transform_path = candidate

        if action_expert_path and os.path.exists(action_expert_path):
            self.action_expert.load_state_dict(
                torch.load(action_expert_path, map_location=device, weights_only=True)
            )
            print(f"Loaded Action Expert weights from {action_expert_path}")
        else:
            print("WARNING: no action_expert.pth found — action expert has random weights!")

        if mixed_transform_path and os.path.exists(mixed_transform_path):
            self.mixed_transform.load_state_dict(
                torch.load(mixed_transform_path, map_location=device, weights_only=True)
            )
            print(f"Loaded Mixed Transform weights from {mixed_transform_path}")
        else:
            print("WARNING: no mixed_transform.pth found — KV transform has random weights!")

        # 3. Load Correlation and Normalization Stats
        if stats_dir:
            self.action_expert.load_stats(
                cholesky_path="", # skip legacy cholesky loading if using per-emb
                mu_path=os.path.join(stats_dir, "action_mu.npy"),
                sigma_path=os.path.join(stats_dir, "action_sigma.npy")
            )
            print(f"Loaded mu/sigma statistics from {stats_dir}")

        if embodiment_cholesky_paths:
            self.action_expert.load_per_embodiment_cholesky(
                embodiment_cholesky_paths, shrink_beta=cholesky_shrink_beta
            )
            print(f"Loaded per-embodiment Cholesky matrices for: {list(embodiment_cholesky_paths.keys())}")
        elif stats_dir:
            # Fallback to single legacy cholesky
            legacy_chol_path = os.path.join(stats_dir, "action_correlation_cholesky.npy")
            if os.path.exists(legacy_chol_path):
                self.action_expert.load_stats(
                    cholesky_path=legacy_chol_path,
                    shrink_beta=cholesky_shrink_beta
                )
                print(f"Loaded single legacy Cholesky from {legacy_chol_path}")

        # Precompute Inpainting Matrices for whatever cholesky state we have
        self._precompute_inpainting_matrices()

        # Inference State
        self.last_action_chunk = None
        self.step_count = 0

        # Hyperparameters from BEHAVIOR-1K paper
        self.num_inpainting_steps = 4
        self.time_threshold_inpaint = 0.3
        self.flow_inference_steps = 20

    def _precompute_inpainting_matrices(self):
        """Precomputes Σ_{UO} @ Σ_{OO}^-1 for correction propagation.
        Supports both single legacy Cholesky and per-embodiment Cholesky stack.
        """
        self.correction_matrices = [] # list of correction matrices
        self.is_per_embodiment_correction = False
        
        H, D = self.action_expert.chunk_size, self.action_expert.action_dim
        num_O = self.num_inpainting_steps * D

        O_indices = np.arange(num_O)
        U_indices = np.arange(num_O, H * D)
        
        self.O_indices = torch.from_numpy(O_indices).to(self.device)
        self.U_indices = torch.from_numpy(U_indices).to(self.device)

        matrices_to_process = []
        if getattr(self.action_expert, "noise_cholesky_stack", None) is not None:
            self.is_per_embodiment_correction = True
            for i in range(self.action_expert.noise_cholesky_stack.shape[0]):
                matrices_to_process.append(self.action_expert.noise_cholesky_stack[i].cpu().numpy())
        elif getattr(self.action_expert, "noise_cholesky", None) is not None:
            matrices_to_process.append(self.action_expert.noise_cholesky.cpu().numpy())
        else:
            return # No correlation matrix, no correction

        for L in matrices_to_process:
            Sigma = L @ L.T
            
            Sigma_OO = Sigma[np.ix_(O_indices, O_indices)]
            Sigma_UO = Sigma[np.ix_(U_indices, O_indices)]
            
            # Regularize Sigma_OO for stability
            eps = 1e-6 * max(np.mean(np.diag(Sigma_OO)), 1.0)
            Sigma_OO_reg = Sigma_OO + eps * np.eye(len(Sigma_OO))
            
            # correction_matrix = Σ_{UO} @ Σ_{OO}^-1
            correction_matrix = torch.from_numpy(
                np.linalg.solve(Sigma_OO_reg, Sigma_UO.T).T
            ).to(self.device, dtype=self.dtype)
            self.correction_matrices.append(correction_matrix)

    def reset(self):
        self.last_action_chunk = None
        self.step_count = 0

    def interpolate_actions(self, actions, target_steps=20):
        """Action Compression via Cubic Spline Interpolation (Section 7.2)."""
        from scipy.interpolate import CubicSpline
        current_steps = actions.shape[0]
        x = np.linspace(0, 1, current_steps)
        x_new = np.linspace(0, 1, target_steps)
        
        cs = CubicSpline(x, actions, axis=0)
        return cs(x_new)

    @torch.no_grad()
    def predict(self, images, instruction, state=None, embodiment_id=None):
        """
        images: list of PIL Images (one per camera)
        instruction: str
        state: list/array of raw robot joint positions (action_dim values).
               Pass state in the same units the model was trained on.
        embodiment_id: int index corresponding to the ordered embodiment_cholesky_paths
                       used during init. Default None.
        """
        action_dim = self.action_expert.action_dim
        chunk_size = self.action_expert.chunk_size

        # ── State pre-processing ────────────────────────────────────────────────
        state_arr = np.array(state, dtype=np.float32) if state is not None else None
        q_current_tensor = None
        if state_arr is not None:
            q_np = state_arr[:action_dim]
            q_current_tensor = (
                torch.from_numpy(q_np).to(device=self.device, dtype=self.dtype).view(1, 1, -1)
            )

        # ── 1. Build prompt ─────────────────────────────────────────────────────
        conversation = [{"role": "user", "content": []}]
        for img in images:
            conversation[0]["content"].append({"type": "image"})

        user_text = f"{instruction} [Robot_subtask]"
        # [STATE-DISABLED] Intentionally NOT feeding state into the text prompt
        # to match the KI joint training config.

        conversation[0]["content"].append({"type": "text", "text": user_text})
        text = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, return_tensors="pt").to(self.device)

        # ── 2. Generate subtask text (cached, fast) ─────────────────────────────
        gen_output = self.model.generate(
            **inputs,
            max_new_tokens=20,
            use_cache=True,
            return_dict_in_generate=True,
        )
        output_ids = gen_output.sequences
        subtask_text = self.processor.batch_decode(
            output_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
        )[0]

        # ── 3. Single forward pass on [prefix + subtask_text] with KVCapture ────
        conversation.append({"role": "assistant", "content": subtask_text})
        full_text = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
        full_inputs = self.processor(
            text=[full_text], images=images, return_tensors="pt"
        ).to(self.device)
        self.kv_capture.reset()
        _ = self.model(**full_inputs)  # captures K, V, cos, sin
        K_stack, V_stack = self.kv_capture.stack()      # [L, 1, S, kv_dim], pre-`k_norm` pre-RoPE
        cos_vlm, sin_vlm = self.kv_capture.cos_sin()    # [1, S, head_dim]

        # ── 5. Reproduce Qwen's post-`k_norm` post-RoPE K (Scenario-2 parity) ───
        K_stack = self._apply_mrope_to_k_stack(
            K_stack=K_stack,
            k_norms=self.kv_capture.k_norms,
            cos=cos_vlm.to(dtype=K_stack.dtype),
            sin=sin_vlm.to(dtype=K_stack.dtype),
            num_kv_heads=self.action_expert.num_kv_heads,
            head_dim=self.action_expert.head_dim,
        )

        # Cross-layer mix.
        mixed_K, mixed_V = self.mixed_transform((K_stack, V_stack))   # [L_exp, 1, S, kv_dim]
        mixed_cond = (mixed_K, mixed_V)

        # ── 6. Action MROPE: position_ids = [prefix_len + offset]_3 ─────────────
        prefix_len = full_inputs["attention_mask"].sum(dim=-1).long()  # [1]
        action_pids = self._build_action_mrope_position_ids(
            prefix_len=prefix_len,
            chunk_size=chunk_size,
            batch=1,
            device=self.device,
        )
        cos_act, sin_act = self._compute_action_cos_sin(
            self.kv_capture.rotary_emb, action_pids, ref_tensor=K_stack[0],
        )
        cos_act = cos_act.to(dtype=self.dtype)
        sin_act = sin_act.to(dtype=self.dtype)

        # ── 7. Correlated noise ─────────────────────────────────────────────────
        emb_id_tensor = None
        if embodiment_id is not None:
            emb_id_tensor = torch.tensor([embodiment_id], device=self.device, dtype=torch.long)
            
        noise = self.action_expert.generate_noise(
            (1, chunk_size, action_dim), self.device, self.dtype, embodiment_id=emb_id_tensor
        )

        # Select the correct inpainting correction matrix
        correction_mat = None
        if len(self.correction_matrices) > 0:
            if self.is_per_embodiment_correction and embodiment_id is not None:
                if embodiment_id < len(self.correction_matrices):
                    correction_mat = self.correction_matrices[embodiment_id]
            else:
                correction_mat = self.correction_matrices[0]

        # ── 8. Inpainting constraints (from previous chunk) ─────────────────────
        fixed_z_O = None
        x0_O = None
        if self.last_action_chunk is not None and q_current_tensor is not None:
            prev_overlap = self.last_action_chunk[:, -self.num_inpainting_steps:, :]  # [1, 4, 14] absolute
            deltas_O = prev_overlap - q_current_tensor  # [1, 4, 14]
            x0_O = (
                (deltas_O - self.action_expert.action_mu[: self.num_inpainting_steps].unsqueeze(0))
                / (self.action_expert.action_sigma[: self.num_inpainting_steps].unsqueeze(0) + 1e-5)
            ).reshape(1, -1)
            fixed_z_O = noise.reshape(1, -1)[:, self.O_indices]

        # ── 9. Euler integration with joint-attention action expert ─────────────
        attn_mask = full_inputs["attention_mask"]
        x_t = noise
        dt = -1.0 / self.flow_inference_steps

        for i in range(self.flow_inference_steps):
            t = torch.ones(1, device=self.device, dtype=self.dtype) * (1.0 + i * dt)
            v_t = self.action_expert(
                x_t, t, mixed_cond, cos_act, sin_act,
                attention_mask=attn_mask,
            )
            x_t = x_t + dt * v_t

            current_t = 1.0 + (i + 1) * dt
            if fixed_z_O is not None and correction_mat is not None and current_t > self.time_threshold_inpaint:
                x_flat = x_t.reshape(1, -1)
                target_O = (1.0 - current_t) * x0_O + current_t * fixed_z_O
                delta_O = target_O - x_flat[:, self.O_indices]
                x_flat[:, self.O_indices] = target_O
                delta_U = torch.matmul(delta_O, correction_mat.T)
                if torch.max(torch.abs(delta_U)) < 1.0:
                    x_flat[:, self.U_indices] += delta_U
                x_t = x_flat.view(1, chunk_size, action_dim)

        # ── 10. Denormalize: recover absolute joint positions ────────────────────
        if q_current_tensor is not None:
            # denormalize_actions expects [B, T, D] and q_current [B, D]
            q_current_flat = q_current_tensor.squeeze(1) # [1, 14]
            absolute_actions = self.action_expert.denormalize_actions(
                x_t, q_current_flat, embodiment_id=emb_id_tensor,
            )
            actions = absolute_actions.cpu().numpy()[0]   # [chunk_size, action_dim]
            self.last_action_chunk = absolute_actions
        else:
            # No state provided: return raw deltas. Per-embodiment regime: select
            # mu/sigma by embodiment_id; legacy: use the single-embodiment buffers.
            if self.action_expert.action_mu_stack is not None and emb_id_tensor is not None:
                mu_t = self.action_expert.action_mu_stack[emb_id_tensor.long()]   # [1, T, D]
                sg_t = self.action_expert.action_sigma_stack[emb_id_tensor.long()] # [1, T, D]
                deltas = x_t * (sg_t + 1e-5) + mu_t
            else:
                deltas = x_t * (self.action_expert.action_sigma.unsqueeze(0) + 1e-5) + \
                         self.action_expert.action_mu.unsqueeze(0)
            actions = deltas.cpu().numpy()[0]
            self.last_action_chunk = deltas

        # ── 11. Gripper correction (placeholder) ─────────────────────────────────
        # TODO: add task-specific open/close rules here (see B1K correction_rules.py)

        self.step_count += 1
        return actions, subtask_text
