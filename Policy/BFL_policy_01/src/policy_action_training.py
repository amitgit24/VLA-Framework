import os
import torch
import numpy as np
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

class Qwen3RobotPolicy:
    """Inference policy for the Scenario-2 (B1K joint-attention) action expert.

    Wires the trained FlowMatchingActionExpert + KVMixedLayerTransform
    together with the frozen Qwen3-VL backbone.

    Inference data flow per call to predict():
      1. Build [vision + instruction + state-bins] prompt → run model.generate()
         to produce the subtask text token-by-token (cached, fast).
      2. Construct a single full prompt [prefix + subtask + <|action_start|>]
         and run a SINGLE forward pass with KVCapture active to grab
         pre-`k_norm` pre-RoPE K, V per VLM layer plus the model's cos/sin.
      3. apply_mrope_to_k_stack to reproduce Qwen's post-`k_norm` post-RoPE K.
      4. KVMixedLayerTransform mixes across VLM layers → (mixed_K, mixed_V).
      5. Compute action MROPE (cos_act, sin_act) at positions
         [prefix_len + offset]_3 (text-style — see src/qwen_mrope.py).
      6. Euler integration of the flow-matching ODE through the joint-attention
         action expert. Inpainting from the previous chunk uses the same math
         as before (Σ_UO Σ_OO^-1 correction).
    """

    def __init__(
        self,
        checkpoint_path,
        action_expert_path=None,
        mixed_transform_path=None,
        stats_dir=None,
        device="cuda",
        dtype=torch.bfloat16,
    ):
        self.device = device
        self.dtype = dtype

        # 1. Load VLM.
        print(f"Loading Qwen3-VL from {checkpoint_path}...")
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            checkpoint_path,
            torch_dtype=dtype,
            device_map=device,
            trust_remote_code=True,
        ).eval()

        self.processor = AutoProcessor.from_pretrained(checkpoint_path, trust_remote_code=True)

        # 2. Build action expert + KV transform with the same head geometry
        #    used in training (Scenario 2 / B1K parity).
        from action_expert import FlowMatchingActionExpert, KVMixedLayerTransform
        from kv_capture import KVCapture
        from qwen_mrope import (
            apply_mrope_to_k_stack,
            build_action_mrope_position_ids,
            compute_action_cos_sin,
        )
        # Stash these so predict() can call them without re-importing.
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

        self.kv_capture = KVCapture(self.model)
        self.mixed_transform = KVMixedLayerTransform(
            num_vlm_layers=vlm_num_layers,
            num_expert_layers=vlm_num_layers,
            kv_dim=kv_dim,
        ).to(device, dtype=dtype).eval()

        self.action_expert = FlowMatchingActionExpert(
            action_dim=14,
            chunk_size=30,
            hidden_dim=768,
            num_layers=vlm_num_layers,
            num_q_heads=16,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            mlp_dim=2816,
        ).to(device, dtype=dtype).eval()
        
        # Load weights if provided
        if action_expert_path and os.path.exists(action_expert_path):
            self.action_expert.load_state_dict(torch.load(action_expert_path, map_location=device))
            print(f"Loaded Action Expert weights from {action_expert_path}")
        
        if mixed_transform_path and os.path.exists(mixed_transform_path):
            self.mixed_transform.load_state_dict(torch.load(mixed_transform_path, map_location=device))
            print(f"Loaded Mixed Transform weights from {mixed_transform_path}")

        # 3. Load Correlation and Normalization Stats
        if stats_dir:
            self.action_expert.load_stats(
                os.path.join(stats_dir, "action_correlation_cholesky.npy"),
                os.path.join(stats_dir, "action_mu.npy"),
                os.path.join(stats_dir, "action_sigma.npy")
            )
            # Precompute Inpainting Matrices
            self._precompute_inpainting_matrices()
            print(f"Loaded statistics and precomputed inpainting matrices from {stats_dir}")

        # Inference State
        self.last_action_chunk = None
        self.subtask_history = []
        self.step_count = 0
        
        # Hyperparameters from BEHAVIOR-1K paper
        self.num_inpainting_steps = 4
        self.time_threshold_inpaint = 0.3
        self.flow_inference_steps = 20
        self.subtask_voting_window = 3

    def _precompute_inpainting_matrices(self):
        """Precomputes Σ_{UO} @ Σ_{OO}^-1 for correction propagation."""
        # ... (implementation same as before) ...
        if self.action_expert.noise_cholesky is None:
            return
        L = self.action_expert.noise_cholesky.cpu().numpy()
        Sigma = L @ L.T
        
        H, D = self.action_expert.chunk_size, self.action_expert.action_dim
        num_O = self.num_inpainting_steps * D

        O_indices = np.arange(num_O)
        U_indices = np.arange(num_O, H * D)
        
        Sigma_OO = Sigma[np.ix_(O_indices, O_indices)]
        Sigma_UO = Sigma[np.ix_(U_indices, O_indices)]
        
        # Regularize Sigma_OO for stability
        eps = 1e-6 * max(np.mean(np.diag(Sigma_OO)), 1.0)
        Sigma_OO_reg = Sigma_OO + eps * np.eye(len(Sigma_OO))
        
        # correction_matrix = Σ_{UO} @ Σ_{OO}^-1
        self.correction_matrix = torch.from_numpy(
            np.linalg.solve(Sigma_OO_reg, Sigma_UO.T).T
        ).to(self.device, dtype=self.dtype)
        
        self.O_indices = torch.from_numpy(O_indices).to(self.device)
        self.U_indices = torch.from_numpy(U_indices).to(self.device)

    def reset(self):
        self.last_action_chunk = None
        self.subtask_history = []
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
    def predict(self, images, instruction, state=None):
        """
        images: list of PIL Images (one per camera)
        instruction: str
        state: list/array of raw robot joint positions (action_dim values).
               Pass state in the same units the model was trained on (raw joint space,
               NOT p01/p99 normalised). Used as q_current to recover absolute actions.
        """
        from collections import Counter

        action_dim = self.action_expert.action_dim
        chunk_size = self.action_expert.chunk_size

        # ── State pre-processing ────────────────────────────────────────────────
        state_arr = np.array(state, dtype=np.float32) if state is not None else None
        # q_current tensor used as anchor for delta→absolute conversion
        q_current_tensor = None
        if state_arr is not None:
            q_np = state_arr[:action_dim]
            q_current_tensor = (
                torch.from_numpy(q_np).to(device=self.device, dtype=self.dtype).view(1, 1, -1)
            )

        # ── 1. Build prompt ─────────────────────────────────────────────────────
        conversation = [{"role": "user", "content": []}, {"role": "assistant", "content": []}]
        for img in images:
            conversation[0]["content"].append({"type": "image"})

        user_text = f"{instruction} [Robot subtask]"
        if state_arr is not None:
            # Bin state to [0,255] text tokens (same scheme as training dataset.py)
            s_clipped = np.clip(state_arr, -1.0, 1.0)
            s_bins = np.round((s_clipped + 1.0) / 2.0 * 255).astype(int)
            user_text += f" state : {' '.join(map(str, s_bins.tolist()))}"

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

        # ── 3. Stage voting ─────────────────────────────────────────────────────
        self.subtask_history.append(subtask_text)
        if len(self.subtask_history) > self.subtask_voting_window:
            self.subtask_history.pop(0)
        counts = Counter(self.subtask_history)
        voted_subtask = counts.most_common(1)[0][0]

        # ── 4. Single forward pass on [prefix + voted_subtask] with KVCapture ───
        # We need K, V, cos, sin per VLM layer for the joint-attention action
        # expert. generate()'s incremental decode caches don't expose these
        # cleanly, so re-run a single forward on the full prompt to capture.
        full_inputs = self.processor(
            text=[text + voted_subtask], images=images, return_tensors="pt"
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
        noise = self.action_expert.generate_noise((1, chunk_size, action_dim), self.device, self.dtype)

        # ── 8. Inpainting constraints (from previous chunk) ─────────────────────
        # last_action_chunk stores ABSOLUTE joint positions from the previous chunk.
        # Deltas for inpainting are computed relative to the NEW chunk's q_current.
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
        # The expert's attention_mask covers the VLM prefix only; padding in a
        # batch=1 inference run is zero-length so we don't need a fast_token_mask.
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
            if fixed_z_O is not None and current_t > self.time_threshold_inpaint:
                x_flat = x_t.reshape(1, -1)
                target_O = (1.0 - current_t) * x0_O + current_t * fixed_z_O
                delta_O = target_O - x_flat[:, self.O_indices]
                x_flat[:, self.O_indices] = target_O
                delta_U = torch.matmul(delta_O, self.correction_matrix.T)
                if torch.max(torch.abs(delta_U)) < 1.0:
                    x_flat[:, self.U_indices] += delta_U
                x_t = x_flat.view(1, chunk_size, action_dim)

        # ── 9. Denormalize: undo per-timestamp mu/sigma ──────────────────────────
        deltas = x_t * (self.action_expert.action_sigma.unsqueeze(0) + 1e-5) + \
                 self.action_expert.action_mu.unsqueeze(0)  # [1, chunk_size, action_dim]

        # ── 10. Recover absolute joint positions ─────────────────────────────────
        # The action expert was trained on deltas relative to q_current (the first
        # action of each chunk, which equals the robot state at chunk start).
        # Adding q_current back converts deltas → executable joint angles.
        if q_current_tensor is not None:
            absolute_actions = deltas + q_current_tensor  # broadcast over chunk dim
            actions = absolute_actions.cpu().numpy()[0]   # [chunk_size, action_dim]
            # Store absolute actions for next chunk's inpainting constraint
            self.last_action_chunk = absolute_actions
        else:
            # No state provided: return raw deltas and warn (robot control will drift)
            actions = deltas.cpu().numpy()[0]
            self.last_action_chunk = deltas

        # ── 11. Gripper correction (placeholder) ─────────────────────────────────
        # TODO: add task-specific open/close rules here (see B1K correction_rules.py)

        self.step_count += 1
        return actions, voted_subtask
