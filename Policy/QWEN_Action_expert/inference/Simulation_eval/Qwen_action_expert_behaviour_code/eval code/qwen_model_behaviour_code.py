import os
import sys
import json
import torch
import numpy as np
from PIL import Image
from scipy.interpolate import interp1d

# Default PRETRAINING_ROOT resolves relative to this file so the path stays
# valid when Accenture_Project is moved to a different disk/mount.
# This file lives at: <Accenture_Project>/Policy/QWEN_Action_expert/inference/
#                     Simulation_eval/Qwen_.../eval code/qwen_model_behaviour_code.py
# Four dirname calls up from this file's directory → QWEN_Action_expert/
_this_dir = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_PRETRAIN_ROOT = os.path.normpath(os.path.join(_this_dir, "../../../.."))
PRETRAINING_ROOT = os.environ.get("QWEN_PRETRAIN_ROOT", _DEFAULT_PRETRAIN_ROOT)
if PRETRAINING_ROOT not in sys.path:
    sys.path.insert(0, PRETRAINING_ROOT)
_src_dir = os.path.join(PRETRAINING_ROOT, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

try:
    from action_expert import FlowMatchingActionExpert, MixedLayerTransform
    from kv_capture import KVCapture
    from qwen_mrope import (
        apply_mrope_to_k_stack,
        build_action_mrope_position_ids,
        compute_action_cos_sin,
    )
except ImportError as e:
    raise ImportError(
        f"Could not import action_expert / kv_capture / qwen_mrope from {_src_dir}. "
        f"Set QWEN_PRETRAIN_ROOT to the v2 directory containing src/action_expert.py, "
        f"src/kv_capture.py, and src/qwen_mrope.py. Underlying error: {e}"
    ) from e


class QwenActionExpertBehaviourCode:
    def __init__(
        self,
        checkpoint_path,
        action_expert_path=None,
        mixed_transform_path=None,
        stats_dir=None,
        dataset_stats_path=None,
        dataset_name="Robotwin",
        num_denoise_steps=20,
        action_horizon=30,
        action_step=30,
        action_type="delta",
        attn_layer=None,
        use_soft_inpainting=True,
        use_cubic_spline=False,
        use_gripper_correction=True,
        actions_to_execute=26,
        execute_in_n_steps=20,
        actions_to_keep=4,
        time_threshold_inpaint=0.3,
        gripper_var_threshold=0.15,
        use_ema=False,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16

        self.checkpoint_path = checkpoint_path
        self.action_expert_path = action_expert_path
        self.mixed_transform_path = mixed_transform_path
        self.stats_dir = stats_dir
        self.dataset_stats_path = dataset_stats_path
        self.dataset_name = dataset_name

        self.num_denoise_steps = num_denoise_steps
        self.action_horizon = action_horizon
        self.action_step = action_step
        self.action_type = action_type
        self.attn_layer = attn_layer

        self.use_soft_inpainting = use_soft_inpainting
        self.use_cubic_spline = use_cubic_spline
        self.use_gripper_correction = use_gripper_correction

        # Eval tricks
        self.actions_to_execute = actions_to_execute
        self.execute_in_n_steps = execute_in_n_steps
        self.actions_to_keep = actions_to_keep
        self.time_threshold_inpaint = time_threshold_inpaint
        self.gripper_var_threshold = gripper_var_threshold

        self.observation_window = None
        self.instruction = None
        self.frame_idx = 0
        self.last_action_chunk = None
        self.subtask_log = []
        # ── FIXED SUBTASK ──────────────────────────────────────────────────────
        # Set to a non-None string to bypass model.generate() and use this text
        # directly as the subtask.  The VLM forward pass (KV capture) still runs
        # normally — only the generate() call is skipped.
        # Example: model.fixed_subtask = "pick up the red block with right hand"
        # Set back to None to restore the auto-generated subtask behaviour.
        self.fixed_subtask = None
        # ── END FIXED SUBTASK ──────────────────────────────────────────────────
        # =========================================================
        # DEBUG BLOCK 1/3 — Action chunk file logger (removable)
        # Purpose : Holds the path to _action_chunk_debug.txt so
        #           get_action() can append raw chunk data to it.
        # Wired by: script/eval_policy.py (DEBUG BLOCK in main())
        # To remove: delete the 2 lines below (self.action_log_path)
        #            and the two DEBUG blocks in get_action() and
        #            reset_obsrvationwindows() below.
        # =========================================================
        self.action_log_path = None  # DEBUG — set by eval_policy.py after model load

        print(f"Loading Qwen3-VL from {checkpoint_path}...")
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            checkpoint_path,
            torch_dtype=self.dtype,
            device_map=self.device,
            trust_remote_code=True,
            ignore_mismatched_sizes=True,
        ).eval()
        self._fix_patch_embed_if_needed(checkpoint_path)

        try:
            self.processor = AutoProcessor.from_pretrained(
                checkpoint_path, trust_remote_code=True
            )
        except Exception as e:
            print(f"Fallback to Qwen/Qwen3-VL-2B-Instruct: {e}")
            self.processor = AutoProcessor.from_pretrained(
                "Qwen/Qwen3-VL-2B-Instruct", trust_remote_code=True
            )

        text_cfg = getattr(self.model.config, "text_config", self.model.config)
        num_layers = getattr(text_cfg, "num_hidden_layers", 28)
        num_kv_heads = getattr(text_cfg, "num_key_value_heads", 8)
        head_dim = getattr(text_cfg, "head_dim", 128)
        kv_dim = num_kv_heads * head_dim

        expert_num_layers = (
            self.attn_layer if self.attn_layer is not None else num_layers
        )

        self.mixed_transform = (
            MixedLayerTransform(
                num_vlm_layers=num_layers,
                num_expert_layers=expert_num_layers,
                kv_dim=kv_dim,
            )
            .to(self.device, dtype=self.dtype)
            .eval()
        )

        self.action_expert = (
            FlowMatchingActionExpert(
                action_dim=14,
                chunk_size=self.action_horizon,
                hidden_dim=768,
                num_layers=expert_num_layers,
                num_q_heads=16,
                num_kv_heads=8,
                head_dim=128,
                mlp_dim=2304,
                time_cond_dim=256,
            )
            .to(self.device, dtype=self.dtype)
            .eval()
        )

        if action_expert_path and os.path.exists(action_expert_path):
            self.action_expert.load_state_dict(
                torch.load(
                    action_expert_path, map_location=self.device, weights_only=True
                )
            )
            print(f"Loaded Action Expert weights from {action_expert_path}")
        else:
            print(f"Warning: Action Expert path not found: {action_expert_path}")

        if mixed_transform_path and os.path.exists(mixed_transform_path):
            self.mixed_transform.load_state_dict(
                torch.load(
                    mixed_transform_path, map_location=self.device, weights_only=True
                )
            )
            print(f"Loaded Mixed Transform weights from {mixed_transform_path}")
        else:
            print(f"Warning: Mixed Transform path not found: {mixed_transform_path}")

        if use_ema:
            raise NotImplementedError(
                "EMA loading is not implemented for the split (VLM + expert + mixed_transform) "
                "architecture. Set use_ema=false in the deploy YAML."
            )

        if stats_dir:
            # delta_mu / delta_sigma match the files used during training so that
            # inference denormalisation is the exact inverse of training normalisation.
            self.action_expert.load_stats(
                cholesky_path=os.path.join(stats_dir, "action_correlation_cholesky.npy"),
                mu_path=os.path.join(stats_dir, "delta_mu.npy"),
                sigma_path=os.path.join(stats_dir, "delta_sigma.npy"),
            )

        self.dataset_stats = {}
        if dataset_stats_path and os.path.exists(dataset_stats_path):
            with open(dataset_stats_path, "r") as f:
                s = json.load(f)
            top_keys = set(s.keys())
            if top_keys and top_keys.issubset({"state", "action", "p01", "p99"}):
                self.dataset_stats = {self.dataset_name: s}
            else:
                self.dataset_stats = s

        self.kv = KVCapture(self.model.model)

        self._apply_mrope_to_k_stack = apply_mrope_to_k_stack
        self._build_action_mrope_position_ids = build_action_mrope_position_ids
        self._compute_action_cos_sin = compute_action_cos_sin

        self.correction_matrix = None
        self.O_indices = None
        self.U_indices = None
        self._precompute_inpainting_matrices()

        print("Qwen Action Expert Behaviour Code loaded successfully!")

    def _fix_patch_embed_if_needed(self, checkpoint_path):
        """Reshape patch_embed.proj.weight when the checkpoint was saved with a
        Linear projection [out, in] but the installed transformers uses Conv3d
        [out, C, T, H, W].  Both layouts have the same number of elements so a
        plain reshape is sufficient.  No-ops when the shapes already match.
        """
        import glob
        try:
            proj = self.model.model.visual.patch_embed.proj
        except AttributeError:
            return
        if not hasattr(proj, "weight"):
            return
        target_shape = proj.weight.shape
        if len(target_shape) <= 2:
            return  # model already uses Linear — nothing to fix

        key = "model.visual.patch_embed.proj.weight"
        for sf_path in sorted(glob.glob(os.path.join(checkpoint_path, "*.safetensors"))):
            try:
                from safetensors.torch import load_file
                tensors = load_file(sf_path, device="cpu")
                if key in tensors:
                    w = tensors[key]
                    if w.shape == target_shape:
                        return  # already the right shape in this shard
                    proj.weight.data.copy_(w.reshape(target_shape).to(self.dtype))
                    print(f"Patched {key}: {list(w.shape)} → {list(target_shape)}")
                    return
            except Exception as e:
                print(f"Warning: could not read {sf_path} for patch_embed fix: {e}")
        print(f"Warning: {key} not found in any safetensors shard — patch_embed may be random")

    def _precompute_inpainting_matrices(self):
        H, D = self.action_expert.chunk_size, self.action_expert.action_dim
        num_O = self.actions_to_keep * D
        O_indices = np.arange(num_O)
        U_indices = np.arange(num_O, H * D)
        self.O_indices = torch.from_numpy(O_indices).to(self.device)
        self.U_indices = torch.from_numpy(U_indices).to(self.device)

        # Prefer the single legacy Cholesky (noise_cholesky). If only the
        # per-embodiment stack is loaded, use embodiment 0 as the single matrix.
        L_tensor = getattr(self.action_expert, "noise_cholesky", None)
        if L_tensor is None:
            stack = getattr(self.action_expert, "noise_cholesky_stack", None)
            if stack is not None and stack.shape[0] > 0:
                L_tensor = stack[0]
        if L_tensor is None:
            return

        L = L_tensor.float().cpu().numpy()
        Sigma = L @ L.T
        Sigma_OO = Sigma[np.ix_(O_indices, O_indices)]
        Sigma_UO = Sigma[np.ix_(U_indices, O_indices)]
        eps = 1e-6 * max(np.mean(np.diag(Sigma_OO)), 1.0)
        Sigma_OO_reg = Sigma_OO + eps * np.eye(len(Sigma_OO))
        self.correction_matrix = torch.from_numpy(
            np.linalg.solve(Sigma_OO_reg, Sigma_UO.T).T
        ).to(self.device, dtype=self.dtype)

    def set_language(self, instruction):
        self.instruction = instruction

    def update_observation_window(self, img_arr, state):
        self.observation_window = {
            "state": state,
            "images": [Image.fromarray(i).convert("RGB") for i in img_arr[:3]],
        }

    def _bin_state(self, s_arr: np.ndarray) -> np.ndarray:
        s = np.asarray(s_arr, dtype=np.float32)
        stats = (
            self.dataset_stats.get(self.dataset_name, {}) if self.dataset_name else {}
        )
        if stats and "state" in stats:
            try:
                p01 = np.array(stats["state"]["p01"], dtype=np.float32)
                p99 = np.array(stats["state"]["p99"], dtype=np.float32)
                if s.shape[-1] == p01.shape[0]:
                    denom = p99 - p01
                    denom[denom == 0] = 1.0
                    s = 2.0 * (s - p01) / denom - 1.0
                    s = np.clip(s, -1.0, 1.0)
            except Exception:
                pass
        if s.max() > 1.0 or s.min() < -1.0:
            if s.max() < 256 and s.min() >= 0:
                return s.astype(int)
            s_min, s_max = s.min(), s.max()
            if s_max > s_min:
                s = 2.0 * (s - s_min) / (s_max - s_min) - 1.0
            else:
                s = np.zeros_like(s)
        s = np.clip(s, -1.0, 1.0)
        s = (s + 1.0) / 2.0
        return np.round(s * 255).astype(int)

    def _ar_generate(self, images, user_text: str, max_new_tokens: int = 20) -> str:
        conversation = [
            {
                "role": "user",
                "content": [{"type": "image"} for _ in images]
                + [{"type": "text", "text": user_text}],
            }
        ]
        text = self.processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[text], images=images, return_tensors="pt").to(
            self.device
        )

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self.dtype):
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        new_ids = out[0, inputs.input_ids.shape[1] :]
        return self.processor.decode(new_ids, skip_special_tokens=True).strip()

    def _capture_kv_with_subtask(
        self, images, instruction: str, subtask_text: str
    ):
        conversation = [
            {
                "role": "user",
                "content": [{"type": "image"} for _ in images]
                + [
                    {
                        "type": "text",
                        "text": f"{instruction} [Robot_subtask]",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": subtask_text}],
            },
        ]
        text = self.processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=False
        )
        inputs = self.processor(text=[text], images=images, return_tensors="pt").to(
            self.device
        )

        if "labels" in inputs:
            inputs.pop("labels")

        self.kv.reset()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self.dtype):
            _ = self.model.model(**inputs)
        return self.kv.stack()

    def _flow_matching_denoise(
        self, mixed_cond, q_current_tensor, cos_act, sin_act, attn_mask
    ):
        action_dim = self.action_expert.action_dim
        chunk_size = self.action_expert.chunk_size

        noise = self.action_expert.generate_noise(
            (1, chunk_size, action_dim), self.device, self.dtype
        )

        # Soft inpainting: constrain the first `actions_to_keep` steps to the
        # carry-over from the previous chunk (stored as absolute actions).
        fixed_z_O = None
        x0_O = None
        if self.last_action_chunk is not None and q_current_tensor is not None:
            # Take the last actions_to_keep steps from the stored chunk.
            prev_overlap = self.last_action_chunk[:, -self.actions_to_keep:, :]  # [1, K, 14]
            # Convert to training space: arm dims use delta (absolute - current_state),
            # gripper dims stay absolute (delta_mask=False → do not subtract state).
            # This mirrors denormalize_actions which adds state only on delta_mask=True dims.
            delta_mask = self.action_expert.delta_mask.to(self.device)  # [14] bool
            deltas_O = prev_overlap - q_current_tensor * delta_mask     # [1, K, 14]
            # Z-score using the same mu/sigma the model was trained with.
            mu_O = self.action_expert.action_mu[: self.actions_to_keep].unsqueeze(0).to(self.dtype)
            sig_O = self.action_expert.action_sigma[: self.actions_to_keep].unsqueeze(0).to(self.dtype)
            x0_O = ((deltas_O - mu_O) / (sig_O + 1e-5)).reshape(1, -1).to(self.dtype)
            fixed_z_O = noise.reshape(1, -1)[:, self.O_indices[: x0_O.shape[1]]].to(self.dtype)

        x_t = noise
        dt = -1.0 / self.num_denoise_steps
        for i in range(self.num_denoise_steps):
            t = torch.ones(1, device=self.device, dtype=self.dtype) * (1.0 + i * dt)
            with torch.amp.autocast("cuda", dtype=self.dtype):
                v_t = self.action_expert(
                    x_t, t, mixed_cond, cos_act, sin_act, attention_mask=attn_mask
                )
            x_t = x_t + dt * v_t

            current_t = 1.0 + (i + 1) * dt
            if (
                fixed_z_O is not None
                and current_t > self.time_threshold_inpaint
                and self.correction_matrix is not None
            ):
                x_flat = x_t.reshape(1, -1)
                target_O = (1.0 - current_t) * x0_O + current_t * fixed_z_O
                delta_O = target_O - x_flat[:, self.O_indices[: x0_O.shape[1]]]
                x_flat[:, self.O_indices[: x0_O.shape[1]]] = target_O
                delta_U = torch.matmul(delta_O, self.correction_matrix.T)
                if torch.max(torch.abs(delta_U)) < 1.0:
                    x_flat[:, self.U_indices] += delta_U
                x_t = x_flat.view(1, chunk_size, action_dim)

        if q_current_tensor is not None:
            q_current_flat = q_current_tensor.squeeze(1)  # [1, 14]
            absolute_actions = self.action_expert.denormalize_actions(x_t, q_current_flat)
            return absolute_actions.float().cpu().numpy()[0]
        else:
            sigma = self.action_expert.action_sigma.unsqueeze(0).to(x_t.dtype)
            mu = self.action_expert.action_mu.unsqueeze(0).to(x_t.dtype)
            return (x_t * (sigma + 1e-5) + mu).float().cpu().numpy()[0]

    def _interpolate_actions(self, actions, target_steps):
        H, D = actions.shape
        if H == target_steps:
            return actions

        x = np.linspace(0, 1, H)
        x_new = np.linspace(0, 1, target_steps)

        f = interp1d(x, actions, axis=0, kind="cubic")
        new_actions = f(x_new).astype(np.float32)

        if self.action_type == "delta":
            scale = H / target_steps
            mask = np.ones(D, dtype=bool)
            if D > 13:
                mask[6] = False
                mask[13] = False
            new_actions[:, mask] *= scale

        return new_actions

    def apply_correction_rules(self, actions):
        corrected_actions = actions.copy()
        if corrected_actions.shape[-1] > 13:
            for i in [6, 13]:
                vals = corrected_actions[:, i]
                corrected_actions[:, i] = np.where(vals > 0.2, 1.0, 0.0)
        return corrected_actions

    def _gripper_high_variation(self, chunk):
        if chunk.shape[0] < 2 or chunk.shape[-1] <= 13:
            return False
        g = chunk[:, [6, 13]]
        return float(np.abs(np.diff(g, axis=0)).max()) > self.gripper_var_threshold

    @torch.no_grad()
    def get_action(self):
        assert self.observation_window is not None, "update observation_window first!"
        self.frame_idx += 1

        images = self.observation_window["images"]
        resized_images = []
        for img in images:
            w, h = img.size
            if max(w, h) > 336:
                img = img.copy()
                img.thumbnail((336, 336), getattr(Image, "Resampling", Image).LANCZOS)
            resized_images.append(img)

        state_data = self.observation_window["state"]
        s_arr = np.array(state_data, dtype=np.float32)

        q_current_tensor = None
        if s_arr.size > 0:
            action_dim = self.action_expert.action_dim
            q_np = s_arr[:action_dim]
            q_current_tensor = (
                torch.from_numpy(q_np).to(self.device, dtype=self.dtype).view(1, 1, -1)
            )

        instruction = str(self.instruction)
        subtask_user_text = f"{instruction} [Robot_subtask]"

        conversation = [
            {
                "role": "user",
                "content": [{"type": "image"} for _ in resized_images]
                + [{"type": "text", "text": subtask_user_text}],
            }
        ]
        text = self.processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text], images=resized_images, return_tensors="pt"
        ).to(self.device)

        # Step 1: Obtain subtask text — either fixed (no generate call) or VLM-generated.
        if self.fixed_subtask is not None:
            subtask_text = self.fixed_subtask
        else:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=self.dtype):
                gen_output = self.model.generate(
                    **inputs,
                    max_new_tokens=100,
                    do_sample=False,
                    use_cache=True,
                    return_dict_in_generate=True,
                )
            new_ids = gen_output.sequences[0, inputs.input_ids.shape[1] :]
            subtask_text = self.processor.decode(new_ids, skip_special_tokens=True).strip()

        self.subtask_log.append(
            {
                "frame_idx": self.frame_idx,
                "prompt": subtask_user_text,
                "subtask": subtask_text,
            }
        )

        # Step 2: Single forward pass on [prompt + subtask_text] with KVCapture to grab
        # the full K/V/cos/sin over the complete sequence including the closing <|im_end|>.
        # generate() with use_cache=True only captures the last token's K/V — not the full
        # prefix. Naive string concat (text + subtask_text) misses the closing <|im_end|>
        # because apply_chat_template with add_generation_prompt=True ends mid-turn.
        full_conversation = [
            {
                "role": "user",
                "content": [{"type": "image"} for _ in resized_images]
                + [{"type": "text", "text": subtask_user_text}],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": subtask_text}],
            },
        ]
        full_text = self.processor.apply_chat_template(
            full_conversation, tokenize=False, add_generation_prompt=False
        )
        full_inputs = self.processor(
            text=[full_text], images=resized_images, return_tensors="pt"
        ).to(self.device)
        self.kv.reset()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self.dtype):
            _ = self.model(**full_inputs)

        K_stack, V_stack = self.kv.stack()

        # Capture VLM MROPE (cos, sin) from the rotary embedding hook.
        cos_vlm, sin_vlm = self.kv.cos_sin()

        # Reproduce Qwen's post-k_norm post-RoPE K stack (Scenario-2 / B1K parity).
        K_stack = self._apply_mrope_to_k_stack(
            K_stack=K_stack,
            k_norms=self.kv.k_norms,
            cos=cos_vlm.to(dtype=K_stack.dtype),
            sin=sin_vlm.to(dtype=K_stack.dtype),
            num_kv_heads=self.action_expert.num_kv_heads,
            head_dim=self.action_expert.head_dim,
        )

        # prefix_len and attn_mask must come from full_inputs (includes subtask text).
        prefix_len = full_inputs["attention_mask"].sum(dim=-1).long()
        action_pids = self._build_action_mrope_position_ids(
            prefix_len=prefix_len,
            chunk_size=self.action_expert.chunk_size,
            batch=1,
            device=self.device,
        )
        cos_act, sin_act = self._compute_action_cos_sin(
            self.kv.rotary_emb, action_pids, ref_tensor=K_stack[0]
        )
        cos_act = cos_act.to(dtype=self.dtype)
        sin_act = sin_act.to(dtype=self.dtype)
        attn_mask = full_inputs["attention_mask"]

        mixed_cond = self.mixed_transform((K_stack, V_stack))

        absolute_actions = self._flow_matching_denoise(
            mixed_cond, q_current_tensor, cos_act, sin_act, attn_mask
        )

        # =========================================================
        # DEBUG BLOCK 2/3 — Log raw chunk to file (removable)
        # Purpose : Writes the full 30-step denormalized action chunk
        #           to _action_chunk_debug.txt BEFORE gripper correction
        #           so you can see what the model actually predicts.
        #   col 6  = left  gripper  (0.0=CLOSED, 1.0=OPEN)
        #   col 13 = right gripper  (0.0=CLOSED, 1.0=OPEN)
        # To remove: delete from this comment down to # DEBUG END
        # =========================================================
        if self.action_log_path is not None:  # DEBUG
            np.set_printoptions(precision=4, suppress=True, linewidth=300)  # DEBUG
            with open(self.action_log_path, "a") as _dbg:  # DEBUG
                _dbg.write(
                    f"\n[frame={self.frame_idx}] chunk shape: {absolute_actions.shape}\n"
                )  # DEBUG
                _dbg.write(
                    f"  L_grip (col 6 ): {absolute_actions[:, 6].tolist()}\n"
                )  # DEBUG
                _dbg.write(
                    f"  R_grip (col 13): {absolute_actions[:, 13].tolist()}\n"
                )  # DEBUG
                _dbg.write(
                    f"  step-0 full action: {absolute_actions[0].tolist()}\n"
                )  # DEBUG
        # DEBUG END — remove from DEBUG BLOCK 2/3 comment above to here

        if self.use_soft_inpainting:
            # Store the full chunk as a tensor so _flow_matching_denoise can
            # extract the trailing overlap for the next call.
            self.last_action_chunk = torch.from_numpy(absolute_actions[np.newaxis]).to(
                self.device, dtype=self.dtype
            )
        else:
            self.last_action_chunk = None

        if self.use_gripper_correction:
            absolute_actions = self.apply_correction_rules(absolute_actions)

        # Action chunking based on soft inpainting status
        execution_chunk = (
            self.actions_to_execute if self.use_soft_inpainting else self.action_step
        )

        if self.use_cubic_spline and execution_chunk > self.execute_in_n_steps:
            chunk_to_execute = absolute_actions[:execution_chunk]
            if self.use_gripper_correction and self._gripper_high_variation(
                chunk_to_execute
            ):
                final_actions = absolute_actions[: self.execute_in_n_steps]
            else:
                final_actions = self._interpolate_actions(
                    chunk_to_execute, self.execute_in_n_steps
                )
        else:
            final_actions = absolute_actions[:execution_chunk]

        return final_actions

    def reset_obsrvationwindows(self):
        self.instruction = None
        self.observation_window = None
        self.frame_idx = 0
        self.last_action_chunk = None
        self.subtask_log = []
        # =========================================================
        # DEBUG BLOCK 3/3 — Episode separator in log file (removable)
        # Purpose : Writes a visual separator line to the chunk log
        #           at the start of each new episode so you can tell
        #           which chunks belong to which episode.
        # To remove: delete from this comment down to # DEBUG END
        # =========================================================
        if self.action_log_path is not None:  # DEBUG
            with open(self.action_log_path, "a") as _dbg:  # DEBUG
                _dbg.write("=" * 60 + " [episode reset] " + "=" * 60 + "\n")  # DEBUG
        # DEBUG END — remove from DEBUG BLOCK 3/3 comment above to here
        print("Successfully reset observation window and instruction.")
