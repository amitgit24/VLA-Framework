# BFL_policy_01 — real-robot inference (Pipeline B)

Deploy a finetuned BFL_policy_01 checkpoint on a **real dual-arm robot**. This is
the real-hardware counterpart of the RoboTwin simulation eval — it reuses the same
tested model class (`QwenActionExpertBehaviourCode`), so behaviour matches the sim
path; only the simulator is swapped for your robot.

> **Dual-arm only (14-dim).** BFL_policy_01 uses a 14-dim dual-arm action space
> (6 joints + 1 gripper per arm) and has no single-arm path. For a single-arm robot,
> use pi05's single-arm runner at [`Policy/Pi_05/inference/real_robot_inference/`](../../../Pi_05/inference/real_robot_inference/).

## What you need

- A finetuned checkpoint dir containing `model.safetensors`, `action_expert.pth`,
  `mixed_transform.pth` (from action or full/KI training).
- The dataset's `norm_stats_delta/` dir (`action_correlation_cholesky.npy`,
  `delta_mu.npy`, `delta_sigma.npy`) and its `dataset_stats.json` — produced by
  `data_conversion/` (step2). These must be the stats for the data you trained on.
- The `qwen3vl` conda env (the same one you trained in).

## Fill in your hardware, then run

Open [`deploy_real_robot.py`](deploy_real_robot.py) and implement the three `TODO`
functions for your rig:

| Function | Returns |
|---|---|
| `read_cameras()` | `[head_rgb, left_wrist_rgb, right_wrist_rgb]` — each HWC uint8 RGB |
| `read_state()` | `np.float32` shape `(14,)`: `[L_j1..L_j6, L_grip, R_j1..R_j6, R_grip]` |
| `send_action(a)` | apply one 14-dim absolute joint+gripper target |

```bash
conda activate qwen3vl
cd Policy/BFL_policy_01/inference/real_robot
python deploy_real_robot.py \
  --checkpoint /abs/path/to/checkpoints/qwen_action_expert_frozen_vlm/checkpoint-XXXXX \
  --stats-dir  /abs/path/to/<dataset>/norm_stats_delta \
  --instruction "pick up the block and hand it over"
```

Keep `attn_layer` and `action_horizon` (in the `INFER_KWARGS` block at the top of
the script) identical to what you trained with. The behavioural toggles
(`use_soft_inpainting`, `use_gripper_correction`, `use_cubic_spline`) mirror
`deploy_policy_behaviour_code.yml` and are safe to experiment with.
