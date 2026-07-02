# pi05 — real-robot inference (Pipeline B, single-arm)

Deploy a finetuned **single-arm** pi05 checkpoint (7-dim: 6 joints + 1 gripper)
on a **real robot**. The RoboTwin `eval.sh` is the dual-arm *simulator* and does
not apply to a real single-arm robot — this is the real-hardware path.

It loads the policy exactly like the rest of the framework
(`create_trained_policy` → `policy.infer(obs)`), so it matches your trained
checkpoint's transforms and norm stats automatically.

## What you need

- A finetuned single-arm checkpoint step dir, e.g.
  `checkpoints/pi05_single_arm_full/my_run_001/20000/` (contains `model.safetensors`
  and `assets/<repo_id>/norm_stats.json`). See Pi_05 README §2.6 for training it.
- The Pi_05 uv env: `cd Policy/Pi_05 && GIT_LFS_SKIP_SMUDGE=1 uv sync`.

## Fill in your hardware, then run

Open [`deploy_real_robot.py`](deploy_real_robot.py) and implement the three `TODO`
functions:

| Function | Returns |
|---|---|
| `read_cameras()` | `{"base": rgb, "wrist": rgb}` — HWC uint8 RGB (`"wrist"` optional) |
| `read_state()` | `np.float32` shape `(7,)`: `[j1..j6, gripper]` (absolute joint values) |
| `send_action(a)` | apply one 7-dim absolute joint+gripper target |

```bash
cd Policy/Pi_05
.venv/bin/python inference/real_robot_inference/deploy_real_robot.py \
  --train-config pi05_single_arm_full \
  --checkpoint checkpoints/pi05_single_arm_full/my_run_001/20000 \
  --instruction "pick up the bottle and keep it upright"
```

- No wrist camera? Return only `{"base": rgb}` and make sure the config's
  RepackTransform has the `"wrist"` line removed (Pi_05 README §2.6).
- Different action width (e.g. a 5-joint arm + gripper = 6-dim)? Set `ACTION_DIM`
  here and `state_dim`/`action_dim`/`SingleArmOutputs.action_dim` in the config.
- `EXECUTE_N` controls how many actions from each predicted chunk are executed
  before re-inferring (open-loop chunking).
