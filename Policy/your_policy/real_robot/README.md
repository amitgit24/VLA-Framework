# real_robot — deploy your policy on a real robot (Pipeline B)

This is the **Pipeline B** half of the template: run your finetuned checkpoint on
real hardware. It deliberately reuses the `get_model()` / `reset_model()` you
implement in [`../Simulation_eval/deploy_policy.py`](../Simulation_eval/deploy_policy.py)
— the same tested model-loading and inference code as simulation eval — so
on-robot behaviour matches what you validated in sim. Only the simulator is
replaced by your hardware.

> Working references (fully implemented):
> [`Policy/BFL_policy_01/inference/real_robot/`](../../BFL_policy_01/inference/real_robot/)
> (in-process model, dual-arm) and
> [`Policy/ABot-Manipulation/deployment/real_robot/`](../../ABot-Manipulation/deployment/real_robot/)
> (client/server, dual-arm). For single-arm, see
> [`Policy/Pi_05/inference/real_robot_inference/`](../../Pi_05/inference/real_robot_inference/).

## Pipeline B in this template

```
 collect/convert LeRobot data   ─▶  finetune your policy      ─▶  deploy on the robot
 (Dataset/ guide; or your own       (your codebase — same as       (this folder:
  converter in ../data_conversion)   Pipeline A training)           deploy_real_robot.py)
```

1. **Data** — collect teleop data per [`Dataset/README.md`](../../../Dataset/README.md)
   (Steps 1–5), or convert your own with the recipe in
   [`../data_conversion/`](../data_conversion/). Same format as Pipeline A training.
2. **Finetune** — train with your own codebase on that data; drop the checkpoint
   under `../checkpoints/` (see the root README's *Where to put your model*).
3. **Deploy** — fill the three hardware functions below and run.

## Fill in your hardware, then run

Open [`deploy_real_robot.py`](deploy_real_robot.py). It has two kinds of `TODO`s:

**The three hardware functions** (same contract as every framework policy):

| Function | Returns |
|---|---|
| `read_cameras()` | `[head_rgb, left_wrist_rgb, right_wrist_rgb]` — each HWC uint8 RGB |
| `read_state()` | `np.float32` shape `(14,)`: `[L_j1..L_j6, L_grip, R_j1..R_j6, R_grip]` |
| `send_action(a)` | apply one 14-dim absolute joint+gripper target |

**Model-API adapters** — the control loop calls `set_language` /
`update_observation_window` / `get_action` on your model, the same calls your
sim-eval `eval()` makes. If you already implemented `deploy_policy.py` for
Pipeline A, adapting these is a copy of that wiring.

```bash
# in your policy's env (whatever get_model() needs)
python deploy_real_robot.py \
    --model_path /abs/path/to/checkpoints/<your_run>/<checkpoint-N> \
    --stats_path /abs/path/to/your/norm_stats \
    --instruction "pick up the block and hand it over"
```

## Notes

- **Absolute actions.** Exactly like sim eval: if you trained on **delta** actions,
  invert the delta and de-normalize *inside the model* before `get_action()`
  returns — `send_action()` must receive executable absolute targets.
- **Match training.** Camera order/channel order, state units, `CONTROL_HZ`
  (≈ training fps), and any horizon/inference knobs must match what you trained
  with — same rules as `../Simulation_eval/GUIDE.md`.
- **Embodiment.** The skeleton is written for the framework's dual-arm 14-dim
  layout. For a different embodiment, change `ACTION_DIM` and the layouts
  consistently with your training data.
- **Safety.** Dry-run the model load and print actions with `send_action()`
  stubbed out before connecting live hardware; keep `MAX_STEPS` and an e-stop in
  `keep_running()`.
