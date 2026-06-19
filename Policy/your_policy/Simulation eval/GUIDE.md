# Simulation eval — wire your policy into the RoboTwin evaluator

This connects your trained model to the RoboTwin simulator so it runs episodes and
reports success rate + videos. The evaluator is `RoboTwin_Evaluation/script/eval_policy.py`;
you provide a small **deploy module** implementing four functions, a **YAML** of config,
and a **shell launcher**.

> Working reference: `Policy/BFL_policy_01/inference/Simulation_eval/Qwen_action_expert_behaviour_code/`
> (`eval code/deploy_policy_behaviour_code.py` + `eval script/{*.yml,*.sh}`). Mirror it.

---

## How the evaluator finds your code

`eval_policy.py` does, in effect:

```python
policy_model = importlib.import_module(policy_name)   # policy_name = your deploy module's filename
get_model   = policy_model.get_model
eval        = policy_model.eval
reset_model = policy_model.reset_model
```

So:
- `policy_name` is the **module name** (e.g. `deploy_policy`), *not* a path.
- The **directory containing your deploy module must be on `PYTHONPATH`** when eval runs.
  (This folder is named `Simulation eval` — note the space; it is not importable as a
  package, so you put it on `PYTHONPATH` and import the file by name. `eval.sh` does this.)
- Eval must be launched **from the `RoboTwin_Evaluation/` repo root** so it can import the
  task environments (`envs.<task_name>`).

## The contract — four functions in `deploy_policy.py`

| Function | Called | Must do |
|---|---|---|
| `get_model(usr_args)` | once at startup | build + return your model from YAML/CLI args (`usr_args` dict) |
| `encode_obs(observation)` | every step | turn a RoboTwin `observation` into your model's input |
| `eval(TASK_ENV, model, observation)` | every control cycle | get actions, step the sim via `TASK_ENV.take_action(...)` |
| `reset_model(model)` | start of each episode | clear observation window / caches |

### The `observation` dict (from the simulator)

```python
observation["observation"]["head_camera"]["rgb"]    # (H, W, 3) decoded array (also left/right/front)
observation["joint_action"]["vector"]               # (14,) [L_arm(6) L_grip(1) R_arm(6) R_grip(1)]
```
This mirrors the raw-data schema (see `../data_conversion/README.md`), so the
preprocessing you wrote for conversion should largely transfer to `encode_obs`.

### Stepping the simulator (`eval`)

Get a chunk of actions from your model and execute each via the control mode your action
format matches:

```python
TASK_ENV.take_action(action, action_type='qpos')      # joint targets [L_arm L_grip R_arm R_grip]
# TASK_ENV.take_action(action, action_type='ee')       # endpose: xyz+quat + gripper, per arm
# TASK_ENV.take_action(action, action_type='delta_ee')  # delta endpose + gripper
```

**Critical:** the sim executes **absolute `qpos`**. If you trained on **delta** actions,
**invert the delta** (and de-normalize with your saved stats) inside the model/`eval`
before `take_action`. Channel order of images fed here must match training (use the
`swap_rb_channels` flag if your converter wrote a different order — see `deploy_policy.yml`).

## Step by step

1. **Implement** `deploy_policy.py` — fill the four `[TODO]`s with your model loading,
   obs encoding, action decoding (incl. delta→absolute + de-norm), and reset.
2. **Configure** `deploy_policy.yml` — set `model_path`, `stats_path`, and any inference
   params your `get_model` reads. Keep the basic keys (`policy_name`, `task_name`, …).
3. **Launch** with `eval.sh`:
   ```bash
   bash "eval.sh" <model_path> [task_name] [ckpt_label] [gpu_id]
   ```
   It resolves the repo root name-agnostically, puts this dir on `PYTHONPATH`, `cd`s into
   `RoboTwin_Evaluation/`, and calls `eval_policy.py` with `--config deploy_policy.yml`
   plus `--overrides`. Set `test_num` (episodes) and `seed` in the script.

## Output

Results are written under `eval_result_dir` (set in `eval.sh`) as
`eval_results/<task_name>/<task_config>/<timestamp>/`. See
[`eval_results/README.md`](eval_results/README.md) for the exact contents (success rate,
per-episode table, episode videos, eval info).
