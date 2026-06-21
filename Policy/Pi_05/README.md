# π0.5 (Pi_05) on RoboTwin — Data → Training → Evaluation

End-to-end guide for the π0.5 policy inside **accenture_vla_framework**: set up the
environment, convert RoboTwin data to the format π0.5 trains on, train, and
evaluate in the RoboTwin simulator.

> **Assumes** you have already cloned `accenture_vla_framework` and set up the
> **RoboTwin conda env** as described in the repo's top-level README. This file
> covers only the π0.5 policy (`Policy/Pi_05`) and its connected pipeline.

---

## 0. The pipeline at a glance

```
 raw RoboTwin HDF5
        │   examples/convert_robotwin/   (or examples/convert_your_data/)
        ▼
 LeRobot dataset                         ~/.cache/huggingface/lerobot/<repo_id>/
        │   step2/step3  (norm stats + merge)
        ▼
 norm_stats.json                         Policy/Pi_05/assets/<train_config>/<repo_id>/
        │   scripts/train.py  (finetune.sh)
        ▼
 checkpoint                              Policy/Pi_05/checkpoints/<train_config>/<exp_name>/<step>/
        │   inference/simualation_inference/  (deploy_policy.py + eval.sh)
        ▼
 RoboTwin evaluation                     Policy/Pi_05/eval_results/...
```

**One switch governs the whole loop** — the *lane* (state/action representation),
defined once in [`robotwin_lanes.py`](robotwin_lanes.py):

```python
ACTIVE_LANE = "endpose"   # "joint" (14-dim) | "endpose" (16-dim)
```

Conversion **and** evaluation both read this, so they can never drift apart.
`endpose` matches the existing trained checkpoints; pick the lane *before*
converting data and keep it fixed through training and eval.

---

## 1. Set up the Pi_05 environment

We use `uv` for Python deps (inside the RoboTwin conda env).

```bash
conda activate framework_sim
pip install uv

cd Policy/Pi_05
GIT_LFS_SKIP_SMUDGE=1 uv sync          # creates Policy/Pi_05/.venv
```

### 1.1 If `av`/ffmpeg build fails
Check `ffmpeg -version` (n7.1 is tested). If it's older, build n7.1:

```bash
cd ~ && git clone https://git.ffmpeg.org/ffmpeg.git ffmpeg && cd ffmpeg
git checkout n7.1 && git pull origin n7.1
./configure --prefix="$HOME/ffmpeg-7.1-build" \
  --enable-gpl --enable-nonfree --enable-libx264 --enable-libx265 \
  --enable-libfdk-aac --enable-libmp3lame --enable-libopus \
  --enable-libvpx --enable-libass --enable-libfreetype --enable-shared
make -j$(nproc) && make install
echo 'export PATH="$HOME/ffmpeg-7.1-build/bin:$PATH"' >> ~/.bashrc && source ~/.bashrc
ffmpeg -version                         # should show n7.1
```

### 1.2 curobo — required to EVALUATE in RoboTwin
```bash
cd Policy/Pi_05
conda deactivate
source .venv/bin/activate               # now in the (openpi) uv env
cd ../../envs
git clone https://github.com/NVlabs/curobo.git
cd curobo && pip install -e . --no-build-isolation
cd ../../Policy/Pi_05
```

> The `.venv` created by `uv sync` is the env that runs both training (`uv run`)
> and evaluation. All commands below assume it exists.

---

## 2. Convert your data to LeRobot format

Pick the path that matches your source. **Detailed, tested instructions live in
each sub-folder's README — start there.**

| You have… | Use | Guide |
|---|---|---|
| Raw RoboTwin HDF5 | `examples/convert_robotwin/` | [examples/convert_robotwin/README.md](examples/convert_robotwin/README.md) |
| Any other format (custom HDF5, etc.) | `examples/convert_your_data/` (guided wizard) | [examples/convert_your_data/README.md](examples/convert_your_data/README.md) |
| LIBERO | `examples/pipeline_libero/` | the wizard redirects you here |
| DROID | trained directly from RLDS — no conversion | wizard redirects you |

### RoboTwin quick path
```bash
cd Policy/Pi_05/examples/convert_robotwin
# 1) set the lane in Policy/Pi_05/robotwin_lanes.py (endpose recommended)
# 2) edit TASKS / EPISODES_PER_TASK / VAL_PER_TASK in config.py
bash run_pipeline.sh        # convert all tasks → merge → norm stats → validate
```

### Where converted data lands
- **Per-task + merged datasets:** `~/.cache/huggingface/lerobot/<repo_id>/`
  - per task: `<task>_robotwin/`
  - merged (the one you train on): `all_tasks_robotwin/`
  - each has `data/chunk-000/episode_*.parquet` + `meta/{info,tasks,episodes,episodes_stats}`
- **Normalization stats:** `Policy/Pi_05/assets/<train_config_name>/<repo_id>/norm_stats.json`
  - **must** be present and its `<train_config_name>` **must equal** the training
    config you launch (see §3). Training fails without it.

---

## 3. Training

### 3.1 Choose / edit a training config
Training configs live in [`src/openpi/training/config.py`](src/openpi/training/config.py)
(the `_CONFIGS` list). The RoboTwin entries:

| Config name | What |
|---|---|
| `pi05_multi_task_full` | full fine-tune, multi-task `all_tasks_robotwin` |
| `pi05_multi_task_lora` | LoRA fine-tune, multi-task |

**Common changes** (edit the chosen `TrainConfig(...)`):

| Field | Meaning |
|---|---|
| `data=LeRobotAlohaDataConfig(repo_id=...)` | which LeRobot dataset (e.g. `all_tasks_robotwin`) |
| `name="..."` | **must match** the `assets/<name>/<repo_id>/norm_stats.json` folder |
| `num_train_steps` | total training steps |
| `batch_size` | global batch size (not per-GPU) |
| `fsdp_devices` | >1 sharding across GPUs to save memory |
| `lr_schedule` | warmup / peak / decay |
| `save_interval`, `keep_period` | how often checkpoints save / which are kept |
| `weight_loader` | base checkpoint to fine-tune from (e.g. `pi05_base`) |
| `project_name` | wandb project name |

> **Lane note:** the RoboTwin configs use `adapt_to_pi=False` and
> `use_delta_joint_actions=True` — they work for **both** lanes (14- or 16-dim);
> the only difference is the dataset dim + its norm stats. The model internally
> trains on **deltas** (relative to current state) and converts back to absolute
> at inference — so the converter correctly stores absolute actions and you don't
> handle deltas yourself.

### 3.2 Compute norm stats (if not already done by the conversion pipeline)
`run_pipeline.sh` already writes them. To (re)compute for a config directly:
```bash
cd Policy/Pi_05
uv run scripts/compute_norm_stats.py <train_config_name>
```

### 3.3 Launch training
```bash
cd Policy/Pi_05
# finetune.sh <train_config_name> <exp_name> <gpu_ids>
bash finetune.sh pi05_multi_task_full my_run_001 0
```
- `finetune.sh` runs `uv run scripts/train.py <config> --exp-name=<exp> --resume`.
- `--resume` continues an existing run; for a brand-new run it starts fresh and
  creates the checkpoint dir (resumes automatically if one already exists).
- `<gpu_ids>` sets `CUDA_VISIBLE_DEVICES` (e.g. `0` or `0,1`).

### 3.4 Where checkpoints save
```
Policy/Pi_05/checkpoints/<train_config_name>/<exp_name>/<step>/
    params/                 # model weights
    assets/<repo_id>/       # norm stats copied in (eval reads these)
```
Saved every `save_interval` steps; `keep_period` controls retention.

---

## 4. Weights & Biases (wandb)

Logging is **on by default** (`wandb_enabled=True`).

```bash
cd Policy/Pi_05
uv run wandb login          # paste your API key once (or: export WANDB_API_KEY=...)
```
- The run's project is `TrainConfig.project_name`; the run name is your `<exp_name>`.
- To disable: set `wandb_enabled=False` on the config, or `export WANDB_MODE=disabled`.
- A `wandb_id.txt` is written into the checkpoint dir so `--resume` re-attaches to
  the same run.

---

## 5. Evaluate in RoboTwin

Eval uses the **in-repo** policy directly (no external `pi_model`). RoboTwin
imports `Policy/Pi_05` as the policy module (`policy_name=Pi_05`), and
[`__init__.py`](__init__.py) exposes `get_model / eval / reset_model` from the
lane-driven bridge [`inference/simualation_inference/deploy_policy.py`](inference/simualation_inference/deploy_policy.py).

### 5.1 What you must set
Edit [`inference/simualation_inference/eval.sh`](inference/simualation_inference/eval.sh) — the `EDIT THESE` block:

| Variable | Set to |
|---|---|
| `PYTHON` | an env with **both** RoboTwin `sapien` **and** `openpi` (normally `Policy/Pi_05/.venv/bin/python` after §1) |
| `ROBOTWIN_ROOT` | the RoboTwin harness with `script/eval_policy.py` |
| `CHECKPOINT_ROOT` | base dir holding `<config>/<model>/<step>` (default `Policy/Pi_05/checkpoints`) |
| `train_config_name`, `model_name`, `checkpoint_id` | the run + **step** to evaluate |
| `TASKS` / `TASK_INSTRUCTIONS` | tasks + the instruction string per task |

Also confirm the **lane** in `robotwin_lanes.py` matches the checkpoint
(`endpose` for the 16-dim `pi05_multi_task_full`). Nothing else to change —
state encoding (`endpose`→`ee`, `joint`→`qpos`) follows the lane automatically.

### 5.2 Run it
```bash
cd Policy/Pi_05/inference/simualation_inference
bash eval.sh
```
Results: `Policy/Pi_05/eval_results/<train_config>/<checkpoint_id>/<task>/<run_id>/`.

> The deploy bridge auto-detects the norm-stats asset id from the checkpoint's
> `assets/` folder, feeds camera images as-is (`head→cam_high`,
> `left→cam_left_wrist`, `right→cam_right_wrist`, HWC→CHW, no channel swap), and
> adds the model's predicted delta to the current real state — matching training.

---

## 6. Paths cheat-sheet

| Thing | Location |
|---|---|
| Lane switch (single source of truth) | `Policy/Pi_05/robotwin_lanes.py` |
| Data conversion | `Policy/Pi_05/examples/convert_robotwin/` |
| Converted datasets | `~/.cache/huggingface/lerobot/<repo_id>/` |
| Norm stats | `Policy/Pi_05/assets/<train_config>/<repo_id>/norm_stats.json` |
| Training configs | `Policy/Pi_05/src/openpi/training/config.py` |
| Train entry | `Policy/Pi_05/finetune.sh` → `scripts/train.py` |
| Checkpoints | `Policy/Pi_05/checkpoints/<config>/<exp_name>/<step>/` |
| Eval bridge + launcher | `Policy/Pi_05/inference/simualation_inference/{deploy_policy.py,eval.sh}` |
| Eval results | `Policy/Pi_05/eval_results/` |

---

## 7. Troubleshooting

- **`Norm stats not found`** → the `assets/<train_config_name>/<repo_id>/norm_stats.json`
  is missing or the config `name` ≠ the assets folder. Recompute (§3.2) or fix the name.
- **State/action dim mismatch (14 vs 16)** → dataset, norm stats, lane, and
  checkpoint must agree. Don't mix lanes; rebuild + recompute after switching.
- **Eval import error / can't find openpi or sapien** → `PYTHON` in `eval.sh` must
  be an env with both. The conda `openpi` env lacks `sapien`; `RoboTwin_pi` lacks
  `openpi`; rebuild `Policy/Pi_05/.venv` via `uv sync` and install curobo (§1.2).
- **`uv` uses the wrong env** → `finetune.sh` sets `UV_PROJECT_ENVIRONMENT=.venv`;
  run training from `Policy/Pi_05`.
- **GPU OOM** → lower `batch_size`, raise `fsdp_devices`, or
  `XLA_PYTHON_CLIENT_MEM_FRACTION` (finetune.sh sets 0.9; eval.sh sets 0.4).
