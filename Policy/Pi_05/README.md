# π0.5 (Pi_05) on RoboTwin — Data → Training → Evaluation

End-to-end guide for the π0.5 policy inside **accenture_vla_framework**: 
 - set up the environment for pi_05 (env name: "openpi")
 - Follow the guideline to collect the data and train the model 

- For testinig the model on Robotwin benchmark , first convert RoboTwin dataset (HDF5 format) to the lerobot data format used by the π0.5, then train it on RoboTwin data and finally evaluate it in the RoboTwin simulator.

> **Assumes** you have already cloned `accenture_vla_framework` and set up the
> **RoboTwin conda env** as described in the repo's top-level README. This file
> covers only the π0.5 policy (`Policy/Pi_05`) and its connected pipeline.

# 1. Set up the Pi_05 environment

We use `uv` for Python deps. `uv` builds its own virtualenv at `Policy/Pi_05/.venv`
using the interpreter pinned in [`.python-version`](.python-version) (3.11) and the
exact locked versions in [`uv.lock`](uv.lock) — so a fresh **clone → `uv sync`**
reproduces the same environment on any machine. This `.venv` is the single env that
runs data conversion, training, and evaluation.

```bash
# one-time: install uv (https://docs.astral.sh/uv/). Any of:
pip install uv            # or: curl -LsSf https://astral.sh/uv/install.sh | sh

cd Policy/Pi_05
GIT_LFS_SKIP_SMUDGE=1 uv sync          # creates Policy/Pi_05/.venv from uv.lock

# sanity check the env
.venv/bin/python -c "import openpi, jax; print('ok', jax.__version__, jax.devices())"
```

- **NOTE: `GIT_LFS_SKIP_SMUDGE=1` is needed to pull LeRobot as a dependency.**
- You do **not** need a separate conda env for data conversion or training — `.venv`
  has everything (including `sapien` for RoboTwin sim). The only extra step for
  **RoboTwin evaluation** is building `curobo` into this same `.venv` (see §1.2).
- Run pipeline scripts with `.venv/bin/python` (the `run_pipeline.sh` / `finetune.sh`
  / `eval.sh` wrappers already do this for you). To use a different env instead,
  export `PY=python` before the conversion scripts.

> **RoboTwin evaluation note:** the same `.venv` from `uv sync` already includes
> `sapien` and the openpi deps, so you do **not** need a separate `framework_sim`
> conda env for eval. You only need to (a) build `curobo` into `.venv` (§1.2) and
> (b) have the `RoboTwin_Evaluation` harness available. If you hit a system-level
> simulator dependency, see `RoboTwin_Evaluation/README.md`.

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

### 1.2 curobo — required only to EVALUATE in RoboTwin
`curobo` is a git package (not on PyPI), so it is not in `uv.lock`. Install it into
the `.venv` created by `uv sync`:
```bash
cd Policy/Pi_05
source .venv/bin/activate               # activate the uv env
cd ../../envs
git clone https://github.com/NVlabs/curobo.git
cd curobo && pip install -e . --no-build-isolation
cd ../../Policy/Pi_05
```

> The `.venv` created by `uv sync` is the single env that runs data conversion,
> training (`uv run`), and evaluation. All commands below assume it exists.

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

> **Raw data & instructions:** the raw RoboTwin data this pipeline reads lives in
> `Dataset/raw_data/` — see [Dataset/raw_data/README.md](../../Dataset/raw_data/README.md)
> for its layout. That same raw data is also used by `Policy/BFL_policy_01`. Each task's
> `instruction.json` there holds **custom-curated instructions** (not RoboTwin's
> auto-generated ones) written for BFL_policy_01/Pi_05 — see
> `Dataset/raw_data/task_instruction_map.txt` for the full per-task/episode mapping.
> If you instead download raw data directly from the
> [RoboTwin2.0 HF repo](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/main/dataset),
> its instruction format differs: a per-task `instructions/` folder with ~100
> `episode{i}.json` files (`{"seen": [...], "unseen": [...]}`), not 1:1 with episodes.
> `load_instruction()` in `step1_convert_to_lerobot.py` already handles this — it uses
> the exact per-episode file when present, otherwise **randomly assigns** one of the
> available instruction files (and a random string from its `"seen"` list) to that
> episode, seeded by `(task, episode)` for reproducibility.

## Where converted data lands
- **Per-task + merged datasets:** `~/.cache/huggingface/lerobot/<repo_id>/`
  - per task: `<task>_robotwin/`
  - merged (the one you train on): `all_tasks_robotwin/`
  - each has `data/chunk-000/episode_*.parquet` + `meta/{info,tasks,episodes,episodes_stats}`
- **Normalization stats:** `Policy/Pi_05/assets/<train_config_name>/<repo_id>/norm_stats.json`
  - **must** be present and its `<train_config_name>` **must equal** the training
    config you launch (see §3). Training fails without it.

---

## 2.5 What the converted LeRobot data looks like

The converter writes a **LeRobot v2.x** dataset. You never hand-build this — the
pipeline produces it — but it helps to know the layout, how `repo_id` is chosen,
and what the stats file holds.

### Dataset layout (per `repo_id`)
```
~/.cache/huggingface/lerobot/<repo_id>/
├── data/
│   └── chunk-000/
│       ├── episode_000000.parquet      # one row per timestep
│       ├── episode_000001.parquet
│       └── ...
└── meta/
    ├── info.json            # schema, fps, robot_type, totals, splits, feature shapes
    ├── tasks.jsonl          # task_index → language instruction
    ├── episodes.jsonl       # per-episode: index, length, tasks
    └── episodes_stats.jsonl # per-episode min/max/mean/std
```
(`videos/` also appears if a dataset is built in video mode; this pipeline uses
**image mode**, so frames are stored inline in the parquet.)

### What's in each parquet row (one timestep)
| Column | Type | Meaning |
|---|---|---|
| `observation.state` | float32 `[D]` | proprioceptive state (D = 14 joint / 16 endpose, per the active lane) |
| `action` | float32 `[D]` | action target (same width as state) |
| `observation.images.cam_high` | image | head camera frame `(3,H,W)` |
| `observation.images.cam_left_wrist` | image | left camera frame |
| `observation.images.cam_right_wrist` | image | right camera frame |
| `task` (→ `task_index`) | int/str | language instruction (looked up in `tasks.jsonl`) |
| `timestamp`, `frame_index`, `episode_index`, `index` | — | bookkeeping added by LeRobot |

`meta/info.json` records `fps`, `robot_type`, `total_episodes/frames/tasks`, the
`features` shapes, and the **train/val `splits`** (e.g. `"train": "0:450"`).

### How `repo_id` is named
Set in [`examples/convert_robotwin/config.py`](examples/convert_robotwin/config.py):
- **Per-task** datasets: the second element of each `TASKS` entry — convention
  `"<task>_robotwin"` (e.g. `handover_block_robotwin`).
- **Merged** multi-task dataset: `MERGED_REPO_ID` (default `all_tasks_robotwin`) —
  this is the one you train on.
- The `repo_id` you train on **must match** `repo_id` in the training config (§3.1),
  and the norm-stats folder name (so stats are found).

### What the stats file contains
`assets/<train_config_name>/<repo_id>/norm_stats.json` holds per-dimension
normalization statistics for **state** and **action** (images are not normalized
this way):
```json
{
  "norm_stats": {
    "state":   { "mean": [...D], "std": [...D], "q01": [...D], "q99": [...D] },
    "actions": { "mean": [...D], "std": [...D], "q01": [...D], "q99": [...D] }
  }
}
```
- `mean`/`std` → standard normalization; `q01`/`q99` → 1st/99th percentiles for
  quantile normalization (π0.5 uses quantile norm). The model normalizes inputs
  with these and un-normalizes its outputs back to the real action space.
- Length of each array = the state/action dim `D`. **It must match the dataset's
  `D`** — recompute (step2/step3) whenever you change the lane or dataset; stale
  or wrong-dim stats produce silently wrong actions.

---

## 2.6 Single-arm pipeline (6-DoF arm + 1 gripper = 7-dim) — full walkthrough

The RoboTwin lanes and the `pi05_multi_task_*` configs are **dual-arm** (14/16-dim,
`cam_high` + two wrist cams). **Do not train single-arm data on them** — the ALOHA
transforms assume two arms, so a 7-dim dataset gets silently mangled. Instead use
the single-arm building blocks added for exactly this case:

| Piece | Where | Analogue of |
|---|---|---|
| `SingleArmInputs` / `SingleArmOutputs` (7-dim, base + optional wrist cam) | [`src/openpi/policies/single_arm_policy.py`](src/openpi/policies/single_arm_policy.py) | `AlohaInputs/Outputs` |
| `LeRobotSingleArmDataConfig` (joint action space, no delta) | [`src/openpi/training/config.py`](src/openpi/training/config.py) | `LeRobotAlohaDataConfig` |
| `pi05_single_arm_full` / `pi05_single_arm_lora` train configs | `src/openpi/training/config.py` (`_CONFIGS`) | `pi05_multi_task_full/lora` |
| example converter config | [`examples/convert_your_data/single_arm_config.example.json`](examples/convert_your_data/single_arm_config.example.json) | — |

**Your state/action layout (7-dim):** `[j1 j2 j3 j4 j5 j6, gripper]`. Single-arm uses
the **joint action space**: both state and action are **pure (absolute) joint angles
+ gripper — no delta**. pi05 supports two action spaces — *endpose state → delta-endpose
action* and *joint state → pure-joint action*; single-arm data uses the joint one. Store
absolute joint values in both `observation.state` and `action`.

### Case A — your data is ALREADY in LeRobot v2.x format
1. Put it where LeRobot looks: `~/.cache/huggingface/lerobot/my_single_arm/`
   (must have `data/chunk-000/*.parquet` + `meta/{info,tasks,episodes,episodes_stats}`).
   Confirm `observation.state` and `action` are width **7**, and note your camera
   column names (single-arm convention: `observation.images.cam_high`, `.cam_wrist`).
2. In [`src/openpi/training/config.py`](src/openpi/training/config.py) open
   `pi05_single_arm_full` and set:
   - `repo_id="my_single_arm"` (match the folder above),
   - the **RepackTransform** `images` map so `"base"`/`"wrist"` point at YOUR camera
     columns (delete the `"wrist"` line if you have no wrist camera).
3. Compute norm stats (writes `assets/pi05_single_arm_full/my_single_arm/norm_stats.json`):
   ```bash
   cd Policy/Pi_05
   .venv/bin/python scripts/compute_norm_stats.py pi05_single_arm_full
   ```
4. Train — see §3.3 (`bash finetune.sh pi05_single_arm_full my_run_001 0`).

### Case B — your data is NOT in LeRobot format (e.g. custom HDF5)
1. Copy the example and edit it for your files:
   ```bash
   cd Policy/Pi_05/examples/convert_your_data
   cp single_arm_config.example.json my_dataset_config.json
   # edit: data_root, state_keys/action_keys (or action_convention="next_frame"),
   #       camera source_key→lerobot_name, instruction, tasks/repo_id, fps, motors.
   ```
   Keep `lerobot_name: "cam_high"` / `"cam_wrist"` so they match the config's
   default repack (or change both sides to agree). Keep `state_dim/action_dim = 7`
   and `norm_stats_config_name = "pi05_single_arm_full"`.
2. Run the converter (uses the `.venv`; produces the LeRobot dataset **and** norm stats):
   ```bash
   bash run_pipeline.sh my_dataset_config.json
   ```
   Sanity-probe first without a full run: `python 0_setup_wizard.py` prints detected
   `state`/`action`/image shapes for your first episode.
3. Set `repo_id` in `pi05_single_arm_full` to the repo you created (`my_single_arm`).
4. Train — §3.3.

> **No wrist camera?** Delete the `"wrist"` line from the config's RepackTransform;
> `SingleArmInputs` pads + masks that slot automatically.
> **Different action width** (e.g. a 6-joint arm + gripper = 6-dim)? Set `state_dim`/
> `action_dim` and `SingleArmOutputs.action_dim` to match. (Joint action space stays
> pure/absolute — no delta mask to adjust.)

### Evaluating a single-arm policy
§5's `eval.sh` is the **RoboTwin dual-arm simulator** — it does **not** apply to a
real single-arm robot. To deploy your checkpoint, load it and call `policy.infer(obs)`
from your own robot runtime (feed `base`/`wrist` images + the 7-dim `state`; apply the
returned 7-dim action). See [`examples/simple_client/`](examples/simple_client/) and
[`src/openpi/policies/policy.py`](src/openpi/policies/policy.py) for the serving API.

---

## 3. Training

### 3.1 Choose / edit a training config
Training configs live in [`src/openpi/training/config.py`](src/openpi/training/config.py)
(the `_CONFIGS` list). The RoboTwin entries:

| Config name | What |
|---|---|
| `pi05_multi_task_full` | full fine-tune, multi-task `all_tasks_robotwin` (**dual-arm**) |
| `pi05_multi_task_lora` | LoRA fine-tune, multi-task (**dual-arm**) |
| `pi05_single_arm_full` | full fine-tune, **single-arm 7-dim** (your own robot — see §2.6) |
| `pi05_single_arm_lora` | LoRA fine-tune, **single-arm 7-dim** |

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
- **Eval import error / can't find openpi or sapien** → `PYTHON` in `eval.sh` must point
  at an env that has **both** openpi and sapien. `Policy/Pi_05/.venv` (built by `uv sync`)
  includes both; also install curobo into it (§1.2).
- **`uv` uses the wrong env** → `finetune.sh` sets `UV_PROJECT_ENVIRONMENT=.venv`;
  run training from `Policy/Pi_05`.
- **GPU OOM** → lower `batch_size`, raise `fsdp_devices`, or
  `XLA_PYTHON_CLIENT_MEM_FRACTION` (finetune.sh sets 0.9; eval.sh sets 0.4).










