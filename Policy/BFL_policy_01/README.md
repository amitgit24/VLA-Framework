# QWEN Action Expert — Qwen3-VL-2B for Robotic Manipulation

A Vision-Language-Action stack built on **Qwen3-VL-2B-Instruct** plus a flow-matching
**Action Expert**. It supports three training paths and simulation evaluation on RoboTwin.

> Conda envs: **`qwen3vl`** for all training, **`framework_sim`** for evaluation.

---

## The three training types

| # | Training | What trains | Base weights | Purpose |
|---|----------|-------------|--------------|---------|
| 1 | **QWEN pretraining** | the full Qwen3-VL VLM (vision + language) | raw `Qwen3-VL-2B-Instruct` | Teach the VLM robot grounding, subtask language, and **discretized actions as FAST tokens** (DCT→BPE, `<bin_*>`) on a big mixed dataset. Produces the shared base checkpoint (**checkpoint-30000**). |
| 2 | **Action training** (frozen VLM) | only the **Action Expert** (VLM **frozen**) | checkpoint-30000 | Train the flow-matching action head on top of the frozen VLM. Fast, isolates action learning. |
| 3 | **Full training** (Knowledge Insulation / KI) | **VLM + Action Expert jointly** | checkpoint-30000 | Joint fine-tune with KI: action gradients are insulated from the VLM backbone so language/vision aren't degraded while the expert learns. |

All three read hyperparameters from a config in `src/configs/` and overrides from a file in `env/`.

**Data each mode trains on:**
- **Pretraining** — the `QWEN_PRETRAIN_DATA` mixture (`Dataset_Subtask/`, `Dataset_Action/`, `Dataset_web/`); see §1.
- **Action training** — a **single** dataset type, the robot **subtask** data at `QWEN_ACTION_DATA/Dataset_Robotwin_Subtask` (CE on subtask text + flow-matching on actions). No streams / children / web.
- **Full / KI training** — **two streams**: a **subtask** stream (robot subtask text + actions → CE + FM) and a **web** stream (image/text → CE only). See [KI dataset mix](#ki-dataset-mix--streams-children--weights) for layout and weights.

---

## Machine setup — `paths.env` (do this first, every fresh clone)

All scripts read machine-specific paths from environment variables (resolved in `paths.py`).
They are **not** committed (only `paths.env.example` is), so on a new clone you **must create and
source `paths.env` before launching anything**:

```bash
cd Policy/BFL_policy_01
cp paths.env.example paths.env     # 1) create your machine's path file
nano paths.env                     # 2) fill in the values below
source paths.env                   # 3) load them (re-run in every new shell)
```

What to put in `paths.env` and why:

| Variable | What to set it to | Purpose / used by |
|---|---|---|
| `QWEN_BASE_MODEL` | dir of raw **Qwen3-VL-2B-Instruct** weights (real `model.safetensors` ≈4.25 GB, **not** a git-LFS pointer) | base model for **pretraining** (mode 1) |
| `QWEN_PRETRAIN_DATA` | pretraining dataset root (contains `Dataset_Subtask/`, `Dataset_Action/`, `Dataset_web/`) | data for **pretraining** (mode 1) |
| `QWEN_ACTION_DATA` | folder containing the embodiment dataset(s), e.g. holds `Dataset_Robotwin_Subtask/` | data for **action** + **full/KI** training (modes 2–3) |
| `QWEN_OUTPUT_DIR` | where checkpoints are written (optional — defaults to `<repo>/checkpoints`) | all modes |

> **If you skip this**, `model_path`/`data_path` resolve to empty strings and training crashes
> with `Unrecognized processing class … Can't instantiate a processor`. After `source paths.env`,
> the launcher banner should show **non-empty** `model :` and `data :` lines — if they're blank,
> `paths.env` wasn't created/sourced (or a variable is empty).

---

## 1. QWEN pretraining (the base model)

- **Launch:** `scripts/launch_qwen_pretraining.sh` → `scripts/run_qwen_pretraining.py`
- **Config / overrides:** `src/configs/qwen_pretraining_config.py`, `env/qwen_pretrain.env`
- **Base model:** `QWEN_BASE_MODEL` (raw `Qwen3-VL-2B-Instruct`)
- **Objective:** supervised next-token prediction (CE) over the mixture — subtask text,
  VQA answers, and **discretized robot actions encoded as FAST tokens** (`<bin_0..4095>`,
  DCT→BPE via `src/tokenizer/` `UniversalActionProcessor`). No action expert / flow-matching
  at this stage — that's modes 2–3.
- **Dataset (weighted mixture):** root = `QWEN_PRETRAIN_DATA`, with three sub-roots
  stored under `Dataset/converted_data/Project_data/Pre-Training_dataset/`:
  - `Dataset_Subtask/` (robot episodes w/ subtask language; e.g. RoboTwin, Cobot, Split-Aloha)
  - `Dataset_Action/` (raw action trajectories; e.g. Droid, Bridge)
  - `Dataset_web/` (web VQA for vision grounding)
- **Key params** (`env/qwen_pretrain.env`): max_steps 30000, lr 2e-5, batch 8 × grad-accum 16, bf16, flash-attn.
- **Output checkpoint dir:** `checkpoints/QWEN_pretraining_checkpoint/`

### Base checkpoint location (checkpoint-30000)
```
Policy/BFL_policy_01/checkpoints/QWEN_pretraining_checkpoint/checkpoint-30000
```
This is the base for **both** action training and full training (`model_path` default in
their configs points here).

### Run pretraining — step by step

**A) From scratch (from the base model)**
```bash
conda activate qwen3vl
cd Policy/BFL_policy_01

# 1) machine paths (one-time). QWEN_BASE_MODEL = raw Qwen3-VL-2B-Instruct weights dir;
#    QWEN_PRETRAIN_DATA = Pre-Training_dataset (Dataset_Subtask/ Dataset_Action/ Dataset_web/).
cp paths.env.example paths.env        # then fill in the values
source paths.env

# 2) (optional) tweak env/qwen_pretrain.env  (QP_max_steps, QP_batch_size, QP_learning_rate, …)

# 3) launch (config: qwen_pretrain — model_path defaults to QWEN_BASE_MODEL)
bash scripts/launch_qwen_pretraining.sh
#    options:
NUM_GPUS=1 bash scripts/launch_qwen_pretraining.sh
bash scripts/launch_qwen_pretraining.sh --override max_steps=30000 batch_size=8
```
Checkpoints are written every `QP_save_steps` (default 1000) to
`checkpoints/QWEN_pretraining_checkpoint/checkpoint-XXXXX`. Training the default
`max_steps=30000` produces **checkpoint-30000**.

> The base weights must be a real `model.safetensors` (≈4.25 GB) — not a git-LFS pointer.

**B) Resume from checkpoint-30000**

Use the `qwen_pretrain_resume` config and point `resume_from_checkpoint` at the step.
To actually keep training you must also raise `max_steps` above 30000 (otherwise it's
already complete):
```bash
CONFIG_NAME=qwen_pretrain_resume bash scripts/launch_qwen_pretraining.sh \
  --override resume_from_checkpoint=$QWEN_OUTPUT_DIR/QWEN_pretraining_checkpoint/checkpoint-30000 \
            max_steps=60000
```
(or edit `resume_from_checkpoint` in `src/configs/qwen_pretraining_config.py` —
replace `checkpoint-REPLACE_WITH_STEP` with `checkpoint-30000`). Training continues from
step 30000 and keeps saving into the same `QWEN_pretraining_checkpoint/` dir.

---

## 2. The Action Expert

A flow-matching action head trained on 30-step action chunks (14-dim dual-arm).

| Param | Value | Where |
|---|---|---|
| `num_expert_layers` | 28 | `env/action_training.env`, `env/full_training.env` |
| `action_dim` | 14 | full_training.env |
| `chunk_size` (action horizon) | 30 | configs |
| `action_loss_weight` | 1.0 (action) / 10.0 (KI) | env files |
| flow-matching time sampler | Beta(1.5, 1.0) | action config |
| correlated noise | `action_correlation_cholesky.npy` (per-emb in KI), or Gaussian (`use_gaussian_noise`) | `norm_stats_delta/` |
| delta convention | arm = delta from state, gripper = absolute (`DELTA_MASK`) | data + loader |

Stats it needs at train time (from the dataset's `norm_stats_delta/`): `delta_mu`,
`delta_sigma`, `action_correlation_cholesky` (and `dataset_stats.json` for state norm).

---

## 3. Data conversion pipeline

Raw datasets are converted to the LeRobot v2.x format the trainers consume.

```
data_conversion/
├── robotwin_data_lerobot/   # RoboTwin HDF5 → LeRobot (+ per-timestep subtask, mp4, stats, cholesky)
└── your_data_lerobot/       # GENERIC template — convert ANY dataset; edit config.py + step1 only
```

- Output goes to `Dataset/converted_data/Training_data/<MERGED_REPO_ID>/`.
- Run conversion in the **`openpi`** conda env (LeRobot v2.x). See each folder's `README.md`.
- Each produces: `data/` (parquet incl. `subtask_annotation` column), `videos/` (h264, RGB),
  `meta/` (`tasks.jsonl` = instructions, `episodes.jsonl`), `dataset_stats.json`,
  and `norm_stats_delta/` (delta stats + Cholesky).

---

## Dataset format (LeRobot v2.x) — used by both action & full/KI training

Both action training and KI training read this **same** per-embodiment LeRobot dataset
(produced by `data_conversion/`). One embodiment = one folder (e.g. `Dataset_Robotwin_Subtask/`):

```
<embodiment>/
├── data/chunk-000/episode_XXXXXX.parquet        # one parquet per episode
├── videos/chunk-000/observation.images.<cam>/episode_XXXXXX.mp4   # one mp4 per (cam, episode)
├── meta/
│   ├── info.json            # schema / fps / video_path template / splits
│   ├── tasks.jsonl          # {"task_index": i, "task": "<instruction>"}  (unique instructions)
│   ├── episodes.jsonl       # {"episode_index": e, "tasks": [...], "length": T}
│   └── episodes_stats.jsonl # per-episode min/max/mean/std
├── dataset_stats.json       # { "<embodiment>": { "state": {p01,p99,min,max,mean,std}, "action": {…} } }
└── norm_stats_delta/
    ├── delta_mu.npy / delta_sigma.npy            # (chunk_size, D) = (30, 14)
    ├── action_mu.npy / action_sigma.npy          # == delta_* (inference denorm)
    └── action_correlation_cholesky.npy           # (chunk_size·D, chunk_size·D) = (420, 420)
```

**Per-frame parquet columns** (one row per timestep):

| Column | Type | Meaning |
|---|---|---|
| `observation.state` | `list<float32>` (D=14) | proprioceptive state `q_t` |
| `action` | `list<float32>` (D=14) | action — **same value as `observation.state`** per frame (`same_frame`) |
| `task_index` | `int64` | → instruction text via `meta/tasks.jsonl` (no flat instruction column) |
| `subtask_annotation` | `string` | per-timestep subtask text (the assistant target) |
| `episode_index`, `frame_index`, `index`, `timestamp` | `int64`/`float32` | indexing |

**Conventions**
- **14-dim dual-arm**: 6 left-arm joints + 1 left gripper + 6 right-arm joints + 1 right gripper.
- **`action == observation.state`** each frame (both hold absolute `q_t`); the loader builds the
  flow-matching target itself: arm dims `action[t+1+i] − state[t]` (delta), gripper dims absolute,
  then z-scored by `norm_stats_delta/{delta_mu,delta_sigma}`.
- **Videos**: h264, **true RGB** (no R↔B swap needed), 3 cameras → `cam_high`, `cam_left_wrist`,
  `cam_right_wrist`.
- **chunk_size = 30** (action horizon); must match `action_horizon` at eval and the stats shapes.

**How each trainer points at it**
- **Action training**: `data_path = $QWEN_ACTION_DATA/Dataset_Robotwin_Subtask` (a single dataset).
- **Full / KI training**: `subtask_data_root = $QWEN_ACTION_DATA` and the embodiment folder is a
  *child* (see [KI dataset mix](#ki-dataset-mix--streams-children--weights)); the per-embodiment
  `action_correlation_cholesky.npy` drives the correlated-noise sampler.

---

## KI dataset mix — streams, children & weights

KI / full training (`src/configs/full_training_config.py`) mixes **two streams** per step:

| Stream | Root (config field) | Children = on-disk subdirs | Loss |
|---|---|---|---|
| **subtask** (robot subtask + actions) | `subtask_data_root` = `QWEN_ACTION_DATA` | per-embodiment **LeRobot** datasets | CE (subtask text) + FM (actions) |
| **web** | `web_data_root` (set in config / `FT_web_data_root`) | web datasets of `*.tar` shards | CE (text) only |

### Layout
```
$QWEN_ACTION_DATA/                       # subtask_data_root
├── Dataset_Robotwin_Subtask/           # one embodiment = a LeRobot dataset
│   ├── data/ videos/ meta/
│   ├── dataset_stats.json
│   └── norm_stats_delta/               # incl. action_correlation_cholesky.npy
├── Cobot_magic_dataset/                # (optional) more embodiments …
└── Split_aloha_dataset/

$WEB_ROOT/                               # web_data_root
├── Cambrian_Dataset/   *.tar           # WebDataset tar shards (image + JSON)
├── Vqa_Dataset/        *.tar
└── …
```

### Weights / percentages (two levels, both normalized internally)
1. **Stream mix** — `subtask_weight` vs `web_weight`.
2. **Per-child within a stream** — `subtask_child_weights` / `web_child_weights`, format `"Name=w,Name2=w2"`.

Effective sampling probability of a child = `stream_weight × child_weight / Σ(child weights in that stream)`.

Rules (from `_resolve_child_weights`): if a `*_child_weights` string is **set**, it is **strict** —
every on-disk child must be listed (use `=0` to skip one) and listing a non-existent child errors.
If left empty, the **web** stream falls back to built-in defaults (`WEB_CHILD_WEIGHTS`) and the
**subtask** stream splits equally across its children.

### Example A — current default (RoboTwin only, no web)
```
subtask_weight = 1.0
web_weight     = 0.0
subtask_child_weights     = "Dataset_Robotwin_Subtask=1.0"
embodiment_id_map         = "Dataset_Robotwin_Subtask=0"
embodiment_cholesky_paths = "Dataset_Robotwin_Subtask=$QWEN_ACTION_DATA/Dataset_Robotwin_Subtask/norm_stats_delta/action_correlation_cholesky.npy"
```

### Example B — multi-embodiment subtask + web (70% subtask / 30% web)
```
subtask_weight = 0.7
web_weight     = 0.3
# subtask split 50/30/20 across embodiments:
subtask_child_weights     = "Dataset_Robotwin_Subtask=0.5,Cobot_magic_dataset=0.3,Split_aloha_dataset=0.2"
embodiment_id_map         = "Dataset_Robotwin_Subtask=0,Cobot_magic_dataset=1,Split_aloha_dataset=2"
embodiment_cholesky_paths = "Dataset_Robotwin_Subtask=$QWEN_ACTION_DATA/Dataset_Robotwin_Subtask/norm_stats_delta/action_correlation_cholesky.npy,Cobot_magic_dataset=$QWEN_ACTION_DATA/Cobot_magic_dataset/norm_stats_delta/action_correlation_cholesky.npy,Split_aloha_dataset=$QWEN_ACTION_DATA/Split_aloha_dataset/norm_stats_delta/action_correlation_cholesky.npy"
# web split 60/40 across web children:
web_data_root     = "/path/to/web_root"
web_child_weights = "Cambrian_Dataset=0.6,Vqa_Dataset=0.4"
```

**Adding a new subtask embodiment** needs three things in sync: a `subtask_child_weights` entry,
an `embodiment_id_map` id, and its own `action_correlation_cholesky.npy` — generate the latter with
`tools/correlation_analysis/compute_per_embodiment_cholesky.py`.

**Adding a web dataset**: drop a folder of `*.tar` shards under `web_data_root` and (optionally)
give it a `web_child_weights` entry; otherwise it shares the default web weighting.

These fields can be set in `src/configs/full_training_config.py` or overridden via `env/full_training.env`
(`FT_subtask_weight`, `FT_web_weight`, `FT_subtask_child_weights`, `FT_web_child_weights`,
`FT_web_data_root`, `FT_embodiment_id_map`, `FT_embodiment_cholesky_paths`).

---

## 4. How to start training & what to edit

### Common setup (one-time)
```bash
conda activate qwen3vl
cd Policy/BFL_policy_01
cp paths.env.example paths.env     # fill in QWEN_BASE_MODEL, QWEN_PRETRAIN_DATA, QWEN_ACTION_DATA, QWEN_OUTPUT_DIR
source paths.env
```

### Example: action training (frozen VLM), step by step

1. **Point at your data** — set `QWEN_ACTION_DATA` (in `paths.env`) to the folder containing
   your dataset; the loader reads `$QWEN_ACTION_DATA/Dataset_Robotwin_Subtask`. Base model
   defaults to `checkpoint-30000`.
2. **(Optional) tweak hyperparameters** in `env/action_training.env` (e.g. `AT_max_steps`,
   `AT_batch_size`, `AT_learning_rate`).
3. **Launch:**
   ```bash
   bash scripts/launch_action_training.sh
   ```
   Common options:
   ```bash
   NUM_GPUS=1 bash scripts/launch_action_training.sh                              # use 1 GPU
   bash scripts/launch_action_training.sh --override max_steps=5000 batch_size=4  # quick override
   ```
4. **Checkpoints** land in `checkpoints/qwen_action_expert_frozen_vlm/checkpoint-XXXXX`
   (each has `model.safetensors` + `action_expert.pth` + `mixed_transform.pth`).

### Example: full / KI training (VLM + Expert jointly), step by step

KI = full joint training: the Qwen backbone is trained on CE (subtask + web text) while the
Action Expert is trained on flow matching, with Knowledge Insulation (stop-grad) between them.

1. **Point at your data** — set `QWEN_ACTION_DATA` (in `paths.env`) to the folder that holds the
   embodiment dataset(s); the subtask stream reads `$QWEN_ACTION_DATA/Dataset_Robotwin_Subtask`.
   For full/KI training this folder must contain **only** embodiment folders (strict
   child-weights), each with `norm_stats_delta/action_correlation_cholesky.npy` — see
   [KI dataset mix](#ki-dataset-mix--streams-children--weights).
2. **Set the starting checkpoint** — KI starts from the pretraining output (`checkpoint-30000`).
   The config default is `$QWEN_OUTPUT_DIR/QWEN_pretraining_checkpoint/checkpoint-30000`. If your
   checkpoint lives elsewhere, set `FT_model_path` in `env/full_training.env` to the exact folder:
   ```bash
   # env/full_training.env
   export FT_model_path="/abs/path/to/checkpoints/checkpoint-30000"
   ```
   > The folder must contain `config.json` + `preprocessor_config.json` + `model.safetensors`.
   > If the path doesn't exist, `transformers` treats it as a Hugging Face repo id and fails with
   > `HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name'` — that
   > error means the checkpoint path is wrong, not that it's trying to download anything.
3. **(Optional) tweak hyperparameters** in `env/full_training.env` (e.g. `FT_max_steps`,
   `FT_batch_size`, `FT_gradient_accumulation_steps`, `FT_action_loss_weight`, the mix weights
   `FT_subtask_weight`/`FT_web_weight`).
4. **Launch:**
   ```bash
   bash scripts/launch_full_training.sh
   ```
   Common options:
   ```bash
   NUM_GPUS=1 bash scripts/launch_full_training.sh                                   # use 1 GPU
   bash scripts/launch_full_training.sh --override max_steps=5000 batch_size=2       # quick override
   CONFIG_NAME=ki_debug bash scripts/launch_full_training.sh                         # tiny smoke run
   ```
   > KI is heavier than action training (VLM unfrozen, `batch 4 × GA 16` by default). If you OOM,
   > lower `FT_batch_size` / raise `FT_gradient_accumulation_steps`, or enable gradient checkpointing.
5. **Checkpoints** land in `checkpoints/qwen_ki_joint__robotwin_full/checkpoint-XXXXX`.

### The other modes work the same way — just a different script / config / env

| Mode | Launch | Default config | Edit hyperparams in | Output |
|---|---|---|---|---|
| Pretraining | `scripts/launch_qwen_pretraining.sh` | `qwen_pretrain` | `env/qwen_pretrain.env` · `qwen_pretraining_config.py` | `checkpoints/QWEN_pretraining_checkpoint/` |
| Action (frozen) | `scripts/launch_action_training.sh` | `qwen_frozen_action_training` | `env/action_training.env` · `action_training_config.py` | `checkpoints/qwen_action_expert_frozen_vlm/` |
| Full / KI | `scripts/launch_full_training.sh` | `ki_robotwin_full` | `env/full_training.env` · `full_training_config.py` | `checkpoints/qwen_ki_joint__robotwin_full/` |

All launchers accept `NUM_GPUS=N`, `CONFIG_NAME=<name>`, and `--override key=value …`
(precedence: `--override` > `env/*.env` > config default). Machine paths live in `paths.env`.

> **KI note:** for full/KI training, `QWEN_ACTION_DATA` must contain **only** embodiment folders
> (strict child-weights) and each needs `norm_stats_delta/action_correlation_cholesky.npy` — see
> [KI dataset mix](#ki-dataset-mix--streams-children--weights).

---

## 5. Where checkpoints are stored

`OUTPUT_BASE` = `QWEN_OUTPUT_DIR` (or `checkpoints/` by default). Each path writes its own dir:

| Training | Output dir |
|---|---|
| Pretraining | `checkpoints/QWEN_pretraining_checkpoint/checkpoint-XXXXX` |
| Action (frozen) | `checkpoints/qwen_action_expert_frozen_vlm/checkpoint-XXXXX` |
| Full (KI) | `checkpoints/qwen_ki_joint__robotwin_full/checkpoint-XXXXX` |

Each saved checkpoint contains `model.safetensors` **+ `action_expert.pth` + `mixed_transform.pth`** — all three are required by evaluation.

---

## 6. Evaluation (RoboTwin simulation)

**Conda env:** `framework_sim` — the shared RoboTwin simulation environment. Set it up
once via the root framework guide: [`../../README.md`](../../README.md)
("Set up the simulation environment"). Eval runs against the `RoboTwin_Evaluation/` repo.

```
inference/Simulation_eval/
├── data_stats/<your_dataset>/         # place eval stats here (see below)
├── eval_result/                       # ← results are written here (per model/run/ckpt/task)
└── Qwen_action_expert_behaviour_code/
    ├── eval code/   (deploy_policy_behaviour_code.py, qwen_model_behaviour_code.py)
    └── eval script/ (eval_behaviour_code.sh, deploy_policy_behaviour_code.yml)
```

### Single-task eval
Driver script:
```
inference/Simulation_eval/Qwen_action_expert_behaviour_code/eval script/eval_behaviour_code.sh
```
```bash
conda activate framework_sim
# bash eval_behaviour_code.sh <model_path> [task_name] [ckpt_label] [gpu_id]
bash "eval_behaviour_code.sh" <checkpoint_path> handover_block ckpt 0
```

**Checkpoint path** (`<model_path>`, must contain `model.safetensors`,
`action_expert.pth`, `mixed_transform.pth`):
```
Policy/BFL_policy_01/checkpoints/qwen_action_expert_frozen_vlm/checkpoint-XXXXX
```

### Parameters you can change

Eval is driven by two files in `eval script/`. **(A)** `eval_behaviour_code.sh` controls the
run setup; **(B)** `deploy_policy_behaviour_code.yml` controls the inference / behavioral knobs.

**A. `eval_behaviour_code.sh`**

CLI args — `bash eval_behaviour_code.sh <model_path> [task_name] [ckpt_label] [gpu_id]`:

| Arg | Meaning | Default |
|---|---|---|
| `$1 model_path` | checkpoint dir (`model.safetensors` + `action_expert.pth` + `mixed_transform.pth`) | required |
| `$2 task_name` | RoboTwin task to evaluate | `handover_block` |
| `$3 ckpt_label` | checkpoint label (groups results) | `checkpoint` |
| `$4 gpu_id` | GPU index | `0` |

Run-config vars (top of the script):

| Var | Meaning | Default |
|---|---|---|
| `model_used` | policy/run group folder under `eval_result/` | `BFL_policy_01` |
| `run_id` | experiment id (results subfolder) | `Experiment_01` |
| `run_i` | iteration label | `1_iteration` |
| `task_config` | task distribution: `demo_randomized` (training data) or `demo_clean` | `demo_randomized` |
| `test_num` | number of episodes evaluated for the task | `20` |
| `seed` | RNG seed (reproducibility) | `42` |
| `attn_layer` | action-expert attention layers — **keep `28`** (must match training) | `28` |
| `use_soft_inpainting` / `use_cubic_spline` / `use_gripper_correction` | behavioral-trick toggles (experimentation) | `False` |

> Stats are loaded **per task** from `data_stats/Robotwin_<task_name>/norm_stats_delta` — the
> script errors if absent (generate them first). `FRESH_START=1 bash eval_behaviour_code.sh …`
> ignores the auto-resume and restarts from the first seed.

**B. `deploy_policy_behaviour_code.yml`** (inference + behavioral tricks)

| Param | Meaning | Default |
|---|---|---|
| `num_denoise_steps` | flow-matching denoising steps at inference | `20` |
| `action_horizon` | predicted action-chunk length — **must match training `chunk_size`** | `30` |
| `action_step` | base actions executed per inference (ignored when behavioral tricks are on) | `20` |
| `action_type` | `"delta"` (matches the training delta convention) | `delta` |
| `use_ema` | use EMA weights | `false` |
| `custom_instruction` | override the task instruction text (`""` = use the task's) | `""` |
| `actions_to_execute` (H_e) | number of raw actions chunked | `26` |
| `execute_in_n_steps` | real-world steps to compress H_e into | `10` |
| `actions_to_keep` (n_fixed) | future actions kept for soft-inpainting | `4` |
| `time_threshold_inpaint` | inpainting time threshold | `0.3` |
| `gripper_var_threshold` | skip spline compression above this single-step gripper change | `0.3` |
| `swap_rb_channels` | swap R↔B before feeding images — **keep `false`** (our videos are already RGB) | `false` |
| `debug_video_path` | save an mp4 of the frames fed to the model (debug); `""` = skip | `""` |

### Stats (per task — required)
The script loads stats **per task** from
`inference/Simulation_eval/data_stats/Robotwin_<task_name>/norm_stats_delta/` and **errors if
they are missing**. For each task you evaluate, place the dataset's stats there:
`norm_stats_delta/` (`action_correlation_cholesky.npy`, `action_mu.npy`, `action_sigma.npy`,
`delta_mu.npy`, `delta_sigma.npy`) plus `dataset_stats.json` in the task folder. These come from
the converted dataset (`step2a`/`step2b`); copy/rename them per task as needed.

### Results
Written to `inference/Simulation_eval/eval_result/<model_used>/<run_id>/<ckpt>/<task>/`.
Re-running the same command **auto-resumes** from the last completed seed
(`FRESH_START=1` to start over).

---

## Environments summary

| Purpose | Conda env |
|---|---|
| Data conversion (`data_conversion/*`) | `openpi` (LeRobot v2.x) |
| Training (all three) | `qwen3vl` |
| Evaluation (RoboTwin sim) | `framework_sim` |
