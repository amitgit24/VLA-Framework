# QWEN Action Expert — Qwen3-VL-2B for Robotic Manipulation

A Vision-Language-Action stack built on **Qwen3-VL-2B-Instruct** plus a flow-matching
**Action Expert**. It supports three training paths and simulation evaluation on RoboTwin.

> Conda envs: **`qwen3vl`** for all training, **`framework_sim`** for evaluation.

---

## The three training types

| # | Training | What trains | Base weights | Purpose |
|---|----------|-------------|--------------|---------|
| 1 | **QWEN pretraining** | the full Qwen3-VL VLM (vision + language) | raw `Qwen3-VL-2B-Instruct` | Teach the VLM robot grounding + subtask language on a big mixed dataset. Produces the shared base checkpoint (**checkpoint-30000**). |
| 2 | **Action training** (frozen VLM) | only the **Action Expert** (VLM **frozen**) | checkpoint-30000 | Train the flow-matching action head on top of the frozen VLM. Fast, isolates action learning. |
| 3 | **Full training** (Knowledge Insulation / KI) | **VLM + Action Expert jointly** | checkpoint-30000 | Joint fine-tune with KI: action gradients are insulated from the VLM backbone so language/vision aren't degraded while the expert learns. |

All three read hyperparameters from a config in `src/configs/` and overrides from a file in `env/`.

---

## 1. QWEN pretraining (the base model)

- **Launch:** `scripts/launch_qwen_pretraining.sh` → `scripts/run_qwen_pretraining.py`
- **Config / overrides:** `src/configs/qwen_pretraining_config.py`, `env/qwen_pretrain.env`
- **Base model:** `QWEN_BASE_MODEL` (raw `Qwen3-VL-2B-Instruct`)
- **Dataset (weighted mixture):** root = `QWEN_PRETRAIN_DATA`, with three sub-roots
  stored under `Dataset/converted_data/Project_data/Pre-Training_dataset/`:
  - `Dataset_Subtask/` (robot episodes w/ subtask language; e.g. RoboTwin, Cobot, Split-Aloha)
  - `Dataset_Action/` (raw action trajectories; e.g. Droid, Bridge)
  - `Dataset_web/` (web VQA for vision grounding)
- **Key params** (`env/qwen_pretrain.env`): max_steps 30000, lr 2e-5, batch 8 × grad-accum 16, bf16, flash-attn.
- **Output checkpoint dir:** `checkpoints/QWEN_pretraining_checkpoint/`

### Base checkpoint location (checkpoint-30000)
```
Policy/QWEN_Action_expert/checkpoints/QWEN_pretraining_checkpoint/checkpoint-30000
```
This is the base for **both** action training and full training (`model_path` default in
their configs points here).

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

## 4. How to start training & what to edit

```bash
conda activate qwen3vl
cd Policy/QWEN_Action_expert

# 1) point paths at your machine (one-time)
cp paths.env.example paths.env && edit paths.env      # QWEN_BASE_MODEL, QWEN_PRETRAIN_DATA,
                                                       # QWEN_ACTION_DATA, QWEN_OUTPUT_DIR
source paths.env

# 2) launch one of the three
bash scripts/launch_qwen_pretraining.sh      # pretraining
bash scripts/launch_action_training.sh       # action training (frozen VLM)
bash scripts/launch_full_training.sh         # full training (KI)

# override a single hyperparameter without editing files:
bash scripts/launch_action_training.sh --override max_steps=5000 batch_size=4
# pick a non-default config:
CONFIG_NAME=joint_full_robotwin bash scripts/launch_action_training.sh
```

**Files you edit per run:**

| To change | Edit |
|---|---|
| machine paths (data, base model, output) | `paths.env` |
| pretraining hyperparams | `env/qwen_pretrain.env` / `src/configs/qwen_pretraining_config.py` |
| action-training hyperparams | `env/action_training.env` / `src/configs/action_training_config.py` |
| full/KI-training hyperparams | `env/full_training.env` / `src/configs/full_training_config.py` |
| which RoboTwin dataset to train on | `data_path` (action) / data roots (full) — resolved from `QWEN_ACTION_DATA` and the config; e.g. set to `Training_data/Dataset_Robotwin_Subtask` |
| GPU count | `NUM_GPUS=N bash scripts/launch_*.sh` |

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
Policy/QWEN_Action_expert/checkpoints/qwen_action_expert_frozen_vlm/checkpoint-XXXXX
```

**Parameters to set in `eval_behaviour_code.sh`:**
```bash
task_name=${2:-"handover_block"}        # RoboTwin task to evaluate
policy_name="deploy_policy_behaviour_code"
model_used="Qwen_action_expert_behaviour_code"
run_id="run_layer28_action_expert"      # label for the run (groups results)
run_i="1_iteration"                     # iteration label
task_config="demo_randomized"           # RoboTwin task config
```

### Stats
Place the stats of **whichever dataset you trained/are evaluating on** under
`inference/Simulation_eval/data_stats/<your_dataset>/`, including whichever files the
policy requires (`dataset_stats.json` and the `norm_stats_delta/` files such as
`action_correlation_cholesky.npy`, `action_mu.npy`, `action_sigma.npy`). The script's
`stats_path` (in `deploy_policy_behaviour_code.yml` / resolved per task) must point here.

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
