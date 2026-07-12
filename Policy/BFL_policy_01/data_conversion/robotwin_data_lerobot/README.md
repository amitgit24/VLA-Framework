# robotwin_data_lerobot — Raw RoboTwin → LeRobot (for QWEN action / KI training)

Converts raw RoboTwin HDF5 episodes **directly** into a LeRobot v2.x dataset (raw →
LeRobot in one pass), producing **`Dataset_Robotwin_Subtask`** — the dataset the QWEN
action-expert and KI full-training loaders consume.

Differences from the Pi_05 `convert_robotwin` pipeline:

1. **Output is project-local**, not the HF cache:
   `Dataset/converted_data/Training_data/<repo_id>/` (config `TRAINING_DATA_ROOT`),
   via `LeRobotDataset.create(..., root=...)`.
2. **Per-timestep `subtask_annotation` column** in every episode parquet, expanded
   from `<task>/subtask/episode{i}_subtasks.json` — same name/semantics as the
   Post-Training dataset.
3. **Instructions stored the LeRobot way** — written as per-frame `task` →
   `meta/tasks.jsonl` + `task_index`. The merge de-duplicates instructions into a
   single global task registry (handles tasks with different per-episode instructions).
4. **Native mp4 videos** (`USE_VIDEOS=True`) under `videos/chunk-000/observation.images.<cam>/`,
   encoded **h264** (`VIDEO_CODEC`, decord/OpenCV-decodable; lerobot's AV1 default is not)
   and **true RGB** (`WRITE_RGB`, so no R↔B swap is needed at load time).
5. **Trainer-format stats** written into the dataset root: `dataset_stats.json`
   (state/action p01/p99…) and `norm_stats_delta/{delta_mu,delta_sigma}.npy`
   (per-timestep delta-action stats matching the trainers' transform).

## Environment

Run the **conversion** (step1–4) in a dedicated **LeRobot v2.x** env
(`lerobot.common.datasets`) — build it from
[`../../requirements-conversion.txt`](../../requirements-conversion.txt):

```bash
conda create -n bfl_convert python=3.11 -y
conda activate bfl_convert
pip install -r Policy/BFL_policy_01/requirements-conversion.txt
```

This is **separate** from the `qwen3vl` training env (which has no LeRobot). If you
already ran `uv sync` in `Policy/Pi_05`, you can reuse `Policy/Pi_05/.venv` instead —
it pins the same LeRobot commit. The newer `lerobot.datasets` (v0.5+) writes an
incompatible layout; step1 errors out clearly if only that is present.
Loader/training validation uses the **`qwen3vl`** env.

## Steps

| Script | Does |
|---|---|
| `step1_convert_to_lerobot.py` | One task → `Training_data/<repo>/` (mp4 videos, h264/RGB, + `subtask_annotation`) |
| `step3_merge_datasets.py` | per-task datasets → merged `Dataset_Robotwin_Subtask` (copies/hardlinks mp4s, global `task_index`, train/val splits) |
| `step2a_compute_norm_stats.py` | merged → `<merged>/dataset_stats.json` (state/action p01/p99/min/max/mean/std) |
| `step2b_compute_delta_stats.py` | merged → `<merged>/norm_stats_delta/` : `delta_mu`, `delta_sigma`, `action_mu`, `action_sigma`, `action_correlation_cholesky` (420×420) |
| `step4_validate_dataset.py` | check videos (open + first-frame decode), schema, subtask column |
| `run_pipeline.sh` | step1 (all tasks) → step3 → step2a → step2b → step4 |

## Quick start

```bash
cd Policy/BFL_policy_01/data_conversion/robotwin_data_lerobot
conda activate bfl_convert        # the LeRobot v2.x env (requirements-conversion.txt)

# smoke-test on a few episodes of one task
python step1_convert_to_lerobot.py handover_block handover_block_robotwin --num-episodes 5
python step4_validate_dataset.py --repo-id handover_block_robotwin

# full run (config.py: TASKS, EPISODES_PER_TASK, VAL_PER_TASK, source, …)
bash run_pipeline.sh
# or cap episodes:
NUM_EPISODES=10 bash run_pipeline.sh
```

## Output (LeRobot v2.x, video)

```
Dataset/converted_data/Training_data/Dataset_Robotwin_Subtask/
  data/chunk-000/episode_XXXXXX.parquet
      observation.state, action, task_index, subtask_annotation,
      episode_index, frame_index, index, timestamp
  videos/chunk-000/observation.images.<cam>/episode_XXXXXX.mp4   (h264, RGB)
  meta/info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl
  dataset_stats.json                      # state/action p01/p99/…
  norm_stats_delta/delta_mu.npy           # (CHUNK_SIZE, STATE_DIM)
  norm_stats_delta/delta_sigma.npy
  norm_stats_delta/action_mu.npy          # == delta_mu (inference denorm)
  norm_stats_delta/action_sigma.npy       # == delta_sigma
  norm_stats_delta/action_correlation_cholesky.npy   # (C*D, C*D) raw Cholesky
  # fast_q01.npy / fast_q99.npy come from tools/ki_fast_tokenizer/ (separate)
```

Per-task datasets are intermediate inputs to the merge; once the merged dataset is
validated they can be removed (see the snippet at the end).

## What you configure (config.py)

- `TRAINING_DATA_ROOT` — output root.   `MERGED_REPO_ID` — `Dataset_Robotwin_Subtask`.
- `STATE_ACTION_SOURCE` — `"joint"` (14-dim) / `"endpose"` (16-dim).   `ACTION_CONVENTION`.
- `USE_VIDEOS` / `VIDEO_CODEC` (`h264`) / `WRITE_RGB`.
- `SUBTASK_COLUMN` / `SUBTASK_FALLBACK`.
- `CHUNK_SIZE` / `DELTA_MASK` — used by step2b (must match the trainer's chunk_size & delta convention).
- `TASKS`, `EPISODES_PER_TASK`, `VAL_PER_TASK`, `CAMERA_MAP`.

## Training integration (Path A)

The QWEN loaders were adapted to read this LeRobot format (backward-compatible with
the old Post-Training layout):

- `src/dataset_robotwin_action_training.py` (action training)
- `src/data/full_training_dataset.py` (KI / full training — `_BaseKIDataset`)

Changes: instruction resolved from `meta/tasks.jsonl` via `task_index` (falls back
to a flat `instruction` column if present); camera discovery + video-path resolution
handle the LeRobot `videos/<chunk>/<cam>/` layout; `dataset_stats.json` and
`norm_stats_delta/` are read as-is. The legacy R↔B swap stays off for this dataset
(it is gated to `dataset_name == "Robotwin"`; this dataset is `Dataset_Robotwin_Subtask`
and is written RGB — **do not name the folder exactly `Robotwin`** or it will be
double-swapped).

Wire it up: set `QWEN_ACTION_DATA` to `.../Dataset/converted_data/Training_data`;
`action_training_config.py` then resolves `data_path` to the
`Dataset_Robotwin_Subtask` subdir.

## Cleanup per-task datasets

```bash
python - <<'PY'
import shutil
from config import TRAINING_DATA_ROOT, TASKS
for _, repo_id in TASKS:
    shutil.rmtree(TRAINING_DATA_ROOT / repo_id, ignore_errors=True)
print("removed per-task datasets")
PY
```
