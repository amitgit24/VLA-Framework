# convert_robotwin — Raw RoboTwin → LeRobot (for π0.5 training)

Converts raw RoboTwin HDF5 episodes **directly** into a LeRobot v2.x dataset that
π0.5 (`Pi_05`) trains on. No intermediate HDF5 step — raw → LeRobot in one pass.

Raw data root (set in [config.py](config.py)):
```
/mnt/3466ADC766AD8A66/accenture_vla_framework/Dataset/raw_data/RAW ROBOTWIN DATA/
  <task>/
    data/episode{i}.hdf5
    instruction.json          {"task": ..., "instructions": {"episode_0": "...", ...}}
```

## Steps

| Script | Does |
|---|---|
| `step1_convert_to_lerobot.py` | One task: raw `episode{i}.hdf5` → `~/.cache/huggingface/lerobot/<repo_id>/` |
| `step2_compute_norm_stats.py` | runs the `--config-name` TrainConfig's transforms (endpose→delta, joint→absolute) → `assets/<config>/<repo_id>/norm_stats.json` — stats match what the model trains on |
| `step3_merge_datasets.py` | per-task datasets → one merged `all_tasks_robotwin` with train/val splits |
| `step4_validate_dataset.py` | check images & schema (corrupt / black / missing / shape) |
| `run_pipeline.sh` | runs step1 (all tasks) → step3 → step2 → step4 |

## Quick start

```bash
cd examples/convert_robotwin

# 1. Edit config.py: set TASKS, STATE_ACTION_SOURCE, EPISODES_PER_TASK.
# 2. Run everything:
bash run_pipeline.sh

# …or one task at a time:
python step1_convert_to_lerobot.py handover_block handover_block_robotwin --num-episodes 50
python step3_merge_datasets.py
python step2_compute_norm_stats.py
python step4_validate_dataset.py --repo-id all_tasks_robotwin --fast
```

## What you configure (config.py)

- **`STATE_ACTION_SOURCE`** — the two extraction modes:
  - `"joint"` → **14-dim** `joint_action/vector` = `[L arm(6), L gripper, R arm(6), R gripper]`
  - `"endpose"` → **16-dim** `endpose` = `[L (x,y,z,qw,qx,qy,qz,gripper), R (...)]`
  - `MOTORS` / `STATE_DIM` are derived from this — change it in **one place**.
- **`ACTION_CONVENTION`** — `"next_frame"` (action = state at t+1; default) or `"same_frame"`.
- **`TASKS`** — `(raw_task_folder, lerobot_repo_id)` pairs. Each raw folder must exist under `RAW_DATA_ROOT`.
- **`EPISODES_PER_TASK`** — cap per task (`None` = all). **`VAL_PER_TASK`** — last N episodes → val.
- **`CAMERA_MAP`** — `head→cam_high, left→cam_left_wrist, right→cam_right_wrist` (3 cams).
- **`NORM_STATS_CONFIG_NAME`** — must equal the `TrainConfig.name` you train with.

## Output (LeRobot v2.x)

```
~/.cache/huggingface/lerobot/<repo_id>/
  data/chunk-000/episode_XXXXXX.parquet     # observation.state, action, images (inline), task...
  meta/info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl
```
Images are stored **inline in parquet** (image mode, `USE_VIDEOS=False`) — required so
`step3_merge_datasets.py` can merge by copying parquet only.

### How many datasets get created

The full pipeline produces **N + 1** datasets, not one:

- **Stage 1 (step1):** one **per-task** dataset for every entry in `TASKS`
  (`adjust_bottle_robotwin/`, `assemble_battery_robotwin/`, … — 49 with the default list).
- **Stage 2 (step3):** those per-task datasets are merged into a single
  multi-task dataset named **`MERGED_REPO_ID`** (default `all_tasks_robotwin/`),
  with global `task_index` per task and train/val splits.

**`all_tasks_robotwin` is the one you train on** (`repo_id="all_tasks_robotwin"`).
The per-task datasets are intermediate inputs to the merge — step3 must read every
task's parquet first, so they can't be skipped. They are **not** deleted automatically;
once `all_tasks_robotwin` is built and validated you can safely remove them, e.g.:

```bash
# remove the per-task datasets, keep only the merged one
python - <<'PY'
import shutil
from config import LEROBOT_HOME, TASKS
for _, repo_id in TASKS:
    shutil.rmtree(LEROBOT_HOME / repo_id, ignore_errors=True)
print("removed per-task datasets")
PY
```

## Hook into training

In [`src/openpi/training/config.py`](../../src/openpi/training/config.py) point a `TrainConfig`
at the merged dataset and make sure the norm-stats config name matches:

```python
TrainConfig(
    name="pi05_multi_task_lora",                 # == NORM_STATS_CONFIG_NAME
    data=LeRobotAlohaDataConfig(
        repo_id="all_tasks_robotwin",            # == MERGED_REPO_ID
        repack_transforms=_transforms.Group(inputs=[_transforms.RepackTransform({
            "images": {"cam_high": "observation.images.cam_high",
                       "cam_left_wrist": "observation.images.cam_left_wrist",
                       "cam_right_wrist": "observation.images.cam_right_wrist"},
            "state": "observation.state", "actions": "action", "prompt": "prompt"})]),
        base_config=DataConfig(prompt_from_task=True),
    ),
    ...
)
```

> If you use `endpose` (16-dim), the state/action width differs from the 14-dim ALOHA
> default — confirm the model's `AlohaInputs/AlohaOutputs` transforms accept that width.
