# convert_your_data — bring *any* dataset into LeRobot format for π0.5

A guided, format-agnostic pipeline. You describe your dataset once (via a wizard),
and the same conversion machinery turns it into the LeRobot v2.x dataset π0.5 trains
on — no matter whether your source is HDF5, DROID, LIBERO, or something custom.

## The idea

```
  YOUR DATA ──▶ [adapter] ──▶ EpisodeData ──▶ [generic writer] ──▶ LeRobot dataset
  (any format)   (per-format)  (state,action,    (always the same)   + norm stats
                                images,instr)
```

Only the **adapter** (how to *read* your format) changes. Everything downstream —
LeRobot writing, norm stats, merge, validation — is fixed and reused.

## Files

| File | Role |
|---|---|
| `0_setup_wizard.py` | **Run first.** Interactive Q&A → writes `my_dataset_config.json` (and probes your first episode) |
| `config_schema.py` | The config contract (`DatasetConfig`) + validation |
| `adapters/` | One reader per format (see below) |
| `step1_convert_to_lerobot.py` | adapter + config → per-task LeRobot dataset(s) |
| `step2_compute_norm_stats.py` | parquet → `assets/<train_cfg>/<repo>/norm_stats.json` |
| `step3_merge_datasets.py` | per-task → one merged dataset (only if `combined`) |
| `step4_validate_dataset.py` | image/schema sanity check |
| `run_pipeline.sh` | runs step1 → step3 → step2 → step4 from a config |

## Adapters

| `source_format` | Status | Notes |
|---|---|---|
| `hdf5` | **Fully working** | RoboTwin / ALOHA / generic per-episode HDF5; keys are config-driven |
| `custom` | **Template** | Implement 2 methods in a copy of `adapters/custom_template.py` |
| `droid` | **Redirects** | DROID trains directly from RLDS — no conversion. → `src/openpi/training/droid_rlds_dataset.py`, `examples/droid/` |
| `libero` | **Redirects** | Use the existing pipeline → `examples/pipeline_libero/` (and `examples/libero/convert_libero_data_to_lerobot.py`) |

> Picking `droid` or `libero` in the wizard exits immediately with a pointer to the
> dedicated pipeline — those formats are already handled in the repo, so
> `convert_your_data` deliberately does not duplicate them. This generic pipeline is
> for `hdf5` and `custom` sources.

## Quick start

```bash
cd examples/convert_your_data

# 1. Describe your dataset (interactive). Writes my_dataset_config.json.
python 0_setup_wizard.py

# 2. Run the whole pipeline.
bash run_pipeline.sh my_dataset_config.json

# …or step by step:
python step1_convert_to_lerobot.py --config my_dataset_config.json
python step3_merge_datasets.py     --config my_dataset_config.json   # combined only
python step2_compute_norm_stats.py --config my_dataset_config.json
python step4_validate_dataset.py   --config my_dataset_config.json --fast
```

## What the wizard asks

1. **Source format** → picks the adapter
2. **Data path** + how episodes are found (`episode_glob`)
3. **State**: source key(s) to concatenate + total `state_dim`
4. **Action**: convention — `next_frame` (action = state at t+1; no action keys needed) or `same_frame` (give action keys)
5. **Images**: how many cameras, their source keys → LeRobot names, JPEG-encoded or raw
6. **Instructions**: `per_episode_json` / `fixed` / `task_name` / `field`
7. **Tasks** + **combined** (one merged dataset) vs **individual** (one per task)
8. **fps, robot_type, episode cap, val split, motor names, norm-stats config name**

The wizard then opens your first episode and prints the detected `state`/`action`/image
shapes and the instruction, so you catch wrong keys before a full run.

## Output

Same LeRobot v2.x layout as the other pipelines:
```
~/.cache/huggingface/lerobot/<repo_id>/
  data/chunk-000/episode_XXXXXX.parquet     # state, action, images (inline), task...
  meta/info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl
```
- **combined** → step1 makes one dataset per task, step3 merges them into `merged_repo_id`
  (train/val splits, `task_index` per task). Train on that one.
- **individual** → one dataset + one `norm_stats.json` per task; step3 is skipped.

Images are stored inline in parquet (image mode) so the merge step copies parquet only.

## Adding a new format

1. Copy `adapters/custom_template.py` → `adapters/myformat_adapter.py`, rename the class.
2. Implement `list_episodes` and `load_episode` (return `EpisodeData`: `state (T,D)`,
   `action (T,D)`, `images {cam: (T,H,W,3) uint8}`, `instruction str`).
3. Register it: `ADAPTERS["myformat"] = MyFormatAdapter` in `adapters/__init__.py`.
4. Set `source_format: "myformat"` in your config.

The action convention is applied centrally — your adapter just returns state and action as read.

## Hook into training

In [`src/openpi/training/config.py`](../../src/openpi/training/config.py): set a `TrainConfig`
with `name == norm_stats_config_name` from your config, `repo_id == merged_repo_id`
(or a per-task repo), and a `RepackTransform` mapping your `observation.images.*` /
`observation.state` / `action` / `prompt` to the model inputs.

> If `state_dim` ≠ the model's default action/state width, confirm the input/output
> transforms (e.g. `AlohaInputs/AlohaOutputs`) accept that width.
