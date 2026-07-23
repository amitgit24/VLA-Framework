# Dataset/raw_data — Raw RoboTwin Data

> **Used by two policies in this codebase:** [`Policy/BFL_policy_01`](../../Policy/BFL_policy_01/README.md)
> and [`Policy/Pi_05`](../../Policy/Pi_05/README.md). Both convert this same raw RoboTwin
> data into their own training format (BFL_policy_01 → its LeRobot/subtask pipeline,
> Pi_05 → LeRobot v2.x via `Policy/Pi_05/examples/convert_robotwin/`). Changes to this
> folder's layout affect both.

> **What's actually in git:** `Dataset/` is normally gitignored (data is large and
> transferred separately). As an exception, every task's `subtask/` folder and
> `instruction.json` under `RAW ROBOTWIN DATA/` **are committed to this repo** — they're
> small and both policies need them to run their conversion pipelines out of the box.
> The heavy `data/`, `video/`, `scene_info.json`, and `seed.txt` are **not** in git; you
> still need to provide those separately per the main [`README.md`](../../README.md).

## Layout

```
Dataset/raw_data/
├── task_instruction_map.txt          # human-readable log of the custom instruction
│                                      # text used per task (and per episode range,
│                                      # where it was changed) — see below
└── RAW ROBOTWIN DATA/
    └── <task_name>/
        ├── data/episode{i}.hdf5      # one HDF5 per episode: joint_action/endpose state,
        │                             #   action, and 3 camera streams (head/left/right)
        ├── instruction.json          # {"task": ..., "instructions": {"episode_0": "...", ...}}
        ├── scene_info.json           # per-episode scene/object metadata
        ├── seed.txt                  # RNG seeds used to generate the episodes
        ├── subtask/episode{i}_subtasks.json   # per-episode subtask language breakdown
        ├── _traj_data/episode{i}.pkl # cached trajectory data
        └── video/episode{i}.mp4      # rendered episode video (for review)
```

## `instruction.json` — custom-curated instructions

The `instruction.json` in each task folder is **not** RoboTwin's auto-generated
template output — it holds **custom-written instructions** curated specifically for
training/evaluating **BFL_policy_01 and Pi_05**. Most tasks use one fixed instruction
for all 500 episodes; a few tasks have the instruction wording changed partway through
(sub-ranges of episodes), and 3 tasks (`place_object_basket`, `place_object_scale`,
`place_object_stand`) have a **unique instruction per episode**.

`task_instruction_map.txt` in this folder is the authoritative record of exactly which
instruction text applies to which task/episode range, and documents where wording was
changed. Consult it before hand-editing any `instruction.json`.

## Adding a new task drop (subtask + instructions only, no `data/`)

Sometimes a task is provided separately (e.g. via drive) as **just** a `subtask/`
folder plus instruction file(s) — no `data/` folder of HDF5 episodes (images/state/
action), since that already exists locally for the task. To use it:

- **Keep the provided folder's name equal to the task name** — it must match the
  existing folder it's being merged into, e.g. a drop for `handover_block` merges into
  `RAW ROBOTWIN DATA/handover_block/`.
- Copy the provided `subtask/` folder and instruction file(s) straight into that
  existing task folder, alongside its current `data/`, `scene_info.json`, `seed.txt`,
  etc. Once merged, both conversion pipelines run **directly** — no code changes
  needed.

**`subtask/` is consumed by BFL_policy_01 only** — Pi_05's converter does not read it
at all. It holds, per episode, `subtask/episode{i}_subtasks.json` =
`[{"subtask": "...", "start_frame": int, "end_frame": int, ...}, ...]`, read by
`Policy/BFL_policy_01/data_conversion/robotwin_data_lerobot/step1_convert_to_lerobot.py`
to attach a per-timestep `subtask_annotation` column to each episode's parquet.

**Instructions — either format works, drop in whichever you have:**
1. A single curated `instruction.json` (the canonical form above), **or**
2. An `instructions/` folder of per-episode `episode{i}.json` files
   (`{"seen": [...], "unseen": [...]}`) — the RoboTwin2.0 HF-style format described
   next. The Pi_05 pipeline randomly picks a `"seen"` instruction per episode and
   stores it in the resulting LeRobot dataset — see below for exactly how.

## If you download raw data directly from the RoboTwin2.0 HF repo

The data at [huggingface.co/datasets/TianxingChen/RoboTwin2.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/main/dataset)
does **not** ship the single curated `instruction.json` described above. Instead, each
task has an `instructions/` folder containing many per-episode instruction files:

```
<task_name>/instructions/episode{i}.json      # {"seen": [...], "unseen": [...]}
```

Typically only ~100 of these files exist per task, even when the task has more than
100 episodes — so there is **no 1:1 file-per-episode mapping**. The Pi_05 converter
(`Policy/Pi_05/examples/convert_robotwin/step1_convert_to_lerobot.py`, see
`load_instruction()`) handles this: it uses the exact `episode{i}.json` when present,
and otherwise **randomly picks one of the available instruction files** for that task
(then randomly picks a string from its `"seen"` list) instead of falling back to the
bare task name. The pick is seeded by `(task, episode)` so re-running the conversion on
the same data is reproducible.

If you download data this way, drop it under `RAW ROBOTWIN DATA/<task_name>/` with its
`instructions/` folder intact — no manual conversion of the instruction format is
needed, the converter already accounts for it.
