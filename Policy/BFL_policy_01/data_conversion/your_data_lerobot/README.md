# your_data_lerobot — convert ANY dataset → the LeRobot format used for QWEN training

A generic template for converting a new dataset into the **same LeRobot v2.x format**
the QWEN action-expert / KI trainers consume (the *latest* format — videos + subtask
column + LeRobot `tasks.jsonl` instructions + `dataset_stats.json` + `norm_stats_delta/`
with the correlation Cholesky). It mirrors `data_conversion/robotwin_data_lerobot`; the
only dataset-specific work is **`step1` + `config.py`** — every other step is copied
verbatim and works unchanged.

---

## 1. The LeRobot format produced here (what is stored, and where)

```
<TRAINING_DATA_ROOT>/<MERGED_REPO_ID>/         e.g. …/Training_data/Your_Dataset_Subtask/
├── data/chunk-000/
│   └── episode_000000.parquet ...             ONE parquet per episode. Columns:
│         observation.state   list<float32>[D] proprioceptive state per frame
│         action              list<float32>[D] action per frame (same dim D as state)
│         task_index          int64            → instruction text via meta/tasks.jsonl
│         subtask_annotation  string           per-timestep subtask text
│         episode_index, frame_index, index, timestamp
├── videos/chunk-000/
│   └── observation.images.<cam>/episode_000000.mp4   ONE mp4 per (camera, episode),
│         h264-encoded, true RGB. <cam> ∈ values of config.CAMERA_MAP
│         (cam_high, cam_left_wrist, cam_right_wrist).
├── meta/
│   ├── info.json            dataset schema / fps / video_path template / splits
│   ├── tasks.jsonl          {"task_index": i, "task": "<instruction>"}  ← unique instructions
│   ├── episodes.jsonl       {"episode_index": e, "tasks": [...], "length": T}  ← one per episode
│   └── episodes_stats.jsonl per-episode min/max/mean/std
├── dataset_stats.json       { "<MERGED_REPO_ID>": { "state": {p01,p99,min,max,mean,std},
│                                                     "action": {...} } }   (step2a)
└── norm_stats_delta/        (step2b)
    ├── delta_mu.npy   (CHUNK_SIZE, D)          per-timestep delta mean
    ├── delta_sigma.npy(CHUNK_SIZE, D)          per-timestep delta std
    ├── action_mu.npy  (CHUNK_SIZE, D)          == delta_mu (inference denorm)
    ├── action_sigma.npy(CHUNK_SIZE, D)         == delta_sigma
    └── action_correlation_cholesky.npy (CHUNK_SIZE*D, CHUNK_SIZE*D)  correlated-noise factor
```

The trainers read: `data/` + `videos/` (the loader resolves instruction from
`meta/tasks.jsonl` via `task_index`), `dataset_stats.json` (state normalization), and
`norm_stats_delta/` (action delta normalization + Cholesky).

> **Instruction storage** is the LeRobot way: the text is de-duplicated into
> `meta/tasks.jsonl` and each frame carries only an integer `task_index`. You just
> return the instruction *string* in step1 — LeRobot builds the mapping.

---

## 2. Action / state alignment (read this before converting)

The trainer always builds its training target as a **delta over a chunk**:

```
target[i] = action(t + 1 + i) − observation.state(t)     for arm dims   (DELTA_MASK = True)
          = action(t + 1 + i)                              for gripper dims (DELTA_MASK = False)
```

i.e. it subtracts the **state at the chunk start** from each future **action**. So how
you provide state/action matters:

- **Your action == your state, per timestep** (your "action" is just the observed
  joint/eef position): this **aligns naturally** with this pipeline. Set
  `ACTION_CONVENTION = "same_frame"` (step1 stores `action := state`). The delta becomes
  `state(t+1+i) − state(t)` = future displacement from the current pose. *(This is the
  RoboTwin case.)*

- **Your action ≠ your state** (you have a *genuine* action/command distinct from the
  observed state at the same timestep): set `ACTION_CONVENTION = "as_is"` and return
  **both** your real `state` and real `action` from `load_episode`. Nothing is
  overwritten, and the loader's delta is exactly what you want:
  **`delta = action(t+i) − state(t)`**. No code change is needed in the loader — this
  is already how it computes the target; you only need to store the two streams
  separately instead of collapsing them.

Requirements either way: **state and action must have the same dimensionality `D`**, and
`config.DELTA_MASK` (length `D`) marks which dims are deltas (arm) vs absolute (gripper).

---

## 3. What you must provide (per episode)

| Thing | Type / shape | Where you wire it in step1 |
|---|---|---|
| **observation.state** | `float32 (T, D)` | `load_episode` → `state` |
| **action** | `float32 (T, D)` (same `D`) | `load_episode` → `action` |
| **images** | `uint8 (T, H, W, 3)` **RGB** per camera | `load_episode` → `images[cam]` |
| **instruction** | one string per episode | `load_instruction` |
| **subtask** (**REQUIRED**) | non-empty intervals `[{subtask,start_frame,end_frame}]` per episode | `load_subtask_intervals` |

> **Subtasks are mandatory for this dataset.** Every episode must return a non-empty
> interval list; conversion aborts otherwise. There is **no fallback** — every timestep
> is filled from the provided intervals (internal/trailing gaps forward-fill the previous
> subtask; a leading gap back-fills the first subtask). The `subtask_annotation` column
> is the assistant target the trainer learns to predict, so it cannot be empty.

Image input can be anything — JPEG/PNG bytes, image files, or raw arrays. Decode to
`(H, W, 3) uint8`. If you decode with OpenCV (BGR), wrap frames with `_to_rgb(...)` (the
template provides it) so the stored mp4s are correctly coloured; helper
`decode_jpeg_bytes(...)` handles a list of JPEG byte-strings for you.

Camera keys in the `images` dict **must be the values of `config.CAMERA_MAP`**
(`cam_high`, `cam_left_wrist`, `cam_right_wrist`) so the trainer's vision path finds them.

---

## 4. How conversion works (given the above)

1. **step1** (you edit): for each subset, for each episode → read state/action/images/
   instruction/subtask, apply `ACTION_CONVENTION`, write a LeRobot episode (mp4 video +
   parquet), then attach the per-timestep `subtask_annotation` column.
   → one per-subset dataset under `TRAINING_DATA_ROOT`.
2. **step3** (verbatim): merge all per-subset datasets into `MERGED_REPO_ID`, building a
   global `task_index` (de-dupes instructions), copying/hardlinking the mp4s, and writing
   train/val splits.
3. **step2a** (verbatim): write `dataset_stats.json` (state/action p01/p99…).
4. **step2b** (verbatim): write `norm_stats_delta/` — `delta_mu/sigma`, `action_mu/sigma`,
   and the `(CHUNK_SIZE*D)²` `action_correlation_cholesky.npy`.
5. **step4** (verbatim): validate videos + schema + subtask column.

`run_pipeline.sh` runs step1 (all subsets) → step3 → step2a → step2b → step4.

---

## 5. What to edit vs copy

- **Edit:** `config.py` (paths, `CAMERA_MAP`, `MOTORS`/`STATE_DIM`, `DELTA_MASK`,
  `TASKS`, `ACTION_CONVENTION`, subtask locations) and `step1_convert_to_lerobot.py`
  (the four `# ===== IMPLEMENT =====` reader functions).
- **Copy / leave as-is:** `step2a_compute_norm_stats.py`, `step2b_compute_delta_stats.py`,
  `step3_merge_datasets.py`, `step4_validate_dataset.py`, `run_pipeline.sh` — they operate
  on the LeRobot *output*, not your raw files, so they are dataset-agnostic.

## 6. Run

```bash
# LeRobot v2.x env — build once from Policy/BFL_policy_01/requirements-conversion.txt
# (conda create -n bfl_convert python=3.11 -y && pip install -r ../../requirements-conversion.txt)
# NOT the v0.5+ lerobot; or reuse Policy/Pi_05/.venv (same pinned commit).
conda activate bfl_convert

# one subset, a few episodes, to validate your step1 readers
python step1_convert_to_lerobot.py my_subset_a my_subset_a_lerobot --num-episodes 5
python step4_validate_dataset.py --repo-id my_subset_a_lerobot

# full pipeline (all subsets in config.TASKS)
bash run_pipeline.sh
```

Then point the trainer at it: set `QWEN_ACTION_DATA` to `…/Training_data` and the
`Dataset_Robotwin_Subtask` reference in `action_training_config.py` to your
`MERGED_REPO_ID`. The loaders (`dataset_robotwin_action_training.py`,
`full_training_dataset.py`) already read this exact format.
