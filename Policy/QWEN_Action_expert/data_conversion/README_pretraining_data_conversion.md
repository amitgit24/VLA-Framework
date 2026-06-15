# Converting Raw Data → Qwen Pretraining Dataset Format

This README describes how to convert **raw robot / image-text data** into the
LeRobot-style layout consumed by [`src/dataset_qwen_pretraining.py`](../src/dataset_qwen_pretraining.py)
(used by `train_qwen_pretraining.py` / `scripts/run_qwen_pretraining.py`).

Pretraining mixes **three categories** of data, each sampled with its own
weight (`CAT_WEIGHTS`, overridable via `QP_cat_weights_json` etc. in
[`env/qwen_pretrain.env`](../env/qwen_pretrain.env)):

| Category dir       | Purpose                                              | Loader class             |
|---------------------|-------------------------------------------------------|---------------------------|
| `Dataset_Action/`   | Robot episodes → discretized `<bin_xxx>` action tokens | `ProcessedIterableDataset` (`dataset_type="action"`) |
| `Dataset_Subtask/`  | Robot episodes → natural-language subtask text         | `ProcessedIterableDataset` (`dataset_type="subtask"`) |
| `Dataset_web/`      | General image/text web data (captions, VQA, etc.)      | `ProcessedWebDataset` (webdataset `.tar` shards) |

All three live under one root, referenced by `QWEN_PRETRAIN_DATA` (see
[`paths.py`](../paths.py) / `paths.env`):

```
$QWEN_PRETRAIN_DATA/
├── Dataset_Action/
│   ├── Droid/                  # must match a key in ACTION_WEIGHTS (or pass --action_weights_json)
│   └── ...
├── Dataset_Subtask/
│   ├── RoboTwin/                # must match a key in SUBTASK_WEIGHTS (or pass --subtask_weights_json)
│   ├── Cobot_magic_dataset/
│   └── ...
└── Dataset_web/
    ├── Cambrian_Dataset/         # must match a key in WEB_WEIGHTS (or pass --web_weights_json)
    └── ...
```

> The sub-directory **name must match a key** in the relevant weight dict
> (`ACTION_WEIGHTS` / `SUBTASK_WEIGHTS` / `WEB_WEIGHTS` near the top of
> `create_processed_dataloader` in `dataset_qwen_pretraining.py`), or be added
> there / passed via the `*_weights_json` CLI overrides — otherwise the loader
> silently skips it.

---

## 1. `Dataset_Action/` and `Dataset_Subtask/` — robot episode datasets

Each sub-dataset directory uses the **LeRobot parquet+video layout**:

```
<dataset_name>/
├── data/
│   └── chunk_00/
│       ├── episode_000000.parquet
│       ├── episode_000001.parquet
│       └── ...
├── videos/
│   ├── observation.images.<cam_a>/
│   │   └── chunk_00/
│   │       ├── episode_000000.mp4
│   │       └── ...
│   ├── observation.images.<cam_b>/
│   │   └── chunk_00/...
│   └── ...
├── meta/
│   └── episodes.jsonl          # OPTIONAL
├── annotations/
│   └── subtask_annotations.jsonl   # Dataset_Subtask only, OPTIONAL
└── dataset_stats.json          # OPTIONAL but recommended
```

Other supported video layouts (auto-detected by `_discover_cameras`):
- **Flat**: `videos/<cam>/episode_XXXXXX.mp4`
- **Droid/Bridge style**: `videos/chunk_00/<cam>/episode_XXXXXX.mp4`

Camera directory names containing `"observation.images"` trigger the
RoboTwin-style detection path (recommended for new conversions — multiple
camera views per episode).

### 1.1 Parquet schema (one row per frame)

| Column | Type | Required | Description |
|---|---|---|---|
| `observation.state` | `list[float]` (14-dim) | recommended | proprioceptive state at this frame. RoboTwin 14-dim layout: `[6 left-arm joints, 1 left gripper, 6 right-arm joints, 1 right gripper]`. Injected into the prompt as a binned `state : ...` string. |
| `action` | `list[float]` (14-dim) | **yes** (`Dataset_Action`) | raw action command for this frame, same 14-dim layout. A `chunk_size`-length window of consecutive frames is taken starting at the sampled frame. |
| `instruction` | `str` (or `list[str]`, first used) | **yes** | natural-language task instruction, e.g. *"Pick up the bottle and place it on the pad."* |
| `subtask_annotation` | `str` or `int` | `Dataset_Subtask`: yes | short natural-language sub-step text (e.g. *"Approach the green bottle"*), OR an integer index that is looked up in `annotations/subtask_annotations.jsonl` (see below). |
| `frame_index` | `int` | recommended | frame index within the episode; used to seek the matching video frame. If absent, the loader falls back to the row's position in the parquet. |
| `episode_index`, `timestamp` | `int`, `float` | optional | bookkeeping only, not used directly by the loader. |

Episode files must be named `episode_<index>.parquet` (zero-padded, e.g.
`episode_000000.parquet`) — the numeric episode index is parsed from the
filename for the matching `.mp4` (`episode_000000.mp4`).

For `Dataset_Action`, each episode needs **≥ `chunk_size` frames**
(`chunk_size` defaults to 16 for pretraining); shorter episodes are skipped.

### 1.2 `meta/episodes.jsonl` (optional)

One JSON object per line, keyed by `episode_index`. If `"tasks"` is present
it **overrides** the per-frame `instruction` column:

```json
{"episode_index": 0, "tasks": ["Pick up the bottle and place it on the pad."]}
{"episode_index": 1, "tasks": ["Open the laptop lid."]}
```

### 1.3 `annotations/subtask_annotations.jsonl` (Dataset_Subtask, optional)

Only needed if `subtask_annotation` in the parquet is an **integer index**
rather than text:

```json
{"subtask_index": 0, "subtask": "Approach the green bottle"}
{"subtask_index": 1, "subtask": "Grasp the bottle"}
```

### 1.4 `dataset_stats.json`

Used to normalize `observation.state` (and `action` for the
`Dataset_Action` discrete-token path) to `[-1, 1]` via 1st/99th percentile
clipping, then bin to `[0, 255]` for the in-prompt `state : ...` string.

Two accepted formats:

```jsonc
// Format A — keyed by dataset directory name (recommended)
{
  "RoboTwin": {
    "state":  {"p01": [ /* 14 floats */ ], "p99": [ /* 14 floats */ ]},
    "action": {"p01": [ /* 14 floats */ ], "p99": [ /* 14 floats */ ]}
  }
}

// Format B — flat (auto-wrapped under the dataset's directory name)
{
  "state":  {"p01": [ ... ], "p99": [ ... ]},
  "action": {"p01": [ ... ], "p99": [ ... ]}
}
```

Key lookup is case-insensitive and has a special-case alias for
`R1_Lite_Dataset` ↔ `R1_lite_14d_Dataset`. If no stats are found for a
dataset, state injection / action normalization is skipped (raw values are
used) and a warning is logged.

**Computing `p01`/`p99` from your converted parquet files:**

```python
import glob, numpy as np, pandas as pd, json

files = glob.glob("<dataset_name>/data/**/*.parquet", recursive=True)
states, actions = [], []
for f in files:
    df = pd.read_parquet(f, columns=["observation.state", "action"])
    states.append(np.stack(df["observation.state"].values))
    actions.append(np.stack(df["action"].values))

states  = np.concatenate(states)   # [N, 14]
actions = np.concatenate(actions)  # [N, 14]

stats = {
    "<dataset_name>": {
        "state":  {"p01": np.percentile(states,  1, axis=0).tolist(),
                    "p99": np.percentile(states, 99, axis=0).tolist()},
        "action": {"p01": np.percentile(actions,  1, axis=0).tolist(),
                    "p99": np.percentile(actions, 99, axis=0).tolist()},
    }
}
json.dump(stats, open("<dataset_name>/dataset_stats.json", "w"), indent=2)
```

### 1.5 Action-token mapping (`Dataset_Action` only)

`Dataset_Action` samples are tokenized into discrete `<bin_xxx>` tokens via an
`action_processor` (FAST/BPE-style encoder, passed into
`create_processed_dataloader`). If you don't have one configured, place your
robot data under `Dataset_Subtask/` instead — subtask-style samples don't
require the action tokenizer and are the path used for RoboTwin today.

---

## 2. `Dataset_web/` — general image/text data

Each sub-dataset is a set of **webdataset `.tar` shards** discovered via
`find_files_fast(path, (".tar",))`. Each tar contains samples with a shared
key prefix, e.g.:

```
000001.jpg
000001.json   (or .txt)
000002.jpg
000002.json
...
```

`ProcessedWebDataset` accepts any of these per-sample text formats (checked
in priority order):

1. **ShareGPT/LLaVA conversations** — `{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}`
2. **Alpaca/Cambrian instruction-output** — `{"instruction": "...", "output": "..."}`
3. **Plain caption** — a sibling `.txt` file, or `{"caption": ...}` / `{"text": ...}` / `{"description": ...}` in the `.json`

Images must be `.jpg`/`.jpeg`/`.png`/`.webp` and are auto-resized so the
longer side ≤ 336px. Samples without a usable image are skipped.

To convert a folder of `image + caption` pairs into this format, use
`webdataset`'s `ShardWriter`:

```python
import webdataset as wds, glob, os, json

with wds.ShardWriter("Dataset_web/MyDataset/shard-%05d.tar", maxcount=10000) as sink:
    for img_path in glob.glob("raw_images/*.jpg"):
        key = os.path.splitext(os.path.basename(img_path))[0]
        caption = open(f"raw_captions/{key}.txt").read().strip()
        sink.write({
            "__key__": key,
            "jpg": open(img_path, "rb").read(),
            "json": json.dumps({"caption": caption}).encode("utf-8"),
        })
```

---

## 3. Train/val split

All loaders use a **deterministic hash split** on the parquet/tar filename
(`zlib.adler32(filename) % 100 < val_ratio*100` → val). No extra files needed
— just set `val_ratio` (default `0.15`, or `AT_val_split_ratio`/equivalent
training-config field; `0.0` disables validation).

---

## 4. Checklist for a new RoboTwin-style dataset

1. Convert raw episodes → `data/chunk_XX/episode_XXXXXX.parquet` with columns
   `observation.state`, `action`, `instruction`, `subtask_annotation`,
   `frame_index` (Section 1.1).
2. Convert raw videos → `videos/observation.images.<cam>/chunk_XX/episode_XXXXXX.mp4`
   for each camera view, matching episode numbering.
3. Compute and write `dataset_stats.json` (Section 1.4).
4. Place the folder under `Dataset_Subtask/<Name>/` (or `Dataset_Action/` if
   you have an action tokenizer configured).
5. Add `<Name>` to `SUBTASK_WEIGHTS` (or `ACTION_WEIGHTS`/`WEB_WEIGHTS`) in
   `dataset_qwen_pretraining.py`, or pass
   `QP_subtask_weights_json='{"<Name>": <weight>, ...}'` in `env/qwen_pretrain.env`.
6. Launch with `scripts/launch_qwen_pretraining.sh`.
