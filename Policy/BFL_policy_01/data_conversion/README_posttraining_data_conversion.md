# Converting Raw Data → Qwen Post-Training (Action Expert / KI) Dataset Format

This README describes how to convert **raw robot episode data** into the
layout consumed by both post-training modes:

| Mode | Script | Dataset loader | What's trained |
|---|---|---|---|
| **B — Action-only (frozen VLM)** | `src/train_action_training.py` (`AT_freeze_vlm=True`) | `src/dataset_robotwin_action_training.py` | Only the Flow-Matching action expert (FM loss). VLM frozen, no CE loss. |
| **C — KI joint training** | `src/train_full_training.py` | `src/data/full_training_dataset.py` | VLM + action expert jointly (CE loss on subtask text + FM loss on actions). |

Both modes share the **same on-disk dataset format** — a single dataset
root, passed as `--data_path` (Mode B, via `AT_data_path`, default
`$QWEN_ACTION_DATA/Robotwin`) or `--subtask_data_root` (Mode C). This is
intentional: a dataset prepared once works for either mode, and checkpoints
hand off cleanly between them (see [paths.py](../paths.py)).

```
<data_path>/
├── data/
│   └── chunk_00/
│       ├── episode_000000.parquet
│       ├── episode_000001.parquet
│       └── ...
├── videos/
│   ├── observation.images.cam_high/
│   │   └── chunk_00/
│   │       ├── episode_000000.mp4
│   │       └── ...
│   ├── observation.images.wrist_left/
│   │   └── chunk_00/...
│   └── observation.images.wrist_right/
│       └── chunk_00/...
├── dataset_stats.json          # state normalization (p01/p99)
└── norm_stats_delta/
    ├── delta_mu.npy            # [chunk_size, 14] float32
    ├── delta_sigma.npy         # [chunk_size, 14] float32
    ├── action_mu.npy           # same as delta_mu.npy (alias, legacy loader)
    ├── action_sigma.npy        # same as delta_sigma.npy (alias, legacy loader)
    └── action_correlation_cholesky.npy   # [chunk_size*14, chunk_size*14] float32
```

> Other video layouts are also auto-detected (flat `videos/<cam>/episode_XXXXXX.mp4`,
> or Droid-style `videos/chunk_00/<cam>/episode_XXXXXX.mp4`), but the
> `observation.images.<cam>/chunk_XX/episode_XXXXXX.mp4` layout above (RoboTwin
> style, multi-camera) is what the existing RoboTwin dataset and the
> Simulation_eval inference path use.

---

## 1. Parquet schema (one row per frame)

Episode files: `data/chunk_XX/episode_XXXXXX.parquet` (zero-padded numeric
episode index — the matching video is `episode_XXXXXX.mp4` under each camera
dir, same chunk).

| Column | Type | Required | Description |
|---|---|---|---|
| `observation.state` | `list[float]` (14-dim) | **yes** | proprioception at frame `t`. RoboTwin 14-dim layout: `[0..5] left-arm joints, [6] left gripper, [7..12] right-arm joints, [13] right gripper`. Used both as the in-prompt binned `state : ...` string and as the **delta reference** for the action chunk. |
| `action` | `list[float]` (14-dim) | **yes** | raw action command at frame `t`, same 14-dim layout. The training chunk is built from `action[t+1 .. t+chunk_size]`. |
| `instruction` | `str` (or `list[str]`, first used) | **yes** | natural-language task instruction, e.g. *"Grasp the block in your left arm, pass it into the right, and place it onto the blue pad."* Appended with the literal tag `[Robot subtask]` and the binned state string to form the prompt. |
| `subtask_annotation` | `str` | **yes** | short natural-language sub-step text (assistant target / KI label), e.g. *"Approach the green bottle"*. Used directly as text — no index lookup in this format (unlike the pretraining `Dataset_Subtask` path). |
| `frame_index` | `int` | recommended | frame index within the episode, used to seek the matching video frame. Falls back to the parquet row position if absent. |
| `episode_index`, `timestamp` | `int`, `float` | optional | bookkeeping only. |

**Minimum episode length:** `chunk_size + 1` frames (default `chunk_size=30`,
so **≥ 31 frames**). Shorter episodes are silently skipped.

**Action chunk construction** (identical for both modes):
```
state_t          = observation.state[t]                          # [14]
chunk_abs[i]     = action[t + 1 + i]   for i in 0..chunk_size-1   # [chunk_size, 14]

# delta_mask = [True]*6 + [False] + [True]*6 + [False]  (arm dims = delta, gripper dims = absolute)
target[i, d] = chunk_abs[i, d] - state_t[d]   if delta_mask[d] is True   (arm joints)
             = chunk_abs[i, d]                 if delta_mask[d] is False (grippers, absolute 0/1)

normalized[i, d] = (target[i, d] - delta_mu[i, d]) / delta_sigma[i, d]
```
`normalized` is what the flow-matching action expert regresses against
(`continuous_actions` in the collated batch).

---

## 2. `dataset_stats.json` — proprioceptive state normalization

Used to normalize `observation.state` to `[-1, 1]` via 1st/99th percentile
clipping, then bin to integers `[0, 255]` for the in-prompt `state : ...`
string (so the VLM sees a compact discrete representation of the robot pose).

```jsonc
{
  "Robotwin": {
    "state": {
      "p01": [ /* 14 floats — 1st percentile per dim */ ],
      "p99": [ /* 14 floats — 99th percentile per dim */ ]
    }
  }
}
```

The top-level key should match the dataset directory's basename
(case-insensitive fallback exists). If `dataset_stats.json` is absent or has
no `"state"` entry, the raw (unbinned) state is dropped from the prompt.

Compute it from your converted parquet files:

```python
import glob, json, numpy as np, pandas as pd

files = glob.glob("<data_path>/data/**/*.parquet", recursive=True)
states = np.concatenate([
    np.stack(pd.read_parquet(f, columns=["observation.state"])["observation.state"].values)
    for f in files
])  # [N, 14]

stats = {
    "Robotwin": {  # use your dataset directory's basename here
        "state": {
            "p01": np.percentile(states, 1, axis=0).tolist(),
            "p99": np.percentile(states, 99, axis=0).tolist(),
        }
    }
}
json.dump(stats, open("<data_path>/dataset_stats.json", "w"), indent=2)
```

---

## 3. `norm_stats_delta/` — action normalization + noise correlation

These five files calibrate the flow-matching action expert: per-(timestep,
dim) mean/std for z-scoring the delta+absolute action targets, and a
Cholesky factor for correlated training-time noise (rectified-flow sampler).

### Option A — adapt the existing tool

[`tools/correlation_analysis/compute_per_embodiment_cholesky.py`](../tools/correlation_analysis/compute_per_embodiment_cholesky.py)
implements exactly the algorithm above for RoboTwin/Cobot/Split_aloha. For a
new dataset already in the canonical 14-dim RoboTwin convention
(`action` column, gripper `0=closed`/`1=open`), add its name to `DATASETS`
and point `--root` at its parent directory, then run:

```bash
python tools/correlation_analysis/compute_per_embodiment_cholesky.py \
    --root /path/to/parent_dir \
    --datasets <YourDatasetName> \
    --chunk_size 30 --stride 5 --no_plots
```

This writes `Sigma.npy`, `cholesky.npy`, `delta_mu.npy`, `delta_sigma.npy`,
`meta.json` to `tools/correlation_analysis/<YourDatasetName>/`, **and mirrors**
`delta_mu.npy`, `delta_sigma.npy`, `action_mu.npy`, `action_sigma.npy`,
`action_correlation_cholesky.npy` into
`<parent_dir>/<YourDatasetName>/norm_stats_delta/` — i.e. directly into your
dataset root, ready to use.

### Option B — standalone script (any 14-dim dataset)

If your action column doesn't follow the RoboTwin gripper convention, or you
don't want to touch the shared tool, compute the same statistics directly:

```python
import glob, json, numpy as np, pandas as pd

CHUNK_SIZE = 30
DELTA_MASK = np.array([True]*6 + [False] + [True]*6 + [False], dtype=bool)  # 14-dim
SHRINK_BETA = 0.5

files = sorted(glob.glob("<data_path>/data/**/*.parquet", recursive=True))

targets = []
for f in files:
    df = pd.read_parquet(f, columns=["action"])
    actions = np.stack(df["action"].values).astype(np.float32)  # [T, 14]
    T = len(actions)
    for t in range(0, T - CHUNK_SIZE, 5):  # stride=5
        state = actions[t]
        chunk_abs = actions[t + 1 : t + 1 + CHUNK_SIZE]
        target = chunk_abs.copy()
        target[:, DELTA_MASK] -= state[None, DELTA_MASK]
        targets.append(target)

targets = np.stack(targets).astype(np.float32)  # [N, chunk_size, 14]

delta_mu = targets.mean(axis=0)                         # [chunk_size, 14]
delta_sigma = np.maximum(targets.std(axis=0), 1e-6)     # [chunk_size, 14]

# Fix gripper dims to mu=0.5, sigma=0.5 (symmetric z-score: closed=-1, open=+1)
gripper_dims = np.where(~DELTA_MASK)[0]
delta_mu[:, gripper_dims] = 0.5
delta_sigma[:, gripper_dims] = 0.5

z = (targets - delta_mu[None]) / delta_sigma[None]
flat = z.reshape(z.shape[0], -1)
Sigma = np.cov(flat, rowvar=False).astype(np.float32)

# Raw Cholesky — load_stats(shrink_beta=0.5) applies shrinkage exactly once
Sigma_raw = Sigma + 1e-6 * np.eye(Sigma.shape[0], dtype=np.float32)
L_raw = np.linalg.cholesky(Sigma_raw).astype(np.float32)

import os
out_dir = "<data_path>/norm_stats_delta"
os.makedirs(out_dir, exist_ok=True)
np.save(f"{out_dir}/delta_mu.npy", delta_mu)
np.save(f"{out_dir}/delta_sigma.npy", delta_sigma)
np.save(f"{out_dir}/action_mu.npy", delta_mu)
np.save(f"{out_dir}/action_sigma.npy", delta_sigma)
np.save(f"{out_dir}/action_correlation_cholesky.npy", L_raw)
```

> `chunk_size` must be **30** to match `FlowMatchingActionExpert(chunk_size=30, ...)`
> in both `train_action_training.py` and `train_full_training.py`. If you
> change `chunk_size`, update it consistently in the stats computation, the
> dataset's `chunk_size=` argument, and the action expert constructor.

If `norm_stats_delta/{delta_mu,delta_sigma}.npy` are missing or have fewer
than `chunk_size` timesteps, both loaders log a warning/error and either skip
normalization (Mode B) or refuse to start (Mode C — FM training without valid
stats is mathematically invalid).

---

## 4. Train/val split

Both loaders use a **deterministic hash split** on the parquet filename
(`zlib.adler32(filename) % 100 < val_ratio*100` → val). No extra files
needed — set `val_ratio` (`AT_val_split_ratio` for Mode B, default `0.0` =
no validation).

---

## 5. Checklist for a new RoboTwin-style post-training dataset

1. Convert raw episodes → `data/chunk_XX/episode_XXXXXX.parquet`, ≥31 frames
   each, with columns `observation.state`, `action`, `instruction`,
   `subtask_annotation`, `frame_index` (Section 1).
2. Convert raw videos → `videos/observation.images.<cam>/chunk_XX/episode_XXXXXX.mp4`
   for each camera, matching episode numbering.
3. Compute and write `dataset_stats.json` (Section 2).
4. Compute and write `norm_stats_delta/{delta_mu,delta_sigma,action_mu,action_sigma,action_correlation_cholesky}.npy`
   (Section 3).
5. Point `AT_data_path` (Mode B, [`env/action_training.env`](../env/action_training.env))
   and/or `subtask_data_root` (Mode C, [`env/full_training.env`](../env/full_training.env))
   at `<data_path>`.
6. Launch with `scripts/launch_action_training.sh` (Mode B) or the Mode C
   equivalent.
