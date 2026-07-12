# Dataset — Data Generation & Collection Guide

This document is the **step-by-step guideline** for producing training data for the
models in this repo (`Policy/BFL_policy_01` and the pi05 model). It is written for
someone new to robot data collection.

All data is stored in the **LeRobot v2 format** (`codebase_version` `v2.1`), the same
format consumed by the training pipelines here.

> The actual data used in the training is **not stored in git** (it is large and is transferred separately
> via SSD / Hugging Face). Only this folder skeleton and README are tracked, so the
> expected layout stays clear. Place real data into the matching folders described in
> [Step 4](#step-4--where-to-place-the-data).

**Contents**
1. [What data we need & how to collect it](#step-1--what-data-we-need--how-to-collect-it)
2. [The LeRobot v2 format — what is stored where](#step-2--the-lerobot-v2-format--what-is-stored-where)
3. [Collecting teleoperation data directly into LeRobot v2](#step-3--collecting-teleoperation-data-directly-into-lerobot-v2)
4. [Where to place the data](#step-4--where-to-place-the-data)
5. [Using the collected data to train pi05 (single-arm)](#step-5--using-the-collected-data-to-train-pi05-single-arm)
6. [Folder layout reference](#folder-layout-reference)

---

## Step 1 — What data we need & how to collect it

Every episode is **one demonstration of one task** (e.g. *"pick up the bottle"*),
recorded as a synchronized stream of frames. At each frame (timestep) we capture:

| Field | Dual-arm robot | Single-arm robot | Notes |
|-------|----------------|------------------|-------|
| **Images** | 3 cameras: 3rd-person (`cam_high`), left wrist (`cam_left_wrist`), right wrist (`cam_right_wrist`) | 2 cameras: 3rd-person (`cam_high`), wrist (`cam_wrist`) | RGB, captured at the same instant the state is read |
| **Language instruction** | one natural-language sentence describing the task | same | e.g. *"Pick up the smooth bottle and keep it upright on the table."* |
| **State (proprioception)** | 14-dim: per arm → 6 joint angles + 1 gripper | 7-dim: 6 joint angles + 1 gripper | Read from the **follower** arm at the moment the image is captured |
| **Action** | 14-dim (same layout as state) | 7-dim | The **leader** arm command: joint angles, or end-effector delta (Euler/quaternion) |
| **Subtask** *(optional)* | one short phrase per frame (e.g. *"reach for bottle"*) | same | **Only needed for `BFL_policy_01`.** **Not used by pi05** — skip it entirely if you are only collecting for pi05 |

### Leader / follower (where state vs. action come from)

In a teleoperation rig there are two robots:

- **Leader** — the arm the human moves by hand. Its joint readings are recorded as the
  **action** (the command we want the policy to learn to output).
- **Follower** — the arm that mirrors the leader and physically does the task. Its joint
  readings are recorded as the **state / proprioception**, and the cameras observe the
  follower's workspace.

So at each frame: *read follower → state*, *read leader → action*, *capture cameras →
images*, all at the same timestamp.

### The collection process (overview)

1. **Set up the scene** for one task (objects, lighting, camera positions fixed).
2. **Write the instruction** — one clear sentence per task. Keep it consistent across all
   episodes of that task.
3. **Teleoperate**: a human moves the leader arm; the follower mirrors it. Cameras + both
   arms are sampled together at a fixed rate (**30 fps** — see Step 3).
4. **Record many episodes** per task (more demonstrations + more scene variation = better
   policy). Vary object positions, distractors, and lighting between episodes.
5. **(Optional — BFL_policy_01 only) Annotate subtasks** — label each frame with the
   current sub-step. This can be done live or as a post-step over the recorded episode.
   **Skip this step entirely for pi05.**
6. **Validate** each episode (no dropped frames, state/action/images aligned, instruction
   set) before moving on.

---

## Step 2 — The LeRobot v2 format — what is stored where

A LeRobot v2 dataset is a single folder. Tabular data (state, action, indices) lives in
**Parquet** files, images live as **MP4 videos** (one video per camera per episode), and
all bookkeeping lives in **`meta/`**. The on-disk layout is **identical for single-arm and
dual-arm** robots — only the *shapes* and *camera keys* inside differ.

```
<dataset_name>/
├── data/
│   └── chunk-000/
│       ├── episode_000000.parquet      # per-frame table for episode 0
│       ├── episode_000001.parquet
│       └── ...
├── videos/
│   └── chunk-000/
│       ├── observation.images.cam_high/
│       │   ├── episode_000000.mp4       # 3rd-person view, episode 0
│       │   └── ...
│       ├── observation.images.cam_left_wrist/   # dual-arm
│       │   └── ...
│       └── observation.images.cam_right_wrist/  # dual-arm
│                                                # (single-arm: just cam_high + cam_wrist)
└── meta/
    ├── info.json            # schema: fps, features, shapes, camera keys, paths, splits
    ├── tasks.jsonl          # one line per task: {"task_index", "task": "<instruction>"}
    ├── episodes.jsonl       # one line per episode: {"episode_index", "tasks", "length"}
    └── episodes_stats.jsonl # per-episode min/max/mean/std statistics
```

> Episodes are grouped into **chunks** of up to `chunks_size` (1000) episodes. Episode 0–999
> live in `chunk-000`, 1000–1999 in `chunk-001`, etc.

### What each file contains

**`data/chunk-XXX/episode_NNNNNN.parquet`** — one row per frame. Columns:

| Column | Type | Meaning |
|--------|------|---------|
| `observation.state` | `float32[D]` | proprioception (D = 14 dual / 7 single) |
| `action` | `float32[D]` | leader command, same layout as state |
| `timestamp` | `float32` | seconds since episode start |
| `frame_index` | `int64` | frame number within the episode (0-based) |
| `episode_index` | `int64` | which episode this row belongs to |
| `index` | `int64` | global frame index across the whole dataset |
| `task_index` | `int64` | links to the instruction in `meta/tasks.jsonl` |
| `subtask_annotation` *(optional)* | `string` | per-frame subtask label — **only for `BFL_policy_01`; omit the column entirely for pi05** |

> Note: the **instruction is not stored in the Parquet** — only `task_index`. The actual
> sentence is looked up from `meta/tasks.jsonl`. This is the standard LeRobot convention.

**`videos/chunk-XXX/observation.images.<cam>/episode_NNNNNN.mp4`** — the camera stream for
that episode, one MP4 per camera. Frame *t* of the video corresponds to row *t* of the
Parquet. Stored as **H.264 / yuv420p RGB**.

**`meta/info.json`** — the schema for the whole dataset. Key fields:
`codebase_version` (`v2.1`), `robot_type` (e.g. `aloha`), `fps`, `total_episodes`,
`total_frames`, `splits` (train/val ranges), `data_path` / `video_path` templates, and the
full `features` block (dtype, shape and joint `names` for state/action; resolution and
codec for each camera).

**State / action dimension layout (dual-arm, 14-dim):**
```
[ left_joint1..6, left_gripper,  right_joint1..6, right_gripper ]
```
Single-arm is the first 7 of these: `[ joint1..6, gripper ]`.

### Extra files produced for training (not part of base LeRobot)

The training pipelines here also expect normalization stats alongside the dataset:

- `dataset_stats.json` — global p01/p99 (and min/max) for state & action.
- `norm_stats_delta/` — `delta_mu/sigma`, `action_mu/sigma`, and
  `action_correlation_cholesky.npy` (used by `BFL_policy_01` for correlated-noise flow
  matching).

These are **generated by the conversion scripts**, not collected — see
`Policy/BFL_policy_01/data_conversion/` (steps `2a` / `2b`).

---

## Step 3 — Collecting teleoperation data directly into LeRobot v2

Record straight into the LeRobot v2 format — no separate conversion step.

### Set up the collection environment (one time)

From the `Dataset/` folder:

```bash
conda create -n lerobot_collect python=3.10 -y
conda activate lerobot_collect
pip install -r requirements-data-collection.txt
```

> ⚠️ **Keep LeRobot pinned to `0.1.0`.** The trainers here read the **v2.1** format
> (`lerobot.common.*`). Newer LeRobot (`lerobot.datasets`, v0.5+/v3) writes an
> **incompatible** layout this repo cannot load. Hardware-specific extras (ALOHA /
> Dynamixel / Feetech / RealSense) are listed, commented, inside
> [`requirements-data-collection.txt`](requirements-data-collection.txt) — uncomment the
> ones matching your rig and re-run the install.

You record by writing a **small Python script** that drives your teleop loop and hands each
frame to LeRobot's `LeRobotDataset` API. It works for **any** robot — there is no dependency
on a built-in robot config.

The API has exactly three calls:

| Call | When | What it does |
|---|---|---|
| `LeRobotDataset.create(...)` | once, at start | makes the empty dataset + declares the schema (dims, cameras) |
| `ds.add_frame(frame)` | every timestep | buffers one synchronized frame (state, action, images, task) |
| `ds.save_episode()` | once per episode | writes that episode's Parquet + MP4 and updates `meta/` |

### B.0 — Understand what each field is (read this first)

At every timestep you record four things (all captured at the **same instant**):

| Field in the frame | Where it comes from | Format you must pass |
|---|---|---|
| `observation.state` | **follower** arm joint readings (proprioception) | `np.float32` array, shape `(D,)` |
| `action` | **leader** arm joint readings (the command to learn) | `np.float32` array, shape `(D,)` |
| `observation.images.<cam>` | each camera frame | `np.uint8` image, `(H,W,3)` (or `(3,H,W)`) |
| `task` | your language instruction (a plain sentence) | `str`, e.g. `"pick up the bottle"` |

- **`D` is your robot's dimension:** a true 6-DoF arm + gripper → **`D = 7`** (this repo's
  single-arm default). A low-cost 5-joint arm + gripper (SO-100/Koch/…) → **`D = 6`**. Keep
  `state` and `action` the **same** length and order (`[joint1..jointN, gripper]`).
- **Camera keys:** single-arm uses `cam_high` (3rd-person) and `cam_wrist`. Use exactly these
  names — pi05's single-arm config expects them (Step 5.2). If you have no wrist camera,
  record only `cam_high` and drop the `wrist` line in the pi05 config later.
- **Leader vs follower:** you (human) move the **leader**; the **follower** mirrors it and
  does the task; the cameras watch the follower. *state = follower, action = leader* (Step 1).
- **The instruction is the same sentence on every frame** of an episode; keep it identical
  across all episodes of the same task so the model learns one consistent phrasing.

### B.1 — What you must provide (three hardware functions)

The script below is complete **except** for three small functions only you can write, because
they depend on your specific hardware SDK. You fill in how to read your devices:

1. `read_follower()` → returns the follower joint vector as `np.float32` shape `(D,)`.
2. `read_leader()` → returns the leader joint vector as `np.float32` shape `(D,)`.
3. `read_cameras()` → returns `{"cam_high": rgb, "cam_wrist": rgb}` as `np.uint8` `(H,W,3)`.

For USB cameras, OpenCV (`cv2.VideoCapture`) covers `read_cameras()`. For the arms, use your
motor SDK (Dynamixel/Feetech/RealSense/your vendor API) to read joint positions.

### B.2 — The collection script (copy, then fill the three functions)

```python
# collect_single_arm.py  —  run in the `lerobot_collect` env
import time
import threading
import numpy as np
import cv2  # for USB cameras; swap for your camera SDK if different
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

# ── EDIT THESE ───────────────────────────────────────────────────────────────
REPO_ID   = "my_single_arm"     # becomes the pi05 repo_id (Step 5). No spaces.
FPS       = 30                   # sampling rate (this project uses 30)
D         = 7                    # 7 = 6-DoF arm + gripper; use 6 for a 5-joint arm
H, W      = 480, 640            # camera resolution you will capture
NUM_EPISODES    = 50
INSTRUCTION     = "pick up the bottle and keep it upright"
MOTORS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"]  # len == D
CAMERAS = ["cam_high", "cam_wrist"]   # drop "cam_wrist" if you have no wrist cam
# ─────────────────────────────────────────────────────────────────────────────

# ---- 1) create the dataset (writes to ~/.cache/huggingface/lerobot/<REPO_ID>) ----
# NOTE: shapes MUST be tuples, not lists — LeRobot 0.1.0 validates the frame with a strict
# tuple comparison, so "shape": [7] fails but "shape": (7,) passes.
features = {
    "observation.state": {"dtype": "float32", "shape": (D,), "names": MOTORS},
    "action":            {"dtype": "float32", "shape": (D,), "names": MOTORS},
}
for cam in CAMERAS:
    features[f"observation.images.{cam}"] = {
        "dtype": "video", "shape": (3, H, W), "names": ["channels", "height", "width"],
    }

ds = LeRobotDataset.create(
    repo_id=REPO_ID,
    fps=FPS,
    robot_type="single_arm_6dof_gripper",
    features=features,
    use_videos=True,          # store cameras as MP4 (pi05 reads this directly)
    # root=... omitted on purpose → uses the LeRobot cache, where pi05 looks (Step 5.1)
)

# ---- 2) YOUR hardware functions — fill these in ----
def read_follower() -> np.ndarray:
    # return the follower joint positions, e.g. from your motor SDK
    raise NotImplementedError
    # return np.asarray(my_follower.read_positions(), dtype=np.float32)  # shape (D,)

def read_leader() -> np.ndarray:
    # return the leader joint positions (what the human is commanding)
    raise NotImplementedError
    # return np.asarray(my_leader.read_positions(), dtype=np.float32)    # shape (D,)

caps = {cam: cv2.VideoCapture(i) for i, cam in enumerate(CAMERAS)}  # i = camera index
def read_cameras() -> dict:
    out = {}
    for cam, cap in caps.items():
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"camera {cam} read failed")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)     # OpenCV is BGR → convert to RGB
        out[cam] = cv2.resize(rgb, (W, H)).astype(np.uint8)   # (H, W, 3) uint8
    return out

# ---- 3) record episodes at a fixed rate (free-running length) ----
# Each episode records continuously — there is NO fixed duration. You press Enter
# to START, the loop captures frames at ~FPS Hz until you press Enter AGAIN to STOP
# that episode; it is then saved and the next episode begins. A background thread
# watches stdin for the stop Enter so the capture loop never blocks.
dt = 1.0 / FPS

def wait_for_enter(stop_event: threading.Event) -> None:
    input()                 # blocks in this thread until the operator hits Enter
    stop_event.set()        # signal the capture loop to stop this episode

for ep in range(NUM_EPISODES):
    input(f"\nEpisode {ep}: set up the scene, then press Enter to START recording...")
    print("  recording… press Enter again to STOP and save this episode")

    stop_event = threading.Event()
    threading.Thread(target=wait_for_enter, args=(stop_event,), daemon=True).start()

    while not stop_event.is_set():         # record until the operator presses Enter
        t0 = time.time()
        frame = {
            "observation.state": read_follower().astype(np.float32),   # (D,)
            "action":            read_leader().astype(np.float32),      # (D,)
            "task":              INSTRUCTION,                           # the instruction
        }
        frame.update({f"observation.images.{c}": img for c, img in read_cameras().items()})
        ds.add_frame(frame)
        time.sleep(max(0.0, dt - (time.time() - t0)))   # hold ~FPS Hz
    ds.save_episode()          # writes this episode to disk
    print(f"saved episode {ep}")

print("Done →", ds.root)
```

**Key rules the script obeys (so validation passes):**
- Feature `shape` values are **tuples** (`(D,)`, `(3, H, W)`) — lists like `[D]` fail
  LeRobot 0.1.0's strict shape check.
- `observation.state` and `action` are `float32` with shape exactly `(D,)`.
- Each camera value is `uint8` `(H,W,3)` and its feature shape is declared `(3, H, W)`.
- `task` is a **key inside the frame** (a string) — LeRobot converts it to `task_index` and
  writes the sentence into `meta/tasks.jsonl` for you.
- Do **not** add `timestamp`/`frame_index`/`episode_index`/`index`/`task_index` — LeRobot
  fills those automatically.

### B.3 — Run it, and where the data lands

```bash
conda activate lerobot_collect
python collect_single_arm.py
```

Because `root=` is omitted, the dataset is written to the LeRobot cache:
```
~/.cache/huggingface/lerobot/my_single_arm/
├── data/chunk-000/episode_000000.parquet ...
├── videos/chunk-000/observation.images.cam_high/episode_000000.mp4 ...
└── meta/{info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl}
```
This is exactly where pi05 looks (Step 5.1), so no copying is needed. Record **many episodes
per task** and vary object positions / lighting between them — more, more-varied demos = a
better policy.

> **Collect more later:** to add episodes to an existing dataset, load it instead of
> creating it (`ds = LeRobotDataset("my_single_arm")`) and continue calling
> `add_frame` / `save_episode`.

> **Codec (important — LeRobot 0.1.0 writes AV1 by default):** `use_videos=True` encodes the
> cameras to MP4, but the default codec is **SVT-AV1**, which several decoders here cannot
> read (the `BFL_policy_01` scripts use decord/OpenCV, which fail on AV1). The safe, universal
> choice is **H.264**. Check what you produced and re-encode if needed:
> ```bash
> # check one file's codec (expect: h264; if it says av1, re-encode)
> ffprobe -v error -select_streams v:0 -show_entries stream=codec_name -of csv=p=0 \
>   ~/.cache/huggingface/lerobot/my_single_arm/videos/chunk-000/observation.images.cam_high/episode_000000.mp4
>
> # re-encode every MP4 in the dataset to H.264 in place
> cd ~/.cache/huggingface/lerobot/my_single_arm
> find videos -name '*.mp4' | while read f; do
>   ffmpeg -y -i "$f" -c:v libx264 -pix_fmt yuv420p "$f.h264.mp4" && mv "$f.h264.mp4" "$f"
> done
> ```

### Adding subtask labels — optional, BFL_policy_01 only

> **pi05 does not use subtasks — skip this whole section if you are collecting for pi05.**

The base `LeRobotDataset` schema above does **not** include a `subtask_annotation`
column. Only if you are collecting for `BFL_policy_01`, add it as a per-frame string —
declare it in `features` as `{"dtype": "string", "shape": [1], "names": None}` and pass a
`"subtask_annotation"` key in each `add_frame` call, or add it in a small post-processing
pass that writes the column into each episode's Parquet. The conversion scripts in
`Policy/BFL_policy_01/data_conversion/your_data_lerobot/` show how the subtask column is
written.

### A note on RoboTwin / simulation data

The large existing dataset in this repo came from **RoboTwin (simulation)** HDF5 episodes,
converted into LeRobot v2 by the scripts in
`Policy/BFL_policy_01/data_conversion/robotwin_data_lerobot/` (run in the `openpi` env).
If you are starting from raw HDF5 / a non-LeRobot source rather than live teleop, use those
conversion scripts instead of recording — the end result (the layout in Step 2) is the same.

---

## Step 4 — Where to place the data

Final, **training-ready** LeRobot datasets go under:

```
Dataset/converted_data/Training_data/<dataset_name>/
```

For example, the current dual-arm RoboTwin dataset lives at
`Dataset/converted_data/Training_data/Dataset_Robotwin_Subtask/`.

Guidelines:

- **One dataset folder = one embodiment.** Keep all episodes for a robot/embodiment inside
  a single LeRobot dataset folder (multiple tasks can share it via `task_index`).
- **Name it descriptively**, e.g. `Dataset_<source>_<arm>_<variant>`. ⚠️ For
  `BFL_policy_01`, **do not name the folder exactly `Robotwin`** — the loader has a legacy
  RGB↔BGR channel swap gated on that name. Use `Dataset_Robotwin_Subtask` or similar.
- **Point the trainer at it** via the `QWEN_ACTION_DATA` path (see the policy README). That
  variable should point to a directory containing **only** finished embodiment folders — do
  not leave per-task conversion intermediates next to it.
- **Raw / pre-conversion data** (e.g. RoboTwin HDF5) goes under
  `Dataset/raw_data/` and converted intermediates under `Dataset/converted_data/_intermediate/`
  — keep these separate from `Training_data/`.

---

## Step 5 — Using the collected data to train **pi05** (single-arm)

Step 4's `QWEN_ACTION_DATA` / `norm_stats_delta/` path is for **`BFL_policy_01`**.
**pi05 loads data differently** — this step bridges a dataset you collected above
(or converted) into a pi05 fine-tune. Assume a single-arm rig (7-dim, cameras
`cam_high` + `cam_wrist`), collected via Step 3.

> Full pi05 details live in [`Policy/Pi_05/README.md`](../Policy/Pi_05/README.md)
> (§1 env, §2.6 single-arm pipeline). This step is only the data hand-off.

### 5.1 pi05 finds datasets by `repo_id` in the LeRobot cache — not by folder path
The pi05 trainer calls `LeRobotDataset(repo_id)` with **no root path**, so it reads
from the LeRobot cache home:

```
~/.cache/huggingface/lerobot/<repo_id>/       # = $HF_LEROBOT_HOME/<repo_id>
```

A dataset sitting only in `Dataset/converted_data/Training_data/<name>/` will **not**
be found (pi05 would try to download `<repo_id>` from the Hub and fail). Two ways to
fix this — pick one:

- **Record straight into the cache (default in the Step 3 script)** — the collection
  script sets `REPO_ID="my_single_arm"` and omits `root=` in `LeRobotDataset.create(...)`,
  so LeRobot writes to `~/.cache/huggingface/lerobot/my_single_arm/` automatically. Nothing
  else to do — use the **same** string as the pi05 `repo_id` (Step 5.2).
- **Or symlink an existing collected folder into the cache** (if you recorded elsewhere):
  ```bash
  mkdir -p ~/.cache/huggingface/lerobot
  ln -s "$PWD/Dataset/converted_data/Training_data/Dataset_MyArm" \
        ~/.cache/huggingface/lerobot/my_single_arm
  ```
  Here `my_single_arm` is the **`repo_id`** pi05 will use — it must match exactly.

> pi05 reads MP4 (video-mode) LeRobot datasets directly — no need to convert video
> → image mode. Just confirm the MP4s are **H.264** (see the codec note in Step 3);
> re-encode if they are AV1.

### 5.2 Point a pi05 train config at your `repo_id`
pi05 ships single-arm configs. In
[`Policy/Pi_05/src/openpi/training/config.py`](../Policy/Pi_05/src/openpi/training/config.py)
open `pi05_single_arm_full` (or `_lora`) and set:
- `repo_id="my_single_arm"` — must equal the cache folder name from §5.1;
- the **RepackTransform** so its `"base"`/`"wrist"` map to your camera columns. The
  defaults already match the single-arm collection convention
  (`base → observation.images.cam_high`, `wrist → observation.images.cam_wrist`);
  delete the `"wrist"` line if you recorded no wrist camera.

Confirm your `observation.state` / `action` are width **7**. (fps may differ from the
project's 30 — pi05 just needs it consistent inside the dataset; it derives the action
horizon from `meta/info.json`'s `fps`.)

### 5.3 Compute pi05 norm stats (this is pi05's own stats file, not `norm_stats_delta/`)
```bash
cd Policy/Pi_05
GIT_LFS_SKIP_SMUDGE=1 uv sync          # once, builds .venv (see Pi_05 README §1)
.venv/bin/python scripts/compute_norm_stats.py pi05_single_arm_full
# → writes assets/pi05_single_arm_full/my_single_arm/norm_stats.json
```
The folder name **must** be `assets/<train_config_name>/<repo_id>/` or training fails
with "Norm stats not found".

### 5.4 Train
```bash
cd Policy/Pi_05
bash finetune.sh pi05_single_arm_full my_run_001 0     # <config> <exp_name> <gpu_ids>
```
Checkpoints land in `Policy/Pi_05/checkpoints/pi05_single_arm_full/my_run_001/<step>/`.

### 5.5 Deploy (not RoboTwin)
pi05's `eval.sh` is the RoboTwin **dual-arm simulator** and does not apply to a real
single-arm robot. Serve the checkpoint from your own robot loop via `policy.infer(obs)`
(feed `cam_high`/`cam_wrist` + the 7-dim state; apply the returned 7-dim action).
See `Policy/Pi_05/examples/simple_client/`.

---

## Folder layout reference

```
Dataset/
├── raw_data/
│   └── RAW ROBOTWIN DATA/
│       ├── <task_name>/              # one folder per task (e.g. handover_block, lift_pot)
│       │   ├── data/                 # raw episode data
│       │   ├── subtask/              # subtask annotations
│       │   ├── _traj_data/           # trajectory data
│       │   └── video/                # recorded videos
│       └── Subtask_data/
│           └── <task_name>/
│
└── converted_data/
    ├── Training_data/                # ← FINAL training-ready LeRobot v2 datasets (Step 4)
    │   └── <dataset_name>/           #   e.g. Dataset_Robotwin_Subtask/
    │       ├── data/  videos/  meta/
    │       ├── dataset_stats.json
    │       └── norm_stats_delta/
    ├── _intermediate/                # per-task conversion intermediates (disposable)
    └── Project_data/
        ├── Pre-Training_dataset/
        │   ├── Dataset_Action/       # action pre-training data
        │   ├── Dataset_Subtask/      # subtask pre-training data
        │   └── Dataset_web/          # web image datasets (Cambrian, OpenImages, Pixmo, ...)
        └── Post-Training_dataset/
            └── RoboTwin/             # RoboTwin post-training data
```

Each empty leaf folder keeps a `.gitkeep` placeholder so the structure is preserved in git.
Replace/fill them with the real data after collecting or copying from the SSD.

---

### Quick reference: which conda env?

| Task | Env |
|------|-----|
| Recording into LeRobot v2 (new teleop data) | `lerobot_collect` — created from [`requirements-data-collection.txt`](requirements-data-collection.txt) (LeRobot **0.1.0**) |
| Converting raw data → LeRobot v2 **for BFL_policy_01** | `openpi` — the BFL converter env; see [`Policy/BFL_policy_01/data_conversion/`](../Policy/BFL_policy_01/data_conversion/) |
| Converting raw data → LeRobot v2 **for pi05** | `Policy/Pi_05/.venv` (built by `uv sync`) — see [`Policy/Pi_05/examples/`](../Policy/Pi_05/examples/) |
| Training / validating **`BFL_policy_01`** | `qwen3vl` |
| Training **pi05** (norm stats + finetune) | `Policy/Pi_05/.venv` — built by `uv sync` (see [Pi_05 README §1](../Policy/Pi_05/README.md)); **not** `qwen3vl` |

> **Collection vs. conversion — which env?** *Recording* new teleop data uses
> `lerobot_collect`. *Converting* an existing raw source (e.g. RoboTwin HDF5) is done by
> the **target policy's own converter**, in that policy's env — `openpi` for
> BFL_policy_01, the `Pi_05/.venv` for pi05. The env name differs by tool/policy, but they
> all produce the **same LeRobot v2.1 on-disk layout** (Step 2), so any of them is loadable
> by the trainers here. (LeRobot **0.1.0** is the package version that writes the v2.1
> format; "LeRobot v2.x" elsewhere in the repo refers to that same on-disk format.)
