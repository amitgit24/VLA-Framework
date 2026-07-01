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

**Yes — LeRobot provides the recording tooling.** You do not have to convert from a raw
format if you record straight into LeRobot v2.

### Set up the collection environment (one time)

You do **not** need the `openpi` env — that env is only used here because it happens to
contain the right LeRobot version. For a clean, reproducible setup that works for everyone,
create a dedicated env from the pinned requirements file in this folder
([`requirements-data-collection.txt`](requirements-data-collection.txt)):

```bash
# from the Dataset/ folder
conda create -n lerobot_collect python=3.10 -y
conda activate lerobot_collect
pip install -r requirements-data-collection.txt
```

> ⚠️ **The LeRobot version is pinned to `0.1.0` on purpose.** The trainers here read the
> **v2.1** format (the `lerobot.common.*` API). Newer LeRobot (`lerobot.datasets`,
> v0.5+/v3 format) writes an **incompatible** layout that this repo cannot load. Do not
> unpin it. Hardware-specific extras (ALOHA / Dynamixel / Feetech / RealSense) are listed,
> commented, inside the requirements file — uncomment the ones matching your rig.

Once the env exists, there are two ways to record:

### Option A — the built-in `control_robot.py` record script (recommended)

#### What it is (plain language)
`control_robot.py` is a **ready-made program that ships with LeRobot**. You run one command
and it does the whole data-collection session for you: it teleoperates the robot (you move
the leader arm by hand, the follower copies it), reads the cameras and both arms in sync,
and writes a complete, training-ready LeRobot v2 dataset (Parquet + MP4 + `meta/`). You do
not write any code. This is the recommended path **if your robot is one LeRobot already
knows about** (see the table below).

#### Which robots can it be used for?
The `--robot.type=<name>` you pass must be a robot LeRobot 0.1.0 has a built-in config for.
The pinned version supports exactly these (verified in the installed package):

| `--robot.type` | Arms | Motors → **state/action dim** | Hardware family | Extras to install |
|---|---|---|---|---|
| `so100` | single | 5 arm joints + gripper → **6-dim** | Feetech (low-cost SO-100) | `lerobot[feetech]==0.1.0` |
| `so101` | single | 5 arm joints + gripper → **6-dim** | Feetech (SO-101) | `lerobot[feetech]==0.1.0` |
| `koch` | single | 5 arm joints + gripper → **6-dim** | Dynamixel (Koch v1.1) | `lerobot[dynamixel]==0.1.0` |
| `moss` | single | 5 arm joints + gripper → **6-dim** | Feetech (Moss v1) | `lerobot[feetech]==0.1.0` |
| `koch_bimanual` | dual | 2×(5+gripper) → **12-dim** | Dynamixel | `lerobot[dynamixel]==0.1.0` |
| `aloha` | dual | **14-dim** (6 joints + gripper per arm) | Dynamixel (ALOHA/Trossen) | `lerobot[aloha]==0.1.0` |
| `stretch` | mobile + arm | robot-specific | Hello-Robot Stretch | `lerobot[stretch]==0.1.0` |
| `lekiwi` | mobile base + arm | robot-specific | Feetech LeKiwi | `lerobot[feetech]==0.1.0` |

> ⚠️ **Important for "6-DoF arm + 1 gripper = 7-dim" robots.** The built-in **single-arm**
> robots (`so100`/`so101`/`koch`/`moss`) are **6-dim** (5 arm joints + gripper), **not**
> 7-dim. So:
> - If you own one of those, Option A works out of the box — but your data is **6-dim**, so
>   set the pi05 config's `state_dim`/`action_dim` to **6** and delta mask
>   `make_bool_mask(5, -1)` (see Step 5 / Pi_05 README §2.6).
> - If you have a **true 6-DoF industrial-style arm + gripper (7-dim)** (UR, xArm, Franka,
>   Piper, etc.), LeRobot 0.1.0 has **no built-in config** for it → Option A cannot drive it.
>   Use **Option B** (write the loop with the `LeRobotDataset` API), or add a custom robot
>   config. The 7-dim pi05 defaults in this repo are aimed at that case.

#### How to use it — step by step (no prior experience assumed)
1. **Install the hardware extras** for your robot (the plain `lerobot==0.1.0` has no motor/
   camera drivers). In the `lerobot_collect` env, uncomment the matching line in
   [`requirements-data-collection.txt`](requirements-data-collection.txt) (see the table's
   "Extras" column) and re-run `pip install -r requirements-data-collection.txt`.
2. **Plug in** the leader arm, the follower arm, and your USB cameras. Find the serial ports
   LeRobot should use (it has a helper: `python -m lerobot.scripts.find_motors_bus_port`),
   then set them in the robot config if they differ from the defaults.
3. **Calibrate** each arm once (aligns the leader and follower zero positions):
   ```bash
   conda activate lerobot_collect
   python -m lerobot.scripts.control_robot --robot.type=so100 --control.type=calibrate
   ```
4. **(Optional) Test teleoperation** before recording — move the leader, watch the follower
   copy it, and check the camera windows:
   ```bash
   python -m lerobot.scripts.control_robot --robot.type=so100 --control.type=teleoperate
   ```
5. **Record your dataset.** Note the mode is `--control.type=record` (a config field), and
   set `--control.repo_id` to the name you will train on (see Step 5.1 about the cache):
   ```bash
   python -m lerobot.scripts.control_robot \
     --robot.type=so100 \                  # ← your robot from the table above
     --control.type=record \
     --control.fps=30 \                    # 30 fps for this project
     --control.repo_id=my_single_arm \     # this becomes the pi05 repo_id (Step 5)
     --control.single_task="Pick up the bottle and keep it upright." \
     --control.num_episodes=50 \
     --control.warmup_time_s=5 \
     --control.episode_time_s=20 \
     --control.reset_time_s=10 \
     --control.push_to_hub=false
   ```
   Leaving out `--control.root` writes to LeRobot's cache
   (`~/.cache/huggingface/lerobot/my_single_arm/`), which is exactly where pi05 looks — see
   Step 5.1. Add `--control.resume=true` to append more episodes to an existing dataset.

**During recording, you control it from the keyboard:**
- **right arrow** — end the current episode early and move to the reset,
- **left arrow** — discard and re-record the current episode,
- **Esc** — stop the whole session.

What it produces automatically: synchronized 30 fps frames (cameras + follower→state +
leader→action), one MP4 per camera, per-episode Parquet, and a maintained `meta/`
(`info.json`, `tasks.jsonl`, `episodes.jsonl`, stats).

> **Camera & robot keys must match the format in Step 2.** Configure your cameras so they map
> to `cam_high` / `cam_left_wrist` / `cam_right_wrist` (dual-arm) or `cam_high` / `cam_wrist`
> (single-arm). The `--robot.type` sets the state/action dimensions.

> **Codec note:** LeRobot defaults to AV1 (`libsvtav1`), which the decoders used in the
> `BFL_policy_01` conversion scripts (decord / OpenCV) **cannot read** (those scripts
> monkeypatch `encode_video_frames` to h264 for this reason). pi05 reads MP4 directly and is
> more tolerant, but H.264 is the safe choice — verify the produced MP4s are H.264 and
> re-encode if they are AV1.

### Option B — the `LeRobotDataset` Python API (custom rig)

If your teleop loop is custom, use the dataset API directly. The v2 `LeRobotDataset`
exposes `create()`, `add_frame()` and `save_episode()`:

```python
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

ds = LeRobotDataset.create(
    repo_id="local/<task_name>",
    fps=30,
    root="Dataset/converted_data/Training_data/<dataset_name>",
    robot_type="aloha",
    features={
        "observation.state": {"dtype": "float32", "shape": [14], "names": [[...]]},
        "action":            {"dtype": "float32", "shape": [14], "names": [[...]]},
        "observation.images.cam_high":       {"dtype": "video", "shape": [3, 240, 320], ...},
        "observation.images.cam_left_wrist": {"dtype": "video", "shape": [3, 240, 320], ...},
        "observation.images.cam_right_wrist":{"dtype": "video", "shape": [3, 240, 320], ...},
    },
)

# --- your 30 fps teleop loop, one episode ---
for frame in teleop_episode():            # you provide this at a fixed 30 Hz
    ds.add_frame({
        "observation.state":  follower_joints,    # read follower
        "action":             leader_joints,      # read leader
        "observation.images.cam_high":        high_rgb,
        "observation.images.cam_left_wrist":  left_rgb,
        "observation.images.cam_right_wrist": right_rgb,
    }, task="Pick up the bottle and keep it upright.")

ds.save_episode()                         # call once per finished episode
```

Repeat the loop for each episode; `save_episode()` writes the Parquet + MP4 and updates
`meta/`.

### Adding subtask labels — optional, BFL_policy_01 only

> **pi05 does not use subtasks — skip this whole section if you are collecting for pi05.**

`control_robot.py` and the base `LeRobotDataset` do **not** capture the
`subtask_annotation` column. Only if you are collecting for `BFL_policy_01`, add it as a
per-frame string — either pass it through `add_frame` if your API build supports extra
columns, or add it in a small post-processing pass that writes `subtask_annotation` into
each episode's Parquet. The conversion scripts in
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

- **Record/convert straight into the cache** — set the collection `--control.repo_id`
  to the id you will train on and let LeRobot write to its default home, e.g.
  `--control.repo_id=my_single_arm` (omit `--control.root`, or set it to
  `~/.cache/huggingface/lerobot/my_single_arm`).
- **Or symlink an existing collected folder into the cache:**
  ```bash
  mkdir -p ~/.cache/huggingface/lerobot
  ln -s "$PWD/Dataset/converted_data/Training_data/Dataset_MyArm" \
        ~/.cache/huggingface/lerobot/my_single_arm
  ```
  Here `my_single_arm` is the **`repo_id`** pi05 will use. If you collected with
  `repo_id=local/<task>`, the cache path is `~/.cache/huggingface/lerobot/local/<task>/`
  and the pi05 `repo_id` must be the exact string `local/<task>`.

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
| Converting existing RoboTwin HDF5 → LeRobot v2 | `openpi` (already has LeRobot 0.1.0) |
| Training / validating **`BFL_policy_01`** | `qwen3vl` |
| Training **pi05** (norm stats + finetune) | `Policy/Pi_05/.venv` — built by `uv sync` (see [Pi_05 README §1](../Policy/Pi_05/README.md)); **not** `qwen3vl` |

> Both `lerobot_collect` and `openpi` use the same pinned LeRobot 0.1.0 — pick either; the
> dedicated `lerobot_collect` env is the portable, git-friendly choice for new machines.
