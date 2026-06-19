# data_conversion — raw RoboTwin → your policy's training format

This guide describes the **raw RoboTwin data**, how to **extract** a single episode,
and a **format-agnostic recipe** for converting it into whatever layout your policy
trains on. It is deliberately neutral about the target format — you decide that. The
job here is only to get clean, decoded `(state, action, images, instruction)` out of
the raw HDF5; mapping that to your format is the `[TODO]` you fill in.

> Worked, end-to-end example (raw → LeRobot v2.x): the reference policy's
> [`robotwin_data_lerobot`](../../BFL_policy_01/data_conversion/robotwin_data_lerobot)
> pipeline. Use it as a model for structuring your own converter; you do **not** have
> to target LeRobot.

---

## 1. Raw data layout

Root: `Dataset/raw_data/RAW ROBOTWIN DATA/` — one directory per **task**:

```
RAW ROBOTWIN DATA/
├── <task_name>/                       e.g. move_stapler_pad, handover_block
│   ├── data/episode{N}.hdf5           ← the trajectory (state, action, camera obs)
│   ├── video/episode{N}.mp4           ← human-viewable preview (not used for training)
│   ├── subtask/episode{N}_subtasks.json   ← per-segment subtask annotations + frame ranges
│   ├── instruction.json               ← per-episode natural-language instruction
│   ├── scene_info.json                ← scene/object metadata
│   └── seed.txt                       ← sim seeds (reproducibility)
├── task_instructions.json             ← task-level instruction templates
└── task_instruction_map.txt
```

Episodes are **not** contiguously numbered across a task (e.g. `episode0, …, episode112,
episode240, …`) — enumerate the `data/` directory, do not assume `range(N)`.

### Inside each `episode{N}.hdf5`

`T` = number of timesteps (varies per episode, ~150–400).

| HDF5 path | Shape | Meaning |
|---|---|---|
| `joint_action/vector` | `(T, 14)` | **The action/state vector**: `[L_arm(6), L_gripper(1), R_arm(6), R_gripper(1)]` |
| `joint_action/left_arm` / `right_arm` | `(T, 6)` | per-arm joint positions |
| `joint_action/left_gripper` / `right_gripper` | `(T,)` | gripper opening |
| `endpose/left_endpose` / `right_endpose` | `(T, 7)` | end-effector pose `xyz + quaternion(wxyz)` |
| `endpose/left_gripper` / `right_gripper` | `(T,)` | gripper opening (endpose frame) |
| `observation/<cam>/rgb` | `(T,)` dtype `\|S…` | **JPEG-encoded bytes**, one per frame — must be decoded |
| `observation/<cam>/intrinsic_cv` | `(T, 3, 3)` | camera intrinsics |
| `observation/<cam>/extrinsic_cv` | `(T, 3, 4)` | camera extrinsics |
| `observation/<cam>/cam2world_gl` | `(T, 4, 4)` | camera-to-world transform |
| `pointcloud` | `(T, 0)` | present but empty in this dataset |

Cameras `<cam>` available: `head_camera`, `front_camera`, `left_camera`, `right_camera`.
Most policies use **head + left + right** (the wrist/overhead views the eval also feeds);
`front_camera` is optional.

**Key gotcha — RGB is encoded.** `observation/<cam>/rgb[t]` is a JPEG byte string, not a
pixel array. Decode each frame:

```python
import numpy as np, cv2
buf = h5["observation/head_camera/rgb"][t]      # bytes (np.void / |S…)
img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)  # (H, W, 3), BGR
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)      # → RGB if your format wants RGB
```

cv2 decodes to **BGR**. Decide once whether your format stores RGB or BGR and be
consistent — the eval side must feed the model frames in the **same channel order** it
trained on (the reference exposes a `swap_rb_channels` flag for exactly this).

### Instructions (`instruction.json`)

```json
{ "task": "move_stapler_pad",
  "instructions": { "episode_0": "Use one arm to lift the small handheld stapler …", … } }
```
Map `episode{N}.hdf5` → `instructions["episode_" + N]`. Some tasks vary the instruction
per episode; do not hard-code a single string per task.

### Subtasks (`subtask/episode{N}_subtasks.json`)

Per-episode segmentation into named subtasks with frame ranges. Use it if your policy
conditions on subtasks; otherwise ignore it. The reference attaches a per-frame
`subtask_annotation` column expanded from these ranges.

---

## 2. Extraction — verify before you convert

Before writing any converter, confirm you can open and decode an episode with the
runnable helper in this folder:

```bash
python inspect_raw_episode.py "move_stapler_pad" --episode 0 --save-frame /tmp/frame.png
```

It prints every dataset's shape/dtype, the instruction, `T`, the action-vector layout,
and writes one decoded RGB frame to disk so you can eyeball that decoding + channel
order are correct. **If this works, extraction is solved** — the rest is formatting.

---

## 3. Conversion recipe (format-agnostic)

The neutral intermediate every policy needs is, per episode, a sequence of frames:

```
frame[t] = {
    "state":       np.float32 (S,)      # usually joint_action/vector[t]  (14,)
    "action":      np.float32 (A,)      # your action target — see below
    "images": { "head": (H,W,3) uint8,  "left": …, "right": … }   # decoded
    "instruction": str                  # same for all frames in the episode
    # optional: "subtask": str, "endpose": (...), camera intrinsics/extrinsics
}
```

**State vs. action.** RoboTwin stores absolute joint positions in `joint_action/vector`.
Two common choices for the training `action`:
- **Absolute** — `action[t] = vector[t]` (or `vector[t+1]`), predict next absolute pose.
- **Delta** — `action[t] = vector[t+1] - vector[t]` for arms (often keep gripper absolute).
  The reference trains on **delta** actions and stores delta-action normalization stats
  (`norm_stats_delta/`) that the eval re-applies. Whatever you pick, the eval-time
  decoding **must invert it** to produce the absolute `qpos` the simulator executes.

**Normalization stats.** Most policies need per-dimension stats (mean/std or p01/p99) of
state and action, computed over the *whole* converted dataset, saved alongside it, and
re-loaded at eval time. Compute these in a dedicated step after conversion (the
reference splits this into `step2a` state/action stats and `step2b` delta stats).

### Suggested pipeline shape

Mirror the reference's staged layout so each step is independently re-runnable:

| Step | Input | Output |
|---|---|---|
| `step1_convert` | one task's `data/*.hdf5` + instruction/subtask | per-task dataset in **your format** |
| `step_merge` *(if multi-task)* | per-task datasets | one merged dataset, global instruction registry |
| `step_stats` | merged dataset | normalization stats files (state/action, deltas) |
| `step_validate` | merged dataset | sanity checks: shapes, decodable images, instruction coverage |

Skeletons for `step1_convert.py`, `config.py`, and `run_pipeline.sh` are in
[`convert_template/`](convert_template/) with `[TODO]` markers at exactly the points
where you emit your format. See [`convert_template/README.md`](convert_template/README.md).

---

## 4. Checklist before training

- [ ] `inspect_raw_episode.py` runs on several tasks without error.
- [ ] Decoded frames look correct (not blue-tinted → channel order right).
- [ ] `state` / `action` dims match what your model expects; delta vs. absolute decided.
- [ ] Instructions resolved per episode (not one hard-coded string per task).
- [ ] Episode enumeration reads the directory (handles non-contiguous numbering).
- [ ] Normalization stats computed over the full set and saved with the dataset.
- [ ] A validation step confirms images decode and shapes are consistent.
