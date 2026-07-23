# RoboTwin Raw Data — Folder Layout

536G total. 49 task folders, exactly 500 episodes each (verified across all 49).

```
RAW ROBOTWIN DATA/
├── <task_name>/                     # one per task, 49 total, e.g. handover_block
│   ├── data/
│   │   └── episode<N>.hdf5          # per-episode robot trajectory + camera data (see below)
│   ├── video/
│   │   └── episode<N>.mp4           # rendered rollout video for that episode (head-camera view)
│   ├── _traj_data/
│   │   └── episode<N>.pkl           # raw simulator trajectory (pickle), pre-hdf5 packaging
│   ├── subtask/
│   │   └── episode<N>_subtasks.json # subtask/skill segmentation for that episode (see below)
│   ├── instruction.json             # natural-language instruction per episode for this task
│   ├── scene_info.json              # per-episode scene randomization: objects on table, textures
│   └── seed.txt                     # simulator seeds used to generate the episodes
│
├── Subtask_data/
│   └── <task_name>/
│       └── episode<N>_subtasks.json # EXACT duplicate of <task_name>/subtask/*.json (verified
│                                     # byte-identical) — a flat mirror of all tasks' subtask jsons
│                                     # in one place, without data/video/_traj_data alongside
│
├── task_instructions.json           # root-level map: task_name -> [instruction(s)], one entry
│                                     # per task (single canonical instruction, most tasks)
├── task_instruction_map.txt         # human-readable notes on how instructions map to the
│                                     # global episode index range used downstream (e.g. LeRobot
│                                     # conversion): which episode-index chunks belong to which
│                                     # task, and whether the task uses one shared instruction
│                                     # for all 500 episodes or a unique instruction per episode
│                                     # (only place_object_basket, place_object_scale, and similar
│                                     # do per-episode instructions — flagged as "UNIQUE PER-EPISODE")
└── .gitkeep
```

## `data/episode<N>.hdf5` — internal structure

Each file is one episode/trajectory, length = number of timesteps `T` (varies per episode, e.g. 282).

```
endpose/
  left_endpose        (T, 7)      float64   left end-effector pose (xyz + quaternion)
  left_gripper         (T,)       float64   left gripper open/close state
  right_endpose       (T, 7)      float64   right end-effector pose
  right_gripper        (T,)       float64   right gripper state

joint_action/
  left_arm             (T, 6)     float64   left arm joint angles (6 DoF)
  left_gripper         (T,)       float64   left gripper joint action
  right_arm            (T, 6)     float64   right arm joint angles (6 DoF)
  right_gripper        (T,)       float64   right gripper joint action
  vector                (T, 14)   float64   concatenated action vector = [left_arm(6), left_gripper(1),
                                              right_arm(6), right_gripper(1)] — this is the raw
                                              action/state vector used for training

observation/
  front_camera/
    rgb                 (T,)      bytes     JPEG-encoded image bytes per frame (variable length,
                                              decode with cv2.imdecode / PIL)
    cam2world_gl        (T,4,4)   float32   camera-to-world extrinsic (OpenGL convention)
    extrinsic_cv        (T,3,4)   float32   extrinsic matrix (OpenCV convention)
    intrinsic_cv         (T,3,3)  float32   camera intrinsics
  head_camera/           ... same 4 fields as front_camera
  left_camera/           ... same 4 fields as front_camera
  right_camera/          ... same 4 fields as front_camera

pointcloud                (T, 0)   float64   present but empty (not populated in this dump)
```

Four camera views are captured per frame: `front`, `head`, `left`, `right`. `head_camera` is the one used for the `video/episode<N>.mp4` render.

## Instructions — where to find them

- **Per-task, single instruction (most tasks):** `<task_name>/instruction.json` — maps `episode_0`, `episode_1`, ... to a language instruction. For most tasks every episode has the *same* string (verified for `handover_block`); the root `task_instructions.json` gives the same one canonical instruction per task for quick lookup without opening per-task files.
- **Per-episode, unique instructions (a few tasks only):** same file (`<task_name>/instruction.json`), but each `episode_N` key has a distinct string. `task_instruction_map.txt` flags which tasks these are (search for `UNIQUE PER-EPISODE` — e.g. `place_object_basket`, `place_object_scale`).
- `task_instruction_map.txt` also documents the **global episode index** each task occupies once all tasks are concatenated into one flat episode range (used for the RoboTwin→LeRobot conversion pipeline), e.g. `adjust_bottle` = episodes `00000–00499` (`chunk_00`).

## Subtasks — where to find them

- `<task_name>/subtask/episode<N>_subtasks.json` — ordered list of subtask segments for that episode: `{"subtask": <text>, "start_frame", "end_frame", "duration_seconds"}`, covering the full episode frame range contiguously (e.g. `handover_block` episode 0: 7 subtasks spanning frames 0–282, "Approach the red block..." → ... → "Place the red block onto the blue pad.").
- `Subtask_data/<task_name>/episode<N>_subtasks.json` — identical copy of the above, flattened into one top-level directory (no `data/`/`video`/`_traj_data` clutter) — convenient if you only need subtask labels across all tasks.

## Scene / seed metadata

- `scene_info.json` — per-episode table clutter (`object_type`/`object_index` list) and texture randomization (`wall_texture`, `table_texture`) used by the simulator for that episode.
- `seed.txt` — whitespace-separated list of simulator seeds used across the episodes in that task.
