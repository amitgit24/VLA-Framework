# Dataset

The actual data is **not stored in git** (it is large and is transferred separately
via SSD / Hugging Face). Only this folder skeleton and README are tracked, so the
expected layout is clear. Place data into the matching folders below.

## Layout

```
Dataset/
├── raw_data/
│   └── RAW ROBOTWIN DATA/
│       ├── <task_name>/              # one folder per task (e.g. handover_block, lift_pot, ...)
│       │   ├── data/                 # raw episode data
│       │   ├── subtask/              # subtask annotations
│       │   ├── _traj_data/           # trajectory data
│       │   └── video/                # recorded videos
│       └── Subtask_data/
│           └── <task_name>/          # subtask-level data per task
│
└── converted_data/
    ├── Training_data/                # final training-ready data
    └── project_data/
        ├── Pre-Training_dataset/
        │   ├── Dataset_Action/       # action pre-training data
        │   ├── Dataset_Subtask/      # subtask pre-training data
        │   └── Dataset_web/          # web image datasets (Cambrian, openimages, Pixmo, Capsfusion, Coco, ...)
        └── Post-Training_dataset/
            └── RoboTwin/             # RoboTwin post-training data
```

## How to populate

1. **Raw RoboTwin data** → `Dataset/raw_data/RAW ROBOTWIN DATA/`
   (one folder per task, each with `data/`, `subtask/`, `_traj_data/`, `video/`).
2. **Converted / training-ready data** → `Dataset/converted_data/...`
   following the structure above.

Each leaf folder contains a `.gitkeep` placeholder only so the empty structure is
preserved in git. Replace/fill them with the real data after copying from the SSD.
