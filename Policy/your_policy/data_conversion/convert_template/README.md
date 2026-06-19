# convert_template — fill-in skeletons for your converter

Commented skeletons that read raw RoboTwin episodes and hand you clean, decoded
frames. The `[TODO]` markers are the **only** places you write policy-specific code —
everything else (episode enumeration, RGB decode, instruction lookup) is done for you.

| File | What it is | What you change |
|---|---|---|
| `config.py` | paths, task list, camera/dim settings | set `TASKS`, dims, output root |
| `step1_convert.py` | per-task loop yielding `(state, action, images, instruction)` frames | the `write_*` / `emit_episode` `[TODO]`s — serialize to your format |
| `run_pipeline.sh` | driver: convert all tasks → (your) merge/stats/validate | wire in your stats + validate steps |

## Usage

```bash
# 1. edit config.py  (TASKS, dims, OUTPUT_ROOT, target format choices)
# 2. smoke-test one task, few episodes:
python step1_convert.py move_stapler_pad --num-episodes 5
# 3. full run:
bash run_pipeline.sh
```

## What you still need to add (format-specific, not skeletoned)

- **Serialization** of frames into your format (parquet / tfrecord / webdataset / npz / …).
- **Normalization stats** over the full dataset (state + action; deltas if you train on deltas).
- **Validation** that images decode and shapes/instructions are consistent.

See the reference's [`robotwin_data_lerobot`](../../../BFL_policy_01/data_conversion/robotwin_data_lerobot)
for a complete worked version of all three (it targets LeRobot v2.x; adapt to your format).
