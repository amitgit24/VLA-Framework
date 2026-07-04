# your_policy — policy integration template

This folder is a **template** for integrating *any* new VLA / manipulation policy
into the framework, covering **both pipelines**: train on RoboTwin data and
**evaluate in the RoboTwin simulator** (Pipeline A), and finetune on your own data
and **deploy on a real robot** (Pipeline B).

Copy this folder, rename it to your policy (e.g. `Policy/MyPolicy`), and fill in the
`[TODO]` hooks. Nothing here is policy-specific — it documents the data, the
extraction, and the eval contract, and gives you commented skeletons to fill in.

> The reference, fully-working implementation of every piece described here lives in
> [`Policy/BFL_policy_01`](../BFL_policy_01). When a skeleton says "see the reference",
> that is where to look.

---

## Pipeline A — the three stages

```
  RAW ROBOTWIN DATA                  YOUR POLICY REPO                 ROBOTWIN SIM
  (HDF5 episodes)                    (training code)                  (eval_policy.py)
        │                                  │                                │
        │  1. data_conversion/             │  2. train (your code,          │  3. Simulation_eval/
        │     raw → your format            │     not in this template)      │     deploy_policy.py + eval.sh
        ▼                                  ▼                                ▼
   per-frame state/action/         your checkpoint(s)               eval_results/
   images/instruction              dropped in this folder           success rate + videos
```

1. **Convert** the raw RoboTwin HDF5 into whatever format your policy trains on —
   see [`data_conversion/README.md`](data_conversion/README.md).
2. **Train** with your own codebase (out of scope for this template). Drop the
   resulting checkpoint(s) into this folder — see *Where to put your model* below.
3. **Evaluate** on the RoboTwin simulator by implementing the eval contract —
   see [`Simulation_eval/GUIDE.md`](Simulation_eval/GUIDE.md). Results are written to
   [`Simulation_eval/eval_results/`](Simulation_eval/eval_results/).

## Pipeline B — real robot

Same policy, real hardware: collect/convert LeRobot data (framework
[`Dataset/`](../../Dataset/) guide or your converter from stage 1), finetune with
your codebase (stage 2), then deploy with the runner skeleton in
[`real_robot/`](real_robot/) — it reuses your `Simulation_eval/deploy_policy.py`
`get_model()` and adds the standard three hardware functions
(`read_cameras` / `read_state` / `send_action`). See
[`real_robot/README.md`](real_robot/README.md).

---

## Directory map

```
your_policy/
├── README.md                      ← you are here
├── data_conversion/
│   ├── README.md                  ← raw-data spec + extraction + conversion recipe
│   ├── inspect_raw_episode.py     ← RUNNABLE: dump one HDF5's keys/shapes + a decoded frame
│   └── convert_template/          ← commented skeletons to produce your format
│       ├── README.md
│       ├── config.py
│       ├── step1_convert.py
│       └── run_pipeline.sh
├── Simulation_eval/
│   ├── GUIDE.md                   ← how to wire your model into RoboTwin eval
│   ├── deploy_policy.py           ← implement get_model / encode_obs / eval / reset_model
│   ├── deploy_policy.yml          ← inference + run config (model paths, params)
│   ├── eval.sh                    ← launches RoboTwin_Evaluation/script/eval_policy.py
│   ├── deploy_policy_double_env.py / eval_double_env.sh   ← dual-env variants (optional)
│   └── eval_results/              ← eval outputs land here (see its README)
├── real_robot/
│   ├── README.md                  ← Pipeline B: deploy on a real robot
│   └── deploy_real_robot.py       ← runner skeleton (3 hardware functions + control loop)
└── checkpoints/  (you create)     ← drop your trained weights here
```

## Where to put your model

There is no enforced location — `deploy_policy.yml` points at it by path. The
convention used by the reference policy is a `checkpoints/` subfolder in your policy
root:

```
your_policy/
└── checkpoints/
    └── <your_run>/<checkpoint-N>/   # weights + any config your get_model() needs
```

Then set `model_path:` (and any extra `*_path:` keys you add) in
[`Simulation_eval/deploy_policy.yml`](Simulation_eval/deploy_policy.yml), or pass them
as `--overrides` from [`eval.sh`](Simulation_eval/eval.sh). Keep weights **out of git**
(add them to `.gitignore`); commit only code, configs, and small stats files.

## Prerequisites

- The raw data at `Dataset/raw_data/RAW ROBOTWIN DATA/` (one folder per task).
- The RoboTwin simulator + evaluator at `RoboTwin_Evaluation/` (provides
  `script/eval_policy.py` and the task environments). Eval must run from that repo root.
- A Python env with your policy's deps. The reference conversion uses the `openpi`
  conda env (LeRobot v2.x); your converter can use whatever your format needs.
