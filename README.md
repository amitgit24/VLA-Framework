# Accenture VLA Framework

A modular framework for **collecting data, training, and deploying Vision-Language-Action
(VLA)** models for robot manipulation. It is designed so that someone with **no prior
setup** can go from raw data all the way to a policy running — either against the
**RoboTwin simulation benchmark** or on a **real robot** — with the steps written out
as guides in each folder's README.

> 📄 **Background / design document:** for the project context and design rationale behind
> this framework, see [`Documentation_accenture_project.pdf`](Documentation_accenture_project.pdf).
> It is background reading — the READMEs (starting here) are the operational guides.

## The two pipelines

The framework supports **two end-to-end pipelines**. Pick the one that matches your goal;
each is a straight line through the same three segments (Dataset → Policy → deployment).

### Pipeline A — RoboTwin benchmark (simulation)

Train a policy on RoboTwin data and score it in the RoboTwin simulator.

```
 RAW RoboTwin HDF5  ─▶  convert to LeRobot  ─▶  train a policy  ─▶  evaluate in RoboTwin sim
 (Dataset/raw_data)     (policy converter)      (policy trainer)     (RoboTwin_Evaluation)
```

| Step | Where | Guide |
|---|---|---|
| 1. Get raw RoboTwin data | [`Dataset/`](Dataset/) | [`Dataset/README.md`](Dataset/README.md) |
| 2. Convert HDF5 → LeRobot | the policy's converter | per-policy README (below) |
| 3. Train on RoboTwin data | the policy's trainer | per-policy README (below) |
| 4. Evaluate in simulation | [`RoboTwin_Evaluation/`](RoboTwin_Evaluation/) | [Pipeline A walkthrough](#pipeline-a-walkthrough--train-on-robotwin--evaluate-in-sim) |

### Pipeline B — Real robot (teleoperation / your own data)

Collect (or convert) data in LeRobot format, finetune a policy on it, then run inference
on a real robot.

```
 collect teleop data in LeRobot   ─▶  finetune a policy  ─▶  deploy inference on a real robot
 (or convert your own data)           (policy trainer)       (policy's real_robot runner)
 (Dataset/)                                                  (Policy/<name>/inference/real_robot*)
```

| Step | Where | Guide |
|---|---|---|
| 1. Collect teleop data (or convert your own) into LeRobot v2 | [`Dataset/`](Dataset/) | [`Dataset/README.md`](Dataset/README.md) (Steps 3–5) |
| 2. Finetune a policy on your data | the policy's trainer | per-policy README (below) |
| 3. Deploy inference on your robot | the policy's real-robot runner | [Pipeline B walkthrough](#pipeline-b-walkthrough--collect--finetune--deploy-on-a-real-robot) |

> Both pipelines share the same **LeRobot v2** data format and the same policy trainers —
> only the data source (simulated vs. teleoperated) and the final step (sim eval vs. real
> robot) differ.

---

## Design

The framework is organized into three loosely-coupled segments. You can convert/extend
data, train a policy, and deploy it without the segments needing to know each other's
internals.

| Segment | Path | Purpose |
|---|---|---|
| **Dataset** | [`Dataset/`](Dataset/) | Collect teleoperation data in LeRobot v2, convert raw sources (e.g. RoboTwin HDF5) into LeRobot, and hold the pre-/post-training datasets. |
| **Policy** | [`Policy/`](Policy/) | The VLA policies (each self-contained, with its own environment) plus a template to add your own. |
| **Simulation** | [`RoboTwin_Evaluation/`](RoboTwin_Evaluation/) | RoboTwin-based simulator used to evaluate policies (Pipeline A). |

### Dataset
[`Dataset/`](Dataset/) is the data segment for **both** pipelines: it documents how to
collect teleoperation data directly into LeRobot v2 (Pipeline B), how to convert raw
RoboTwin HDF5 into LeRobot (Pipeline A), and it holds the pre-/post-training datasets for
BFL_policy_01.

```
Dataset/
├── raw_data/            # original sources (incl. RAW ROBOTWIN DATA) + add your data here
└── converted_data/      # LeRobot / training-ready datasets + intermediates
```

> The actual data is **not stored in git** (it is large and transferred separately). Only
> the folder skeleton and README are tracked; place real data into the matching folders as
> described in [`Dataset/README.md`](Dataset/README.md). **Exception:** for
> `raw_data/RAW ROBOTWIN DATA/`, each task's lightweight `subtask/` folder and
> `instruction.json` (the custom-curated instructions used by BFL_policy_01/Pi_05) **are**
> tracked in git — only the heavy `data/`, `video/`, `scene_info.json`, `seed.txt` stay
> out. See [`Dataset/raw_data/README.md`](Dataset/raw_data/README.md).

### Policy
[`Policy/`](Policy/) holds the policies. Each lives in its own folder with its own
environment and instructions:

| Policy | Folder | Notes |
|---|---|---|
| **π0.5 (Pi_05)** | [`Policy/Pi_05/`](Policy/Pi_05/) | Full RoboTwin data → train → eval pipeline (dual-arm), plus a single-arm path for real robots. See [`Policy/Pi_05/README.md`](Policy/Pi_05/README.md). |
| **BFL_policy_01** | [`Policy/BFL_policy_01/`](Policy/BFL_policy_01/) | Qwen3-VL-2B VLM + flow-matching action expert. See [`Policy/BFL_policy_01/README.md`](Policy/BFL_policy_01/README.md). |
| **H-RDT** | [`Policy/HRDT/`](Policy/HRDT/) | Diffusion-transformer manipulation policy. See [`Policy/HRDT/README.md`](Policy/HRDT/README.md). |
| **ABot-Manipulation** | [`Policy/ABot-Manipulation/`](Policy/ABot-Manipulation/) | ABot-M0 VLA (Qwen3-VL-4B + 3D spatial + DiT). See [`Policy/ABot-Manipulation/README_FRAMEWORK.md`](Policy/ABot-Manipulation/README_FRAMEWORK.md). |
| **your_policy** | [`Policy/your_policy/`](Policy/your_policy/) | Template for integrating a new policy into the framework. See [`Policy/your_policy/README.md`](Policy/your_policy/README.md). |

> Each policy defines its **own** environment and dependencies. For Pipeline A, build the
> shared simulation environment first (below), then add the policy-specific requirements
> from that policy's folder.

### Simulation
[`RoboTwin_Evaluation/`](RoboTwin_Evaluation/) is the RoboTwin-based simulator used to
evaluate trained policies on RoboTwin tasks (Pipeline A).

---

## System requirements

The framework was **built and tested on**:

- **OS:** Ubuntu 24.04.4 LTS
- **CUDA:** 12.8
- **GPU architecture:** NVIDIA Blackwell

> ⚠️ **Other systems:** the stack is sensitive to driver/CUDA/library versions. On a
> different OS, CUDA version, or GPU architecture, expect possible **version mismatches**
> (PyTorch, CuRobo, Vulkan, pytorch3d, mplib) that need manual attention. Match versions to
> your hardware before filing issues.

---

## Clone the repository

```bash
git clone https://github.com/amitgit24/accenture_vla_framework.git
cd accenture_vla_framework
```

---

## Set up the simulation environment (Pipeline A)

To evaluate a policy in the RoboTwin simulator you first build **one** shared environment
(`framework_sim`) — the base simulation stack used to evaluate every policy. Policy
training/inference dependencies are added **per policy** afterwards.

> 📖 **Full setup guide:** the complete, step-by-step instructions for building
> `framework_sim` (Vulkan, conda env, CuRobo, asset download, manual install, and the mplib
> patch) live in
> [`RoboTwin_Evaluation/README.md`](RoboTwin_Evaluation/README.md#set-up-the-simulation-environment).

In short:

- **Requirements:** Python 3.10, CUDA 12.1 (recommended for the sim env), an NVIDIA/AMD GPU
  (RTX for ray tracing), NVIDIA Driver ≥ 470 (≥ 520 for OIDN denoising).
- **Build it:** `conda create -n framework_sim python=3.10 -y`, then
  `cd RoboTwin_Evaluation && bash script/_install.sh`, then `bash script/_download_assets.sh`.
- **Note:** `framework_sim` is only the *base* simulation env. To run a specific policy you
  must add that policy's own requirements on top — each policy specifies them in its folder.

> Pipeline B (real robot) does **not** need `framework_sim`. It uses the policy's own
> training/inference environment (e.g. `qwen3vl` for BFL_policy_01, the `uv` `.venv` for pi05).

---

## Pipeline A walkthrough — train on RoboTwin → evaluate in sim

The same end-to-end flow applies to every policy — only the per-policy commands differ
(each policy's README has the exact steps):

1. **Set up environments.** Build `framework_sim` (above), then add the policy's own
   requirements (its folder's README).
2. **Get the data.** Restore the provided **RoboTwin dataset** into `Dataset/`, then run the
   policy's **data conversion** to turn the raw HDF5 into the LeRobot format the trainer needs.
3. **Train on the RoboTwin data.** Launch the policy's training script/config and let it checkpoint.
4. **Evaluate in simulation.** Point the policy's eval script at a trained checkpoint; it runs
   the RoboTwin tasks via `RoboTwin_Evaluation/` and writes results under the policy's `eval_result/`.

Per-policy entry points:

| Policy | Convert (raw → LeRobot) | Train | Evaluate in sim |
|---|---|---|---|
| **π0.5** | [`Policy/Pi_05/examples/convert_robotwin/`](Policy/Pi_05/examples/convert_robotwin/) | `Policy/Pi_05/finetune.sh` | [`Policy/Pi_05/inference/simualation_inference/eval.sh`](Policy/Pi_05/inference/simualation_inference/eval.sh) |
| **BFL_policy_01** | [`Policy/BFL_policy_01/data_conversion/`](Policy/BFL_policy_01/data_conversion/) | `Policy/BFL_policy_01/scripts/` (`launch_*_training.sh`) | `Policy/BFL_policy_01/inference/Simulation_eval/` (`eval_behaviour_code.sh`) |
| **ABot-Manipulation** | framework converter (joint lane) + [`framework_tools/prepare_robotwin_for_abot.py`](Policy/ABot-Manipulation/framework_tools/prepare_robotwin_for_abot.py) | `Policy/ABot-Manipulation/examples/Robotwin/train_files/run_robotwin_train.sh` | policy server + [`Policy/ABot-Manipulation/examples/Robotwin/eval_files/`](Policy/ABot-Manipulation/examples/Robotwin/eval_files/) (`eval.sh`) |

Start here:
- **π0.5:** [`Policy/Pi_05/README.md`](Policy/Pi_05/README.md) — env setup, RoboTwin data
  conversion, training, wandb, and evaluation in simulation.
- **BFL_policy_01:** [`Policy/BFL_policy_01/README.md`](Policy/BFL_policy_01/README.md) —
  `qwen3vl` env, dataset conversion, pre-/action-/full(KI)-training, and behaviour-code
  evaluation in simulation.
- **ABot-Manipulation:** [`Policy/ABot-Manipulation/README_FRAMEWORK.md`](Policy/ABot-Manipulation/README_FRAMEWORK.md) —
  `ABot` env, checkpoints, adding `meta/modality.json` to converted data, training, and
  client/server evaluation in simulation.

> Tip: start with a single task and a small number of episodes to confirm the full
> convert → train → eval loop works before scaling to all tasks.

---

## Pipeline B walkthrough — collect → finetune → deploy on a real robot

1. **Collect (or convert) data in LeRobot v2.** Record teleoperation demonstrations directly
   into LeRobot v2, or convert your own dataset into it. Full step-by-step guide (leader/
   follower, camera keys, the collection script, where the data lands, codec notes) is in
   [`Dataset/README.md`](Dataset/README.md) (Steps 1–5).
2. **Finetune a policy on your data.** Point the policy's trainer at your LeRobot dataset and
   fine-tune. For a single-arm real robot, use pi05's single-arm path.
3. **Deploy inference on your robot.** Load the finetuned checkpoint and drive your hardware.
   Each policy ships a **real-robot runner** where you fill in three hardware functions
   (`read_cameras` / `read_state` / `send_action`).

Per-policy entry points:

| Policy | Collect / convert data | Finetune | Deploy on a real robot |
|---|---|---|---|
| **π0.5 (single-arm/dual-arm)** | [`Dataset/README.md`](Dataset/README.md) (Steps 3–5) | [`Policy/Pi_05/README.md`](Policy/Pi_05/README.md) §2.6 (single-arm) | [`Policy/Pi_05/inference/real_robot_inference/`](Policy/Pi_05/inference/real_robot_inference/) |
| **BFL_policy_01 (dual-arm)** | [`Dataset/README.md`](Dataset/README.md) (Steps 1–4) | [`Policy/BFL_policy_01/README.md`](Policy/BFL_policy_01/README.md) (action / full training) | [`Policy/BFL_policy_01/inference/real_robot/`](Policy/BFL_policy_01/inference/real_robot/) |
| **ABot-Manipulation (dual-arm)** | [`Dataset/README.md`](Dataset/README.md) (Steps 1–4) + [`prepare_robotwin_for_abot.py`](Policy/ABot-Manipulation/framework_tools/prepare_robotwin_for_abot.py) (modality file) | [`Policy/ABot-Manipulation/README_FRAMEWORK.md`](Policy/ABot-Manipulation/README_FRAMEWORK.md) §5 (finetune) | [`Policy/ABot-Manipulation/deployment/real_robot/`](Policy/ABot-Manipulation/deployment/real_robot/) (client/server) |

The real-robot runners reuse the **same tested model-loading and inference code** as
simulation, so on-robot behaviour matches what you validated in sim — only the camera/state
reads and action commands are yours to wire up. See each runner's README for the exact run
command and the three functions to implement.

> **Integrating your own policy?** The [`Policy/your_policy/`](Policy/your_policy/) template
> covers Pipeline B too: [`Policy/your_policy/real_robot/`](Policy/your_policy/real_robot/)
> is a runner skeleton with the same three hardware functions and a control loop that reuses
> your `Simulation_eval` model code.

> **Embodiment support:** the pi05 real-robot runner targets a **single-arm** robot
> (7-dim: 6 joints + 1 gripper), while the BFL_policy_01 and ABot-Manipulation real-robot
> runners target a **dual-arm** robot (14-dim: 6 joints + 1 gripper per arm). Neither
> BFL_policy_01 nor ABot has a single-arm real-robot path; for a single-arm robot use pi05.

> Tip: confirm the full collect → finetune loop on a handful of episodes and one task first,
> and dry-run the deploy script's model load before connecting live hardware.

---

## Estimating VRAM & RAM for training

Two separate budgets: **VRAM** (GPU) is set by the *model + optimizer + activations*;
**system RAM** (CPU) is set by the *data loader*, not by the total dataset size.

### π0.5's published requirements (reference)

From the [`Policy/Pi_05`](Policy/Pi_05/) README — single GPU (multi-GPU model parallelism via
`fsdp_devices` lowers per-GPU memory; multi-node not yet supported):

| Mode | Memory required | Example GPU |
|---|---|---|
| Inference | > 8 GB | RTX 4090 |
| Fine-Tuning (LoRA) | > 22.5 GB | RTX 4090 |
| Fine-Tuning (Full) | > 70 GB | A100 (80GB) / H100 |

### BFL_policy_01's requirements (reference)

Measured on a 2-GPU setup (VRAM split evenly across the two GPUs):

| Stage | Effective batch | Total VRAM | Per GPU |
|---|---|---|---|
| Qwen model pretraining | 256 | 130 GB | 65 GB |
| Qwen VLM + action expert | 128 | 140 GB | 70 GB |
