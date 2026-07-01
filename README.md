# Accenture VLA Framework

A modular framework for training and evaluating **Vision-Language-Action (VLA)**
models for robot manipulation. It is designed so that open-source policies can be
plugged in and evaluated against a common dataset and simulation stack with
minimal glue code.

## Design

The framework is organized into three independent segments:

| Segment | Path | Purpose |
|---|---|---|
| **Dataset** | [`Dataset/`](Dataset/) | Data for pre-training and post-training the BFL_policy_01 model, plus **refined RoboTwin data** with team-authored **subtasks**. |
| **Policy** | [`Policy/`](Policy/) | The VLA policies (each self-contained, with its own environment). |
| **Simulation** | [`RoboTwin_Evaluation/`](RoboTwin_Evaluation/) | RoboTwin-based simulation to evaluate policies trained on the RoboTwin dataset. |

Each segment is loosely coupled — you can convert/extend data, train a policy, and
evaluate it in simulation without the segments needing to know each other's
internals.

### Dataset
[`Dataset/`](Dataset/) contains the datasets used to **pre-train** and
**post-train** the BFL_policy_01 model. It also ships the **RoboTwin data**
used across the framework, which the team has **refined** and augmented with
**subtask annotations**.

```
Dataset/
├── raw_data/            # original sources (incl. RAW ROBOTWIN DATA)
└── converted_data/      # LeRobot / training-ready datasets + intermediates
```

### Policy
[`Policy/`](Policy/) holds the integrated policies. Each one lives in its own
folder with its own environment and instructions:

| Policy | Folder | Notes |
|---|---|---|
| **π0.5 (Pi_05)** | [`Policy/Pi_05/`](Policy/Pi_05/) | Fully wired RoboTwin data → train → eval pipeline. See [`Policy/Pi_05/README.md`](Policy/Pi_05/README.md). |
| **BFL_policy_01** (BFL_policy_01) | [`Policy/BFL_policy_01/`](Policy/BFL_policy_01/) | The framework's primary action-expert model. |
| **H-RDT** | [`Policy/HRDT/`](Policy/HRDT/) | Diffusion-transformer manipulation policy. |
| **ABot-Manipulation** | [`Policy/ABot-Manipulation/`](Policy/ABot-Manipulation/) | ABot manipulation policy. |
| **your_policy** | [`Policy/your_policy/`](Policy/your_policy/) | Template for integrating a new open-source policy. |

> Each policy defines its **own** environment and dependencies. Set up the
> simulation environment first (below), then add the policy-specific requirements
> as described inside that policy's folder.

### Simulation
[`RoboTwin_Evaluation/`](RoboTwin_Evaluation/) is the RoboTwin-based simulator used
to evaluate trained policies on RoboTwin tasks.

---

## System requirements

The framework was **built and tested on**:

- **OS:** Ubuntu 24.04.4 LTS
- **CUDA:** 12.8
- **GPU architecture:** NVIDIA Blackwell

> ⚠️ **Other systems:** the stack is sensitive to driver/CUDA/library versions. If
> you set it up on a different OS, CUDA version, or GPU architecture, expect
> possible **version mismatches** (PyTorch, CuRobo, Vulkan, pytorch3d, mplib) that
> need manual attention. Match versions to your hardware before filing issues.

---

## Clone the repository

```bash
git clone https://github.com/amitgit24/accenture_vla_framework.git
cd accenture_vla_framework
```

---

## Set up the simulation environment

To test a policy on the RoboTwin evaluation simulator, you first build **one** shared
environment (`framework_sim`) — the base simulation stack used to evaluate every
policy. Policy training/inference dependencies are added **per policy** afterwards.

> 📖 **Full setup guide:** the complete, step-by-step instructions for building
> `framework_sim` (Vulkan, conda env, CuRobo, asset download, manual install, and the
> mplib patch) live in
> [`RoboTwin_Evaluation/README.md`](RoboTwin_Evaluation/README.md#set-up-the-simulation-environment).
> **Head there to set up the simulator and evaluate a policy on RoboTwin.**

In short:

- **Requirements:** Python 3.10, CUDA 12.1 (recommended for the sim env), an NVIDIA/AMD
  GPU (RTX for ray tracing), NVIDIA Driver ≥ 470 (≥ 520 for OIDN denoising).
- **Build it:** `conda create -n framework_sim python=3.10 -y`, then
  `cd RoboTwin_Evaluation && bash script/_install.sh`, then
  `bash script/_download_assets.sh`.

See the [RoboTwin_Evaluation README](RoboTwin_Evaluation/README.md#set-up-the-simulation-environment)
for the exact commands, troubleshooting (CuRobo version mismatches, pytorch3d, ffmpeg),
and the manual-install fallback.

---

## Next: add a policy

Once `framework_sim` is built, it provides the **base** simulation environment.
To run a specific policy you must add that **policy's own requirements** on top —
each policy specifies them inside its folder.

- **π0.5:** start with [`Policy/Pi_05/README.md`](Policy/Pi_05/README.md) — full
  guide for environment setup, RoboTwin data conversion, training, wandb, and
  evaluation in simulation.
- **BFL_policy_01 :** start with
  [`Policy/BFL_policy_01/README.md`](Policy/BFL_policy_01/README.md) — Qwen3-VL
  action-expert: `qwen-action` env setup, dataset conversion
  ([`data_conversion/`](Policy/BFL_policy_01/data_conversion/)), pre-/post-training,
  and behaviour-code evaluation in simulation
  ([`inference/Simulation_eval/`](Policy/BFL_policy_01/inference/Simulation_eval/)).
- Other policies: see the README inside each policy folder.

---

## Testing a policy (train on provided data → evaluate in sim)

The same end-to-end flow applies to every policy — only the per-policy commands
differ (each policy's README has the exact steps):

1. **Set up environments.** Build `framework_sim` (above), then add the policy's
   own requirements (its folder's README).
2. **Get the data.** Restore the provided **RoboTwin dataset** into `Dataset/`
   (datasets/checkpoints live outside git — see each policy's README), then run
   that policy's **data conversion** to turn it into the format the trainer needs.
3. **Train on the provided data.** Launch the policy's training script/config and
   let it checkpoint.
4. **Evaluate in simulation.** Point the policy's eval script at a trained
   checkpoint; it runs the RoboTwin tasks via `RoboTwin_Evaluation/` and writes
   results under the policy's `eval_results/` (`eval_result/`).

Per-policy entry points:

| Policy | Convert | Train | Evaluate |
|---|---|---|---|
| **π0.5** | [`Policy/Pi_05/examples/convert_robotwin/`](Policy/Pi_05/examples/convert_robotwin/) | `Policy/Pi_05/finetune.sh` | [`Policy/Pi_05/inference/simualation_inference/eval.sh`](Policy/Pi_05/inference/simualation_inference/eval.sh) |
| **BFL_policy_01** | [`Policy/BFL_policy_01/data_conversion/`](Policy/BFL_policy_01/data_conversion/) | `Policy/BFL_policy_01/scripts/` (`launch_*_training.sh`) | `Policy/BFL_policy_01/inference/Simulation_eval/` (`eval_behaviour_code.sh`) |

> Tip: start with a single task and a small number of episodes to confirm the full
> convert → train → eval loop works before scaling to all tasks.

---

## Estimating VRAM & RAM for training

Two separate budgets: **VRAM** (GPU) is set by the *model + optimizer + activations*;
**system RAM** (CPU) is set by the *data loader*, not by the total dataset size.

### π0.5's published requirements (reference)

From the [`Policy/Pi_05`](Policy/Pi_05/) README — single GPU (multi-GPU model
parallelism via `fsdp_devices` lowers per-GPU memory; multi-node not yet supported):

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
