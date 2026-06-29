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

### Estimating VRAM & RAM for training

Two separate budgets: **VRAM** (GPU) is set by the *model + optimizer + activations*;
**system RAM** (CPU) is set by the *data loader*, not by the total dataset size.

#### π0.5's published requirements (reference)

From the [`Policy/Pi_05`](Policy/Pi_05/) README — single GPU (multi-GPU model
parallelism via `fsdp_devices` lowers per-GPU memory; multi-node not yet supported):

| Mode | Memory required | Example GPU |
|---|---|---|
| Inference | > 8 GB | RTX 4090 |
| Fine-Tuning (LoRA) | > 22.5 GB | RTX 4090 |
| Fine-Tuning (Full) | > 70 GB | A100 (80GB) / H100 |

#### How those numbers are calculated (worked example)

VRAM = **model states** (exact, from parameter count) **+ activations** (variable).
Take a π0.5-style model: **Qwen ~2B + ~300M action expert → N ≈ 2.3 billion params**.

**1) Model states — `params × bytes/param` (deterministic arithmetic):**

For full fine-tuning with AdamW in bf16 mixed precision, each trained parameter costs:

| Item | Bytes/param |
|---|---|
| weights (bf16) | 2 |
| gradients (bf16) | 2 |
| Adam `m`,`v` (fp32) | 4 + 4 |
| fp32 master weights | 4 |
| **total** | **16** |

- **Full FT:** `2.3e9 × 16 B = 36.8 GB`
- **LoRA:** base is **frozen** → only bf16 weights `2.3e9 × 2 B = 4.6 GB` (adapters add <1 GB)
- **Inference:** bf16 weights only → `2.3e9 × 2 B = 4.6 GB`

**2) Activations — the variable part (can't come from param count):**

Activations scale with **batch size × token count** (image patches + text + action
horizon) and are reduced by gradient checkpointing. This is the term you add on top
of model states, and it's what makes the published numbers larger than step 1:

| Mode | Model states (computed) | + Activations / overhead | ≈ Total (π0.5 table) |
|---|---|---|---|
| Full FT | 36.8 GB | ~30 GB at their batch | **> 70 GB** |
| LoRA | 4.6 GB (frozen base) | ~18 GB (full fwd/bwd still runs) | **> 22.5 GB** |
| Inference | 4.6 GB | KV-cache + activations | **> 8 GB** |

So the `params × bytes` part is exact; the gap to π0.5's figures **is** the activation
memory at their chosen batch/image settings — not a fudge factor.

**Levers to shrink VRAM:** lower `batch_size`, shard with `fsdp_devices > 1`
(≈ model-states ÷ N), use **LoRA**, enable gradient checkpointing, or use
fewer/smaller camera images.

#### System RAM (for loading data)

LeRobot **memory-maps** the parquet files, so you do **not** need RAM equal to the
dataset size (your data can be TBs on disk). RAM scales with how many samples are
*in flight* in the data loader:

```
RAM ≈ baseline (a few GB) + num_workers × prefetch × batch_size × per_sample_bytes
per_sample_bytes ≈ Σ_cameras (3 × H × W) decoded uint8  +  state/action floats
```

Example: 3 cameras × `3×480×640` ≈ **~8 MB per decoded sample**; with `batch_size=32`,
~10 workers and a small prefetch/shuffle buffer that's a few GB in flight, so
**~32–64 GB system RAM is comfortable**. Raise it if you increase workers, the
shuffle buffer, image resolution, or camera count.

> Rule of thumb: **VRAM** follows the *model size* (params × 16 B for full FT, plus
> activations); **system RAM** follows the *batch in flight* (workers × batch ×
> image size), **not** the dataset size on disk.

---

## Clone the repository

```bash
git clone https://github.com/amitgit24/accenture_vla_framework.git
cd accenture_vla_framework
```

---

## Set up the simulation environment

This sets up **one** environment (`framework_sim`) for RoboTwin simulation. Policy
training/inference dependencies are added **per policy** afterwards.

### Requirements

- **Python:** 3.10
- **CUDA:** 12.1 (recommended for the simulation env)
- **Hardware**
  - Rendering: NVIDIA or AMD GPU
  - Ray tracing: NVIDIA RTX GPU (or AMD equivalent)
  - Ray-tracing denoising: NVIDIA GPU
  - GPU simulation: NVIDIA GPU
- **Drivers**
  - Ray tracing: NVIDIA Driver ≥ 470
  - Denoising (OIDN): NVIDIA Driver ≥ 520

### 1. Install Vulkan (if not already installed)

```bash
sudo apt install libvulkan1 mesa-vulkan-drivers vulkan-tools
vulkaninfo            # verify it works
```

### 2. Create the conda environment

```bash
conda create -n framework_sim python=3.10 -y
conda activate framework_sim
```

### 3. Install simulation deps + CuRobo

```bash
cd RoboTwin_Evaluation
bash script/_install.sh
```

- If you hit a **CuRobo config path** error, run:
  ```bash
  python script/update_embodiment_config_path.py
  ```
- If 3D features fail to install, a failed **pytorch3d** build will not affect core
  functionality (only 3D data paths).
- **ffmpeg** is required — install from https://ffmpeg.org/ and verify with
  `ffmpeg -version`.

> ⚠️ **CuRobo is the trickiest dependency.** Install it carefully — it is prone to
> **version mismatches with your PyTorch/CUDA build**. If `_install.sh` fails on
> CuRobo, use the manual installation below and pin versions to match your PyTorch.

### 4. Download assets (RoboTwin-OD, texture library, embodiments)

```bash
bash script/_download_assets.sh
```
If you hit Hugging Face rate limits, log in first: `huggingface-cli login`.

Expected layout:
```
assets
├── background_texture
├── embodiments
│   ├── embodiment_1
│   │   ├── config.yml
│   │   └── ...
│   └── ...
├── objects
└── ...
```

### 5. Manual installation (only if step 3 failed)

```bash
# requirements
pip install -r requirements.txt

# pytorch3d
pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable"

# CuRobo (install carefully — watch PyTorch version compatibility)
cd envs
git clone https://github.com/NVlabs/curobo.git
cd curobo
pip install -e . --no-build-isolation
cd ../..
```

**Patch mplib (important).** Find where mplib is installed with `pip show mplib`,
then edit `mplib/planner.py` around line 807 to remove `or collide`:

```python
# before
if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:
    return {"status": "screw plan failed"}

# after
if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:
    return {"status": "screw plan failed"}
```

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
