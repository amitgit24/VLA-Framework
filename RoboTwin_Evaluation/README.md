# Simulation & Evaluation

The simulation and evaluation backend of the **Accenture VLA Framework**. It provides
the bimanual manipulation simulator, task suite, and data-collection tools used to
evaluate policies trained elsewhere in the framework (see [`../Policy/`](../Policy/)).

## Overview

Use this component to:

- **Collect / replay** trajectory data for manipulation tasks.
- **Run the simulator** over the task suite with configurable embodiments and domain
  randomization.
- **Evaluate a trained policy** in simulation and record per-task results.

<p align="center">
  <img src="./assets/files/50_tasks.gif" width="100%">
</p>

## Set up the simulation environment

This sets up **one** shared environment (`framework_sim`) for simulation. It is the
**base environment used to evaluate policies** — it provides the simulator, task suite,
and data-collection tools only.

> ⚠️ **Policy-specific requirements are added on top, per policy.** `framework_sim`
> does **not** include a policy's training/inference dependencies. To evaluate a given
> policy, build this environment first, then install that policy's own requirements as
> described inside its folder under [`../Policy/`](../Policy/).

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

### 4. Download assets (object models, texture library, embodiments)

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

### Next: add the policy's requirements

Once `framework_sim` is built, it is only the **base** simulation environment. To
actually evaluate a policy, install that **policy's own requirements** on top — each
policy specifies them inside its folder under [`../Policy/`](../Policy/). See
[Policy evaluation](#policy-evaluation) below.

## Policy evaluation

Trained policies are evaluated in this simulator via the framework's policies. Each
policy in [`../Policy/`](../Policy/) ships its own evaluation entry point that drives
this backend and writes results into that policy's `eval_results/`. See the top-level
[README](../README.md#testing-a-policy-train-on-provided-data--evaluate-in-sim) and the
individual policy READMEs for the exact convert → train → evaluate flow.

The `script/` directory also provides standalone evaluation helpers:

- [`script/eval_policy.py`](script/eval_policy.py) — run evaluation directly.
- [`script/policy_model_server.py`](script/policy_model_server.py) /
  [`script/eval_policy_client.py`](script/eval_policy_client.py) — serve a policy and
  evaluate over a client/server split.

## Attribution

This component is a vendored fork of the **RoboTwin** platform
([RoboTwin-Platform/RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)). Fork
provenance and the exact base commit are recorded in
[`VENDOR_INFO.md`](./VENDOR_INFO.md); local modifications are captured in
`VENDOR_changes.patch`. For upstream usage documentation, refer to the RoboTwin
project.

## License

Released under the MIT license. See [LICENSE](./LICENSE) for details.
