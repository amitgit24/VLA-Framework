# ABot-M0 — Accenture VLA Framework guide

**ABot-M0** is a general-purpose Vision-Language-Action foundation model for robotic
manipulation (AMAP CV Lab). It combines **Qwen3-VL-4B** (VLM) + a **DINOv2 / VGGT** 3D
spatial module + a **DiT diffusion action head**. Highlights:

- **Massive & unified data** — pre-trained on 6M+ open-source manipulation trajectories.
- **Action Manifold Learning (AML)** — predicts clean actions directly (not noise).
- **Modular 3D perception** — plug-and-play modules for 3D spatial understanding.

This guide wires ABot into the framework's **two pipelines** (like Pi_05):

- **Pipeline A — RoboTwin benchmark:** raw RoboTwin → LeRobot(+modality) → train ABot → evaluate in the RoboTwin simulator.
- **Pipeline B — Real robot:** collect/convert LeRobot data → finetune ABot → deploy on a real robot.

RoboTwin uses the **dual-arm, 14-dim** setup (`action_horizon = 50`).

---

## 1. Environment

```bash
conda create -n ABot python=3.10 -y
conda activate ABot
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
pip install -e ./vggt          # use the VENDORED vggt in THIS repo (provides vggt.models.vggt)
pip install -e .
```

Notes:

- **Use the vendored `vggt`.** ABot imports `vggt.models.vggt`; install the vendored `./vggt`
  (or prepend it to `PYTHONPATH`):
  ```bash
  export PYTHONPATH="$PWD:$PWD/vggt:$PYTHONPATH"
  ```
- **GPU / CUDA.** `requirements.txt` pins `torch 2.6.0+cu124` (supports up to **sm_90**; works on
  RTX 4090). On newer GPUs (e.g. **Blackwell / sm_120**) install a matching torch (≥ 2.7 / cu128)
  and rebuild `flash-attn` (and deepspeed) against it. Check with:
  ```bash
  python -c "import torch; print(torch.__version__, torch.cuda.get_arch_list(), torch.cuda.get_device_capability(0))"
  ```

---

## 2. Checkpoints — where they are & how to download

ABot training/eval needs three model pieces. `pretrain`/eval checkpoints are **loaded from
local paths** (`torch.load`) — the code does **not** auto-download them, so fetch them first.

| Piece | Where it lives | How to get it |
|---|---|---|
| **Base VLM** — `Qwen3-VL-4B-Instruct-Action` (Qwen3-VL-4B with ABot's action tokens) | in this repo: [`Qwen3-VL-4B-Instruct-Action/`](Qwen3-VL-4B-Instruct-Action/) | already present. Point `base_vlm` at this local folder. *(Do not use plain `Qwen/Qwen3-VL-4B-Instruct` — it lacks the action tokens.)* |
| **ABot-M0-Pretrain** (start point for training) | you choose a local dir | download from ModelScope `amap_cvlab/ABot-M0-Pretrain`, then set `pretrain_ckpt` to the `.pt` |
| **ABot-M0-RoboTwin2** (trained checkpoint for eval) | a run dir, e.g. `checkpoint_robotwin/` | download from HuggingFace `acvlab/ABot-M0-RoboTwin2` |
| **VGGT-1B** (3D backbone) | HF cache | **auto-downloaded** from `facebook/VGGT-1B` at model build (needs internet / warm HF cache). Launch scripts set `HF_ENDPOINT=https://hf-mirror.com`. |

Download commands (examples):
```bash
# trained RoboTwin checkpoint (for evaluation)
huggingface-cli download acvlab/ABot-M0-RoboTwin2 --local-dir checkpoint_robotwin
# pretrain checkpoint (for training) — via ModelScope
pip install modelscope
modelscope download --model amap_cvlab/ABot-M0-Pretrain --local_dir <your_pretrain_dir>
```

**Checkpoint dir layout** (what the loader expects): the `.pt` at
`<run_dir>/checkpoints/<step>.pt`, with `config.yaml` and `dataset_statistics.json` in
`<run_dir>`. In each checkpoint's `config.yaml`, set `base_vlm` to your **local**
`Qwen3-VL-4B-Instruct-Action` path (downloaded checkpoints may carry a stale absolute path). If
a downloaded `checkpoints/<step>.pt` is a broken symlink, repoint it at the real `.pt`.

Model zoo & data:
- Models: `acvlab` on HuggingFace · `amap_cvlab/ABot-M0-Pretrain` on ModelScope.
- ABot meta-data: ModelScope `amap_cvlab/Abot-M0-MetaData`.
- RoboTwin LeRobot data (pre-converted): HuggingFace `StarVLA/RoboTwin-Randomized`.

---

## 3. Data format

ABot reads **LeRobot v2.1, video-mode**, dual-arm **14-dim**, via a GR00T-style dataloader plus a
per-dataset **`meta/modality.json`**. For RoboTwin the robot_type is `"robotwin"` →
`AgilexDataConfig`, expecting:

```
observation.state   float32[14]   # [L_j1..6, L_grip, R_j1..6, R_grip]
action              float32[14]   # same layout, absolute joint qpos (sampled as a 50-step horizon)
observation.images.cam_high / .cam_left_wrist / .cam_right_wrist   # video (h264)
task_index          -> language instruction
```

This is the **same LeRobot v2.1 layout the framework produces** (the same one Pi_05/BFL use for
dual-arm joint data) — the only extra file ABot needs is `meta/modality.json`, written by
[`framework_tools/prepare_robotwin_for_abot.py`](framework_tools/prepare_robotwin_for_abot.py).
Load ABot datasets with `lerobot_version="v2.0"` (ABot's label for the v2.x path — do **not**
pass the literal `"v2.1"`).

---

## 4. Pipeline A — RoboTwin benchmark

**Prepare data.** Get RoboTwin data as LeRobot v2.1 video-mode, dual-arm 14-dim — convert raw
RoboTwin HDF5 with the framework's converter using the **joint lane (14-dim)** (e.g. Pi_05
`examples/convert_robotwin --source joint`, or BFL `data_conversion/robotwin_data_lerobot`), or
download `StarVLA/RoboTwin-Randomized`. Then add the modality file per dataset:
```bash
python framework_tools/prepare_robotwin_for_abot.py /path/to/<lerobot_dataset_dir>
```

**Register the mixture.** ABot training reads a named mixture (`data_mix`) from
`ABot/dataloader/gr00t_lerobot/mixtures.py` (the `robotwin` mixture expects datasets under
`robotwin/Clean` and `robotwin/Randomized`, `robot_type="robotwin"`, `lerobot_version="v2.0"`).
`mixtures.py` validates **all** dataset roots at import — if you only have RoboTwin, set
`DATASETS_ROOT` to a dir containing the referenced sub-paths, trim `mixtures.py` to the
`robotwin` block, or add a minimal custom mixture pointing at your dataset.

**Train.**
```bash
# examples/Robotwin/train_files/run_robotwin_train.sh — set:
#   base_vlm       = <repo>/Qwen3-VL-4B-Instruct-Action
#   pretrain_ckpt  = <your ABot-M0-Pretrain .pt>
#   data_root_dir  = parent of your robotwin/ datasets
#   data_mix       = robotwin
bash examples/Robotwin/train_files/run_robotwin_train.sh
```
Runs via `accelerate` + DeepSpeed ZeRO-2; `action_dim=14`, `action_horizon=50`; starts from the
pretrain checkpoint (`reload_modules: qwen_vl_interface, action_model`).

**Evaluate in the framework's RoboTwin simulator.** ABot eval is client/server and uses the
same `get_model`/`eval`/`reset_model` contract as every framework policy, so it plugs into
[`RoboTwin_Evaluation/`](../../RoboTwin_Evaluation/):
```bash
# terminal 1 — ABot env: start the policy server
CUDA_VISIBLE_DEVICES=0 python deployment/model_server/server_policy.py \
    --ckpt_path <run_dir>/checkpoints/<step>.pt --port 5694 --use_bf16

# terminal 2 — framework_sim env: point RoboTwin at THIS framework's evaluator
#   edit examples/Robotwin/eval_files/eval.sh:  ROBOTWIN_PATH=<repo>/RoboTwin_Evaluation
#   edit deploy_policy.yml: host/port/policy_ckpt_path/unnorm_key/action_mode
cd examples/Robotwin/eval_files
bash eval.sh <task_name> demo_clean my_run 0 0
```

---

## 5. Pipeline B — Real robot

1. **Collect/convert LeRobot data** (dual-arm, 14-dim, 3 cams) via the framework's `Dataset/`
   guide, then add the modality file with `framework_tools/prepare_robotwin_for_abot.py`.
2. **Finetune** ABot on it (register a minimal mixture pointing at your dataset; §4).
3. **Deploy** — client/server, your hardware replaces the sim:
   ```bash
   # terminal 1 — ABot env: server on your finetuned checkpoint
   python deployment/model_server/server_policy.py --ckpt_path <run_dir>/checkpoints/<step>.pt --port 5694 --use_bf16
   # terminal 2 — your robot: fill the 3 hardware functions, then run
   python deployment/real_robot/deploy_real_robot.py \
       --ckpt <run_dir>/checkpoints/<step>.pt --host 127.0.0.1 --port 5694 \
       --instruction "handover the block"
   ```
   [`deployment/real_robot/deploy_real_robot.py`](deployment/real_robot/deploy_real_robot.py)
   reuses ABot's `ModelClient`; implement `read_cameras()` / `read_state()` / `send_action()`
   for your dual-arm rig (14-dim).

---

## 6. Smoke tests

[`tests_smoke/`](tests_smoke/) has small scripts to sanity-check the connection: build a tiny
ABot-format dataset (`make_abot_smoke_dataset.py`), load it with ABot's dataloader
(`abot_load_test.py`), and load a checkpoint + run inference (`abot_infer_test.py`).
