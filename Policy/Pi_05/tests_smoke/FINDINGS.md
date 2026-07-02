# Pi_05 pipeline smoke tests — findings

End-to-end smoke test of **both** Pi_05 pipelines on a fresh, guide-built environment
(2× RTX PRO 6000 Blackwell). Goal: confirm each stage runs and surface problems.

- **Pipeline A (RoboTwin benchmark):** env → convert HDF5→LeRobot → validate → norm stats → train → eval-infer
- **Pipeline B (real robot / teleop):** collection env → collect LeRobot → (re-encode) → norm stats → train → real-robot deploy-infer

Envs were built under **distinct names** so nothing on the machine was clobbered:
`.venv_pi05_test` (uv) and conda `lerobot_collect_test`. Datasets/checkpoints/assets used
throwaway names (`smoke_*`) under the LeRobot cache and a scratch dir.

## Result: both pipelines work END-TO-END, but only after 4 dependency fixes

A clean `uv sync` per the guide produces an environment that **cannot train** until the
versions below are corrected. Conversion (image-mode) and env imports pass on the raw lock;
everything that loads a LeRobot dataset or runs training/inference fails.

| # | Problem (reproduced on the fresh guide-built env) | Where | Fix that made the test pass |
|---|---|---|---|
| 1 | `datasets==5.0.0` breaks LeRobot 0.1.0 loading (`torch.stack(... "timestamp")` gets a `Column`, not tensors). Also a dataset *created* under datasets 5.0.0 embeds a `List` feature type unreadable by datasets 3.x. | `Policy/Pi_05` uv.lock (datasets unconstrained → floats to 5.0.0) | pin `datasets==2.19.0` + `pyarrow>=15,<17`, then (re)convert under that pin |
| 2 | `beartype==0.22.9` breaks openpi's jaxtyping runtime typecheck: `Forward reference "ArrayTree" unimportable … TrainState`. Blocks the train step. | uv.lock | pin `beartype==0.19.0` |
| 3 | `torchcodec` in the lock is built for **CUDA 13** (`libnvrtc.so.13`) but torch is **cu126** → video-mode LeRobot datasets can't be decoded for training. Only hits **Pipeline B** (teleop data is video-mode); Pipeline A uses image-mode parquet and is unaffected. | uv.lock | `pip install torchcodec==0.4.0` (torch-2.7/cu126 compatible) |
| 4 | Data-collection env: `pip install lerobot==0.1.0` from **PyPI** installs an ancient API — `lerobot/common/datasets/` has `pusht.py, aloha.py …` but **no `lerobot_dataset.py` / `LeRobotDataset`**, which the `Dataset/README.md` collection script imports. Also does not pull HF `datasets`. | `Dataset/requirements-data-collection.txt` | install lerobot from the **same git rev openpi pins** (`huggingface/lerobot@0cf8648…`) instead of PyPI `0.1.0` |

Confirmed caveat (already documented in `Dataset/README.md` Step 3): the collection script
writes **AV1** MP4 by default; re-encode to H.264 before training/eval. Verified real.

## What passed (with fixes applied)

| Stage | Command / script | Result |
|---|---|---|
| Env creation (guide §1) | `GIT_LFS_SKIP_SMUDGE=1 UV_PROJECT_ENVIRONMENT=.venv_pi05_test uv sync` | builds; openpi/jax(2 GPU)/torch/sapien import |
| A. Convert | `step1_convert_to_lerobot.py move_stapler_pad smoke_stapler_old --num-episodes 2` | 2 eps, endpose 16-dim |
| A. Validate | `step4_validate_dataset.py --repo-id … --fast` | images OK |
| A. Norm stats + train | `pi05_train_smoke.py` (CONFIG_NAME=pi05_multi_task_full) | norm stats + 2 steps + checkpoint |
| A. Eval infer | `eval_infer_smoke.py` | actions `(50, 16)` |
| B. Collect | `collect_smoke.py` | single-arm v2.1 dataset (av1 → re-encoded h264) |
| B. Norm stats + train | `pi05_train_smoke.py` (CONFIG_NAME=pi05_single_arm_full) | norm stats + 2 steps + checkpoint |
| B. Real-robot deploy | `deploy_smoke.py` (drives `inference/real_robot_inference/deploy_real_robot.py`) | actions `(50, 7)` |

Notes: batch_size must be divisible by visible GPU count (2 GPUs → use even bs, or pin
`CUDA_VISIBLE_DEVICES=0`); multi-GPU without pinning hit an NCCL clique-init hang, single-GPU
was clean. Full fine-tune needs ≥ ~70 GB (mem-fraction 0.5 OOM'd; 0.9 was fine).

## How to run

From `Policy/Pi_05`, with the (fixed) env python and `SCR` pointing at a scratch dir:

```bash
export SCR=/tmp/pi05_smoke; mkdir -p $SCR
PY=.venv_pi05_test/bin/python
# A: convert one task, then:
CONFIG_NAME=pi05_multi_task_full REPO_ID=smoke_stapler_old CUDA_VISIBLE_DEVICES=0 \
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 $PY tests_smoke/pi05_train_smoke.py
CUDA_VISIBLE_DEVICES=0 $PY tests_smoke/eval_infer_smoke.py
# B: collect (in the collection env), re-encode to h264, then:
CONFIG_NAME=pi05_single_arm_full REPO_ID=smoke_single_arm2 CUDA_VISIBLE_DEVICES=0 \
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 $PY tests_smoke/pi05_train_smoke.py
CUDA_VISIBLE_DEVICES=0 $PY tests_smoke/deploy_smoke.py
```

These are throwaway smoke tests, not a committed suite — safe to delete.

## Durable fix — applied & verified

The version problems above are now fixed at the source (not just pip band-aids):

- **`Policy/Pi_05/pyproject.toml`** — added explicit pins for the transitive-via-lerobot
  deps and capped beartype: `beartype>=0.19,<0.20`, `datasets>=3,<4`, `pyarrow>=15,<17`,
  `torchcodec==0.4.0`. Then **regenerated `uv.lock`** → resolves `datasets 3.6.0`,
  `beartype 0.19.0`, `torchcodec 0.4.0`, `pyarrow 16.1.0`, `fsspec 2025.3.0` (torch stays 2.7.1).
  (`datasets==2.19` was rejected — it caps `fsspec<=2024.3.1` vs openpi's `fsspec>=2024.6.0`;
  `datasets 3.x` is the correct window: no `Column` regression, compatible fsspec.)
- **`Dataset/requirements-data-collection.txt`** — install lerobot from the **git rev**
  (`huggingface/lerobot@0cf8648…`, has the `LeRobotDataset` v2.1 API) instead of PyPI
  `0.1.0`; pin `datasets>=3,<4` + `pyarrow>=15,<17`.

**Verified from scratch (not the patched throwaway env):**
- Fresh `uv sync` from the regenerated lock → **convert + norm-stats + 2-step train + eval-infer `(50,16)`** all PASS.
- Fresh conda env from the fixed requirements → `LeRobotDataset` import + collection smoke PASS;
  a dataset written by the collection env (git lerobot) **cross-loads** in the trainer env.

Note: the collection requirements install an *unconstrained* torch via git-lerobot, which
currently pulls large CUDA-13 wheels. Collection is CPU-only (no GPU/torchcodec needed), so it
works, but adding a CPU-torch or torch pin to that file would slim the download — optional.
