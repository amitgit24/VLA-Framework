"""Isolated norm-stats + 2-step training smoke for the Pi_05 RoboTwin pipeline.

Everything is namespaced to throwaway name/dirs so nothing real is clobbered:
  - train config name = "smoke_pi05_test"  (assets go to $SCR/assets/smoke_pi05_test)
  - checkpoints       -> $SCR/checkpoints/smoke_pi05_test/smoke
  - dataset           = smoke_stapler_robotwin (the 3-episode converted set)
Run with Pi_05/.venv/bin/python from the Pi_05 root.
"""
import dataclasses
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.dirname(__file__))  # unused; cwd is Pi_05 root
PI05 = os.getcwd()
for p in (PI05, os.path.join(PI05, "src"), os.path.join(PI05, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

SCR = os.environ["SCR"]

from openpi.training import config as _config          # noqa: E402
from openpi.shared import normalize                     # noqa: E402
import compute_norm_stats as cns                        # noqa: E402
import train as train_mod                               # noqa: E402
import jax                                              # noqa: E402

print(f"[smoke] jax devices = {jax.device_count()}")

base = _config.get_config(os.environ.get("CONFIG_NAME", "pi05_multi_task_full"))
cfg = dataclasses.replace(
    base,
    name="smoke_pi05_test",
    exp_name="smoke",
    data=dataclasses.replace(base.data, repo_id=os.environ.get("REPO_ID", "smoke_stapler_robotwin")),
    batch_size=2,                # must be divisible by device_count (=2)
    num_train_steps=2,
    save_interval=1,
    keep_period=None,
    fsdp_devices=1,
    num_workers=0,
    wandb_enabled=False,
    overwrite=True,
    assets_base_dir=os.path.join(SCR, "assets"),
    checkpoint_base_dir=os.path.join(SCR, "checkpoints"),
)
print(f"[smoke] config ready: name={cfg.name} repo_id={cfg.data.repo_id} "
      f"steps={cfg.num_train_steps} bs={cfg.batch_size}")

# ── 1) norm stats (a few hundred frames is plenty for a smoke test) ────────────
data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
loader, n_batches = cns.create_torch_dataloader(
    data_config, cfg.model.action_horizon, cfg.batch_size, cfg.model, cfg.num_workers, max_frames=200
)
stats = {k: normalize.RunningStats() for k in ["state", "actions"]}
seen = 0
for batch in loader:
    for k in stats:
        stats[k].update(np.asarray(batch[k]))
    seen += 1
    if seen >= n_batches:
        break
norm_stats = {k: s.get_statistics() for k, s in stats.items()}
out = cfg.assets_dirs / data_config.repo_id
normalize.save(out, norm_stats)
print(f"[smoke] NORM STATS OK -> {out}/norm_stats.json")

# ── 2) two training steps (loads cached pi05_base, runs, checkpoints) ──────────
train_mod.main(cfg)
ckpt = cfg.checkpoint_dir
print(f"[smoke] TRAIN OK -> checkpoint dir {ckpt}")
print("[smoke] contents:", os.listdir(ckpt) if os.path.isdir(ckpt) else "MISSING")
print("[smoke] ALL PASS")
