"""Pipeline A eval/inference path: load the trained checkpoint the way the RoboTwin
deploy bridge does (create_trained_policy) and run policy.infer on a mock obs."""
import dataclasses, os, sys
import numpy as np
for p in ("src", "."):
    if p not in sys.path: sys.path.insert(0, p)
from openpi.training import config as _config
from openpi.policies import policy_config as _pc

SCR = os.environ["SCR"]
base = _config.get_config("pi05_multi_task_full")
cfg = dataclasses.replace(
    base, name="smoke_pi05_test",
    data=dataclasses.replace(base.data, repo_id="smoke_stapler_old"),
    assets_base_dir=os.path.join(SCR, "assets"),
    checkpoint_base_dir=os.path.join(SCR, "checkpoints"),
)
ckpt = os.path.join(SCR, "checkpoints/smoke_pi05_test/smoke/2")
asset_id = os.listdir(os.path.join(ckpt, "assets"))[0]
print("[eval] loading policy from", ckpt, "asset_id", asset_id)
policy = _pc.create_trained_policy(cfg, ckpt, robotwin_repo_id=asset_id)

H, W = 240, 320
obs = {
    "images": {
        "cam_high":        np.random.randint(0, 256, (3, H, W), np.uint8),
        "cam_left_wrist":  np.random.randint(0, 256, (3, H, W), np.uint8),
        "cam_right_wrist": np.random.randint(0, 256, (3, H, W), np.uint8),
    },
    "state": np.zeros(16, np.float32),   # endpose lane = 16-dim
    "prompt": "move the stapler onto the pad",
}
out = policy.infer(obs)
actions = np.asarray(out["actions"])
print("[eval] EVAL INFER OK -> actions shape", actions.shape, "dtype", actions.dtype)
assert actions.ndim == 2, actions.shape
print("[eval] ALL PASS")
