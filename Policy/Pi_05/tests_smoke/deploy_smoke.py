"""Pipeline B real-robot deploy: load the single-arm checkpoint via the NEW
deploy_real_robot.build_policy() and run one policy.infer with mock obs
(the exact obs the runner's control loop builds)."""
import importlib.util, os, sys, types
import numpy as np

PI05 = os.getcwd()
DEPLOY = os.path.join(PI05, "inference/real_robot_inference/deploy_real_robot.py")
spec = importlib.util.spec_from_file_location("deploy_real_robot", DEPLOY)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

SCR = os.environ["SCR"]
args = types.SimpleNamespace(
    train_config="pi05_single_arm_full",
    checkpoint=os.path.join(SCR, "checkpoints/smoke_pi05_test/smoke/2"),
    instruction="pick up the bottle and keep it upright",
)
print("[deploy] building policy from", args.checkpoint)
policy = mod.build_policy(args)

H, W = 120, 160
obs = {
    "state": np.zeros(7, np.float32),
    "images": {
        "base":  np.random.randint(0, 256, (H, W, 3), np.uint8),
        "wrist": np.random.randint(0, 256, (H, W, 3), np.uint8),
    },
    "prompt": args.instruction,
}
actions = np.asarray(policy.infer(obs)["actions"])
print("[deploy] DEPLOY INFER OK -> actions shape", actions.shape)
assert actions.shape[1] == 7, actions.shape
print("[deploy] ALL PASS")
