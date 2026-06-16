"""RoboTwin eval bridge for the in-repo π0.5 policy.

This loads the trained policy directly from THIS repo (openpi
`create_trained_policy`) — no external `pi_model` — and drives it inside the
RoboTwin simulator. State encoding and the take_action control space are governed
by the active lane (Pi_05/robotwin_lanes.py), so eval always matches whatever the
data was converted/trained with:

  endpose lane → 16-dim EE pose,  take_action(..., 'ee')
  joint   lane → 14-dim joints,   take_action(..., 'qpos')

RoboTwin's script/eval_policy.py calls: get_model(usr_args) → eval(env, model, obs) → reset_model(model).
"""

import os
import sys

import numpy as np

# ── Make the in-repo modules importable ──────────────────────────────────────
#   inference/simualation_inference/deploy_policy.py → parents[2] == Pi_05/
_THIS = os.path.abspath(__file__)
PI05_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS)))
for _p in (PI05_ROOT, os.path.join(PI05_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import robotwin_lanes  # noqa: E402
from openpi.policies import policy_config as _policy_config  # noqa: E402
from openpi.training import config as _config  # noqa: E402

# Camera order fed to the model — MUST match the training repack
# (observation.images.cam_high / cam_left_wrist / cam_right_wrist).
CAMERA_ORDER = ["cam_high", "cam_left_wrist", "cam_right_wrist"]

# Channel order: the proven reference (RoboTwin policy/pi05/pi_model.py) feeds the
# RoboTwin rgb through as-is (only HWC→CHW, no BGR swap). Keep that to match the
# trained checkpoints. Set True only if you retrain on a dataset stored in BGR.
FEED_BGR = False


# ── Observation encoding ──────────────────────────────────────────────────────
def encode_obs(observation):
    """RoboTwin live obs → (rgb list aligned to CAMERA_ORDER, state vector)."""
    cams = observation["observation"]
    rgb_by_name = {
        "cam_high":        cams["head_camera"]["rgb"],
        "cam_left_wrist":  cams["left_camera"]["rgb"],
        "cam_right_wrist": cams["right_camera"]["rgb"],
    }
    input_rgb_arr = [rgb_by_name[name] for name in CAMERA_ORDER]
    input_state = robotwin_lanes.state_from_live_obs(observation)   # lane-driven (14 or 16)
    return input_rgb_arr, input_state


# ── Policy wrapper (keeps the interface deploy/eval expects) ──────────────────
class Pi05Policy:
    def __init__(self, train_config_name, model_name, checkpoint_id, pi0_step,
                 checkpoint_dir=None, default_instruction=None):
        self.pi0_step = pi0_step
        self.observation_window = None
        self._instruction = default_instruction
        self._images = None
        self._state = None

        train_config = _config.get_config(train_config_name)
        if checkpoint_dir is None:
            checkpoint_dir = os.path.join(
                PI05_ROOT, "checkpoints", train_config_name, str(model_name), str(checkpoint_id)
            )
        if not os.path.exists(checkpoint_dir):
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_dir}\n"
                "Pass usr_args['checkpoint_dir'] or place the checkpoint at "
                "checkpoints/<train_config>/<model_name>/<checkpoint_id>."
            )
        # Auto-detect the norm-stats asset id saved inside the checkpoint (its folder
        # name may differ from the config repo_id), mirroring policy/pi05/pi_model.py.
        assets_dir = os.path.join(checkpoint_dir, "assets")
        robotwin_repo_id = None
        if os.path.isdir(assets_dir):
            entries = [e for e in os.listdir(assets_dir) if os.path.isdir(os.path.join(assets_dir, e))]
            if entries:
                robotwin_repo_id = entries[0]
        # Loads the model + its norm stats from the checkpoint, and applies the
        # config's data/model transforms (AlohaInputs/Outputs + Delta/Normalize).
        self._policy = _policy_config.create_trained_policy(
            train_config, checkpoint_dir, robotwin_repo_id=robotwin_repo_id
        )

    def set_language(self, instruction):
        self._instruction = instruction

    def reset_obsrvationwindows(self):
        self.observation_window = None
        self._images = None
        self._state = None

    def update_observation_window(self, rgb_list, state):
        images = {}
        for name, rgb in zip(CAMERA_ORDER, rgb_list):
            img = np.asarray(rgb)
            if FEED_BGR and img.ndim == 3 and img.shape[-1] == 3:
                img = img[..., ::-1]                  # RGB → BGR
            images[name] = np.transpose(img, (2, 0, 1))  # HWC → CHW
        self._images = images
        self._state = np.asarray(state, dtype=np.float32)
        self.observation_window = True

    def get_action(self):
        obs = {"images": self._images, "state": self._state}
        if self._instruction is not None:
            obs["prompt"] = self._instruction
        return np.asarray(self._policy.infer(obs)["actions"])   # (action_horizon, action_dim)


# ── RoboTwin entry points ─────────────────────────────────────────────────────
def get_model(usr_args):
    return Pi05Policy(
        train_config_name=usr_args["train_config_name"],
        model_name=usr_args["model_name"],
        checkpoint_id=usr_args["checkpoint_id"],
        pi0_step=usr_args.get("pi0_step", 50),
        checkpoint_dir=usr_args.get("checkpoint_dir"),
        default_instruction=usr_args.get("custom_instruction"),
    )


def eval(TASK_ENV, model, observation):
    if model.observation_window is None and model._instruction is None:
        model.set_language(TASK_ENV.get_instruction())

    input_rgb_arr, input_state = encode_obs(observation)
    model.update_observation_window(input_rgb_arr, input_state)

    actions = model.get_action()[: model.pi0_step]
    action_type = robotwin_lanes.lane().action_type   # "ee" (endpose) | "qpos" (joint)

    for action in actions:
        TASK_ENV.take_action(action, action_type=action_type)
        observation = TASK_ENV.get_obs()
        input_rgb_arr, input_state = encode_obs(observation)
        model.update_observation_window(input_rgb_arr, input_state)


def reset_model(model):
    model.reset_obsrvationwindows()
