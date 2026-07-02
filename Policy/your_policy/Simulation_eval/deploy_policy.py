"""Deploy module for RoboTwin evaluation — fill the [TODO]s with your policy.

`RoboTwin_Evaluation/script/eval_policy.py` imports this module by name (see GUIDE.md)
and calls: get_model() once, then per episode reset_model(), then per control cycle
eval() -> which uses encode_obs(). Keep these four function signatures.
"""
import os
import sys

# Make this directory importable so `import your_model` (your code) resolves.
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# [TODO] import your model class, e.g.:
# from your_model import YourPolicy


def encode_obs(observation):
    """RoboTwin observation -> your model's input.

    Mirrors the raw-data schema, so preprocessing from data_conversion transfers here.
    """
    images = {
        "head":  observation["observation"]["head_camera"]["rgb"],
        "left":  observation["observation"]["left_camera"]["rgb"],
        "right": observation["observation"]["right_camera"]["rgb"],
    }
    state = observation["joint_action"]["vector"]   # (14,) [L_arm L_grip R_arm R_grip]

    # [TODO] if your training images used a different channel order, swap here
    # (reference exposes this via the `swap_rb_channels` YAML flag).
    return images, state


def get_model(usr_args):
    """Build and return your model from YAML/CLI args (usr_args is a dict)."""
    model_path = usr_args["model_path"]          # set in deploy_policy.yml / eval.sh
    stats_path = usr_args.get("stats_path")       # normalization stats from data_conversion

    # [TODO] construct your model, e.g.:
    # model = YourPolicy(
    #     checkpoint_path=model_path,
    #     stats_path=stats_path,
    #     action_type=usr_args.get("action_type", "delta"),
    #     ... other params read from usr_args ...
    # )
    # model.custom_instruction = usr_args.get("custom_instruction") or None
    # return model
    raise NotImplementedError("Implement get_model(): load your checkpoint and return the model.")


def eval(TASK_ENV, model, observation):
    """One control cycle: encode obs, get an action chunk, execute each in the sim."""
    # First frame of an episode: prime the observation window + language.
    if getattr(model, "observation_window", None) is None:
        instruction = getattr(model, "custom_instruction", None) or TASK_ENV.get_instruction()
        model.set_language(instruction)          # [TODO] adapt to your API

    images, state = encode_obs(observation)
    model.update_observation_window(images, state)   # [TODO] adapt to your API

    actions = model.get_action()                 # [TODO] your inference -> absolute qpos actions

    for action in actions:
        # IMPORTANT: the sim executes absolute qpos. If you trained on deltas, your model
        # must invert delta + de-normalize BEFORE returning actions here.
        # see https://robotwin-platform.github.io/doc/control-robot.md for control modes
        TASK_ENV.take_action(action, action_type="qpos")
        # TASK_ENV.take_action(action, action_type="ee")        # endpose: xyz+quat + gripper / arm
        # TASK_ENV.take_action(action, action_type="delta_ee")  # delta endpose + gripper
        observation = TASK_ENV.get_obs()
        images, state = encode_obs(observation)
        model.update_observation_window(images, state)


def reset_model(model):
    """Clear caches / observation window at the start of every episode."""
    # [TODO] e.g. model.reset_observation_window()
    pass
