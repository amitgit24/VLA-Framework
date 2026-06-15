import os, sys, subprocess, atexit
from pathlib import Path

import numpy as np

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)
sys.path.append(parent_directory)

from qwen_model_behaviour_code import QwenActionExpertBehaviourCode

# Populated by get_model() from YAML config
_SWAP_RB: bool = False
_DEBUG_VIDEO: str = ""
_ffmpeg_proc = None  # type: subprocess.Popen | None


def _ensure_ffmpeg(w: int, h: int) -> None:
    """Open an ffmpeg pipe on first swapped frame if debug_video_path is set."""
    global _ffmpeg_proc
    if _ffmpeg_proc is not None:
        return
    Path(_DEBUG_VIDEO).parent.mkdir(parents=True, exist_ok=True)
    _ffmpeg_proc = subprocess.Popen(
        [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", "10",
            "-i", "pipe:0",
            "-vcodec", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
            _DEBUG_VIDEO,
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )


def close_debug_video() -> None:
    """Finalise the debug video file. Safe to call multiple times."""
    global _ffmpeg_proc
    if _ffmpeg_proc is not None:
        try:
            _ffmpeg_proc.stdin.close()
            _ffmpeg_proc.wait()
        except Exception:
            pass
        _ffmpeg_proc = None


# Ensure clean finalisation when the process exits
atexit.register(close_debug_video)


def encode_obs(observation):
    input_rgb_arr = [
        observation["observation"]["head_camera"]["rgb"],
        observation["observation"]["left_camera"]["rgb"],
        observation["observation"]["right_camera"]["rgb"],
    ]

    # R↔B channel swap: index reorder [2,1,0] moves R→B slot and B→R slot
    if _SWAP_RB:
        input_rgb_arr = [img[:, :, [2, 1, 0]] for img in input_rgb_arr]

    # Write swapped frames to debug video (3 cameras tiled side-by-side)
    if _SWAP_RB and _DEBUG_VIDEO:
        h = input_rgb_arr[0].shape[0]
        # yuv420p requires even height; crop one row if needed
        h = h if h % 2 == 0 else h - 1
        tiles = []
        for img in input_rgb_arr:
            if img.shape[0] != h:
                from PIL import Image as _PIL
                new_w = int(img.shape[1] * h / img.shape[0])
                # yuv420p requires even width per tile
                new_w = new_w if new_w % 2 == 0 else new_w - 1
                img = np.array(_PIL.fromarray(img).resize((new_w, h)))
            else:
                # ensure per-tile width is even before hstack
                w_tile = img.shape[1]
                if w_tile % 2 != 0:
                    img = img[:, :-1, :]
            tiles.append(img)
        tile = np.ascontiguousarray(np.concatenate(tiles, axis=1))  # (H, 3W, 3)
        _ensure_ffmpeg(tile.shape[1], tile.shape[0])
        if _ffmpeg_proc is not None:
            _ffmpeg_proc.stdin.write(tile.tobytes())

    input_state = observation["joint_action"]["vector"]
    return input_rgb_arr, input_state


def get_model(usr_args):
    global _SWAP_RB, _DEBUG_VIDEO
    _SWAP_RB = bool(usr_args.get("swap_rb_channels", False))
    _DEBUG_VIDEO = str(usr_args.get("debug_video_path", "") or "").strip()

    checkpoint_path = usr_args["model_path"]
    action_expert_path = usr_args.get("action_expert_path")
    mixed_transform_path = usr_args.get("mixed_transform_path")
    stats_dir = usr_args.get("stats_path")
    dataset_stats_path = None
    if stats_dir:
        candidate = os.path.join(stats_dir, "dataset_stats.json")
        if os.path.exists(candidate):
            dataset_stats_path = candidate
        else:
            parent_candidate = os.path.join(os.path.dirname(stats_dir), "dataset_stats.json")
            if os.path.exists(parent_candidate):
                dataset_stats_path = parent_candidate

    num_denoise_steps = usr_args.get("num_denoise_steps", 20)
    action_horizon = usr_args.get("action_horizon", 30)
    action_step = usr_args.get("action_step", 30)
    action_type = usr_args.get("action_type", "delta")
    use_ema = usr_args.get("use_ema", False)
    attn_layer = usr_args.get("attn_layer", None)

    use_soft_inpainting = usr_args.get("use_soft_inpainting", True)
    use_cubic_spline = usr_args.get("use_cubic_spline", False)
    use_gripper_correction = usr_args.get("use_gripper_correction", True)

    actions_to_execute = usr_args.get("actions_to_execute", 26)
    execute_in_n_steps = usr_args.get("execute_in_n_steps", 20)
    actions_to_keep = usr_args.get("actions_to_keep", 4)
    time_threshold_inpaint = usr_args.get("time_threshold_inpaint", 0.3)
    gripper_var_threshold = usr_args.get("gripper_var_threshold", 0.15)

    model = QwenActionExpertBehaviourCode(
        checkpoint_path=checkpoint_path,
        action_expert_path=action_expert_path,
        mixed_transform_path=mixed_transform_path,
        stats_dir=stats_dir,
        dataset_stats_path=dataset_stats_path,
        num_denoise_steps=num_denoise_steps,
        action_horizon=action_horizon,
        action_step=action_step,
        action_type=action_type,
        use_ema=use_ema,
        attn_layer=attn_layer,
        use_soft_inpainting=use_soft_inpainting,
        use_cubic_spline=use_cubic_spline,
        use_gripper_correction=use_gripper_correction,
        actions_to_execute=actions_to_execute,
        execute_in_n_steps=execute_in_n_steps,
        actions_to_keep=actions_to_keep,
        time_threshold_inpaint=time_threshold_inpaint,
        gripper_var_threshold=gripper_var_threshold,
    )
    model.custom_instruction = usr_args.get("custom_instruction")
    model.fixed_subtask = usr_args.get("fixed_subtask") or None
    return model


def eval(TASK_ENV, model, observation):
    if model.observation_window is None:
        if getattr(model, "custom_instruction", None):
            instruction = model.custom_instruction
        else:
            instruction = TASK_ENV.get_instruction()
        model.set_language(instruction)

    input_rgb_arr, input_state = encode_obs(observation)
    model.update_observation_window(input_rgb_arr, input_state)

    actions = model.get_action()

    for action in actions:
        TASK_ENV.take_action(action)
        observation = TASK_ENV.get_obs()
        input_rgb_arr, input_state = encode_obs(observation)
        model.update_observation_window(input_rgb_arr, input_state)


def reset_model(model):
    model.reset_obsrvationwindows()
