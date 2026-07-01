"""Policy transforms for a single-arm robot (6-DoF arm + 1 gripper = 7-dim).

Modeled on `aloha_policy.py` / `libero_policy.py`, but for ONE arm:

  state  = [j1, j2, j3, j4, j5, j6, gripper]                 # 7 dims
  action = [j1, j2, j3, j4, j5, j6, gripper]                 # 7 dims
  images = one 3rd-person "base" camera (required)
           + optionally one "wrist" camera

The same transforms run for BOTH training and inference, so whatever keys you
feed here at deploy time must match what the RepackTransform produces from the
LeRobot dataset (see `LeRobotSingleArmDataConfig` in training/config.py).

To adapt to your own single-arm robot you normally only touch the RepackTransform
in the train config (camera key names, state/action keys) — not this file.
"""

import dataclasses
from typing import ClassVar

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

# Number of real state/action dims for a 6-DoF arm + 1 gripper.
SINGLE_ARM_DIM = 7


def make_single_arm_example() -> dict:
    """A random input example for the single-arm policy (for smoke tests)."""
    return {
        "state": np.ones((SINGLE_ARM_DIM,)),
        "images": {
            "base": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            "wrist": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
        },
        "prompt": "do something",
    }


def _parse_image(image) -> np.ndarray:
    """Coerce an image to uint8 HWC (LeRobot often stores float32 CHW)."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:  # CHW -> HWC
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class SingleArmInputs(transforms.DataTransformFn):
    """Map single-arm data → model inputs.

    Expected (after the RepackTransform):
      - state:  [7]
      - images: {"base": HxWx3 | 3xHxW}  and optionally {"wrist": ...}
      - actions: [action_horizon, 7]  (training only)
      - prompt:  str (optional)

    pi0 supports one 3rd-person + two wrist views. A single-arm robot fills the
    base + left-wrist slots; the right-wrist slot is padded (and masked out for
    pi0, kept for pi0-FAST, matching the Libero policy convention).
    """

    # Which model is being used (set automatically from the model config).
    model_type: _model.ModelType = _model.ModelType.PI0

    # All input camera keys must be in this set.
    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("base", "wrist")

    def __call__(self, data: dict) -> dict:
        in_images = {k: _parse_image(v) for k, v in data["images"].items()}

        extra = set(in_images) - set(self.EXPECTED_CAMERAS)
        if extra:
            raise ValueError(f"Unexpected camera(s) {sorted(extra)}; expected subset of {self.EXPECTED_CAMERAS}")
        if "base" not in in_images:
            raise ValueError("SingleArmInputs requires a 'base' (3rd-person) camera.")

        base_image = in_images["base"]
        images = {"base_0_rgb": base_image}
        image_masks = {"base_0_rgb": np.True_}

        # One wrist camera → left-wrist slot; masked False if absent.
        if "wrist" in in_images:
            images["left_wrist_0_rgb"] = in_images["wrist"]
            image_masks["left_wrist_0_rgb"] = np.True_
        else:
            images["left_wrist_0_rgb"] = np.zeros_like(base_image)
            image_masks["left_wrist_0_rgb"] = np.False_

        # Right-wrist slot is always padded for a single-arm robot.
        images["right_wrist_0_rgb"] = np.zeros_like(base_image)
        image_masks["right_wrist_0_rgb"] = (
            np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_
        )

        inputs = {
            "image": images,
            "image_mask": image_masks,
            "state": data["state"],
        }

        # Actions only exist during training; padding to the model dim is handled downstream.
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class SingleArmOutputs(transforms.DataTransformFn):
    """Map model outputs → single-arm actions (drop the padding dims).

    The model emits `model.action_dim` (=32) columns; keep the first 7.
    Change `action_dim` if your robot has a different action width.
    """

    action_dim: int = SINGLE_ARM_DIM

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.action_dim])}
