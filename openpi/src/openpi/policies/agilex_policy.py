import dataclasses
from typing import ClassVar, Literal

import einops
import numpy as np

from openpi import transforms

_LEFT_ARM_END = 7
_RIGHT_ARM_END = 14
_ARM_MODES = ("left", "right", "dual")


def _validate_arm_mode(arm_mode: str) -> None:
    if arm_mode not in _ARM_MODES:
        raise ValueError(f"arm_mode must be one of {_ARM_MODES}, got {arm_mode!r}")


def _mask_inactive_arm(value: np.ndarray, arm_mode: Literal["left", "right", "dual"]) -> np.ndarray:
    """Returns the value with dimensions belonging to the inactive arm set to zero."""
    if arm_mode == "dual":
        return np.asarray(value)

    value = np.array(value, copy=True)
    if value.shape[-1] < _RIGHT_ARM_END:
        raise ValueError(f"Expected at least {_RIGHT_ARM_END} dimensions, got shape {value.shape}")
    if arm_mode == "left":
        value[..., _LEFT_ARM_END:_RIGHT_ARM_END] = 0
    elif arm_mode == "right":
        value[..., :_LEFT_ARM_END] = 0
    else:
        raise ValueError(f"arm_mode must be one of {_ARM_MODES}, got {arm_mode!r}")
    return value


def make_agilex_example() -> dict:
    """Creates a random input example for the Agilex policy."""
    return {
        "state": np.ones((14,)),
        "images": {
            "cam_high": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            "cam_left_wrist": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            "cam_right_wrist": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
        },
        "prompt": "do something",
    }


@dataclasses.dataclass(frozen=True)
class AgilexInputs(transforms.DataTransformFn):
    """Inputs for the Agilex policy.

    Expected inputs:
    - images: dict[name, img] where img is [channel, height, width]. name must be in EXPECTED_CAMERAS.
    - state: [14]
    - actions: [action_horizon, 14]
    """

    # The expected cameras names. All input cameras must be in this set. Missing cameras will be
    # replaced with black images and the corresponding `image_mask` will be set to False.
    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = (
        "cam_high",
        "cam_left_wrist",
        "cam_right_wrist",
    )

    # Select which arm dimensions are active. This must be applied consistently when computing normalization
    # statistics, training, distilling, and running inference.
    arm_mode: Literal["left", "right", "dual"] = "dual"

    def __post_init__(self) -> None:
        _validate_arm_mode(self.arm_mode)

    def __call__(self, data: dict) -> dict:
        data = _decode_agilex(data)

        in_images = data["images"]
        if set(in_images) - set(self.EXPECTED_CAMERAS):
            raise ValueError(f"Expected images to contain {self.EXPECTED_CAMERAS}, got {tuple(in_images)}")

        # Assume that base image always exists.
        base_image = in_images["cam_high"]

        images = {
            "base_0_rgb": base_image,
        }
        image_masks = {
            "base_0_rgb": np.True_,
        }

        # Add the extra images.
        extra_image_names = {
            "left_wrist_0_rgb": "cam_left_wrist",
            "right_wrist_0_rgb": "cam_right_wrist",
        }
        for dest, source in extra_image_names.items():
            if source in in_images:
                images[dest] = in_images[source]
                image_masks[dest] = np.True_
            else:
                images[dest] = np.zeros_like(base_image)
                image_masks[dest] = np.False_

        state = np.asarray(data["state"])
        state = _mask_inactive_arm(state, self.arm_mode)

        inputs = {
            "image": images,
            "image_mask": image_masks,
            "state": state,
        }

        # Actions are only available during training.
        if "actions" in data:
            actions = np.asarray(data["actions"])
            actions = _mask_inactive_arm(actions, self.arm_mode)
            inputs["actions"] = actions

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class AgilexOutputs(transforms.DataTransformFn):
    """Outputs for the Agilex policy."""

    # Keep the standard 14-dimensional output contract, but zero the inactive arm in single-arm modes.
    arm_mode: Literal["left", "right", "dual"] = "dual"

    def __post_init__(self) -> None:
        _validate_arm_mode(self.arm_mode)

    def __call__(self, data: dict) -> dict:
        # Only return the first 14 joint and gripper dimensions.
        actions = np.asarray(data["actions"][:, :14])
        actions = _mask_inactive_arm(actions, self.arm_mode)
        return {"actions": actions}


def _decode_agilex(data: dict) -> dict:
    # state is [left_arm_joint_angles, left_arm_gripper, right_arm_joint_angles, right_arm_gripper]
    # dim sizes: [6, 1, 6, 1]
    state = np.asarray(data["state"])

    def convert_image(img):
        img = np.asarray(img)
        # Convert to uint8 if using float images.
        if np.issubdtype(img.dtype, np.floating):
            img = (255 * img).astype(np.uint8)
        # Convert from [channel, height, width] to [height, width, channel].
        return einops.rearrange(img, "c h w -> h w c")

    images = data["images"]
    images_dict = {name: convert_image(img) for name, img in images.items()}

    data["images"] = images_dict
    data["state"] = state
    return data
