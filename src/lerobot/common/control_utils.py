# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

########################################################################################
# Utilities
########################################################################################
import time
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from copy import copy
from typing import TYPE_CHECKING, Any, Protocol, TypeGuard

import numpy as np
import torch

from lerobot.policies import PreTrainedPolicy, prepare_observation_for_inference
from lerobot.utils.import_utils import _deepdiff_available, require_package

if TYPE_CHECKING or _deepdiff_available:
    from deepdiff import DeepDiff
else:
    DeepDiff = None

if TYPE_CHECKING:
    from lerobot.datasets import LeRobotDataset
    from lerobot.teleoperators import Teleoperator
from lerobot.lerobot_types import PolicyAction, RobotAction, RobotObservation
from lerobot.processor import (
    PolicyProcessorPipeline,
    policy_output_to_transition,
    transition_to_policy_action,
)
from lerobot.robots import Robot


def predict_action(
    observation: dict[str, np.ndarray],
    policy: PreTrainedPolicy,
    device: torch.device,
    preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction],
    use_amp: bool,
    task: str | None = None,
    robot_type: str | None = None,
):
    """
    Performs a single-step inference to predict a robot action from an observation.

    This function encapsulates the full inference pipeline:
    1. Prepares the observation by converting it to PyTorch tensors and adding a batch dimension.
    2. Runs the preprocessor pipeline on the observation.
    3. Feeds the processed observation to the policy to get a raw action.
    4. Runs the postprocessor pipeline on the raw action.
    5. Formats the final action by removing the batch dimension and moving it to the CPU.

    Args:
        observation: A dictionary of NumPy arrays representing the robot's current observation.
        policy: The `PreTrainedPolicy` model to use for action prediction.
        device: The `torch.device` (e.g., 'cuda' or 'cpu') to run inference on.
        preprocessor: The `PolicyProcessorPipeline` for preprocessing observations.
        postprocessor: The `PolicyProcessorPipeline` for postprocessing actions.
        use_amp: A boolean to enable/disable Automatic Mixed Precision for CUDA inference.
        task: An optional string identifier for the task.
        robot_type: An optional string identifier for the robot type.

    Returns:
        A `torch.Tensor` containing the predicted action, ready for the robot.
    """
    observation = copy(observation)
    with (
        torch.inference_mode(),
        torch.autocast(device_type=device.type) if device.type == "cuda" and use_amp else nullcontext(),
    ):
        # Convert to pytorch format: channel first and float32 in [0,1] with batch dimension
        observation = prepare_observation_for_inference(observation, device, task, robot_type)
        observation = preprocessor(observation)

        # Compute the next action with the policy
        # based on the current observation
        action = transition_to_policy_action(policy_output_to_transition(policy.select_action(observation)))

        action = postprocessor(action)

    return action


def sanity_check_dataset_name(repo_id, policy_cfg):
    """
    Validates the dataset repository name against the presence of a policy configuration.

    This function enforces a naming convention: a dataset repository ID should start with "eval_"
    if and only if a policy configuration is provided for evaluation purposes.

    Args:
        repo_id: The Hugging Face Hub repository ID of the dataset, or a local
            dataset name with no namespace.
        policy_cfg: The configuration object for the policy, or `None`.

    Raises:
        ValueError: If the naming convention is violated.
    """
    # Hub IDs are "namespace/name"; local recordings may pass a name with no slash.
    dataset_name = repo_id.split("/")[-1]
    # either repo_id doesnt start with "eval_" and there is no policy
    # or repo_id starts with "eval_" and there is a policy

    # Check if dataset_name starts with "eval_" but policy is missing
    if dataset_name.startswith("eval_") and policy_cfg is None:
        raise ValueError(
            f"Your dataset name begins with 'eval_' ({dataset_name}), but no policy is provided."
        )

    # Check if dataset_name does not start with "eval_" but policy is provided
    if not dataset_name.startswith("eval_") and policy_cfg is not None:
        raise ValueError(
            f"Your dataset name does not begin with 'eval_' ({dataset_name}), but a policy is provided ({policy_cfg.type})."
        )


def sanity_check_dataset_robot_compatibility(
    dataset: LeRobotDataset, robot: Robot, fps: int, features: dict
) -> None:
    """
    Checks if a dataset's metadata is compatible with the current robot and recording setup.

    This function compares key metadata fields (`robot_type`, `fps`, and `features`) from the
    dataset against the current configuration to ensure that appended data will be consistent.

    Args:
        dataset: The `LeRobotDataset` instance to check.
        robot: The `Robot` instance representing the current hardware setup.
        fps: The current recording frequency (frames per second).
        features: The dictionary of features for the current recording session.

    Raises:
        ValueError: If any of the checked metadata fields do not match.
    """
    require_package("deepdiff", extra="deepdiff-dep")

    from lerobot.utils.constants import DEFAULT_FEATURES

    fields = [
        ("robot_type", dataset.meta.robot_type, robot.robot_type),
        ("fps", dataset.fps, fps),
        ("features", dataset.features, {**features, **DEFAULT_FEATURES}),
    ]

    mismatches = []
    for field, dataset_value, present_value in fields:
        diff = DeepDiff(dataset_value, present_value, exclude_regex_paths=[r".*\['info'\]$"])
        if diff:
            mismatches.append(f"{field}: expected {present_value}, got {dataset_value}")

    if mismatches:
        raise ValueError(
            "Dataset metadata compatibility check failed with mismatches:\n" + "\n".join(mismatches)
        )


########################################################################################
# Teleoperator smooth handover helpers
# NOTE(Maxime): These functions use minimal type hints to maintain compatibility with utils
# being a root module.
########################################################################################


class ActuatedTeleoperator(Protocol):
    """A teleoperator whose arm can be driven: position feedback plus torque control."""

    def get_action(self) -> RobotAction: ...

    def send_feedback(self, feedback: dict[str, Any]) -> None: ...

    def enable_torque(self) -> None: ...

    def disable_torque(self) -> None: ...


def teleop_supports_feedback(teleop: Teleoperator) -> TypeGuard[ActuatedTeleoperator]:
    """Return True when the teleop can receive position feedback (is actuated).

    Actuated teleops (e.g. SO-101, OpenArmMini) have non-empty ``feedback_features``
    and expose ``enable_torque`` / ``disable_torque`` motor-control methods.

    TODO(Maxime): See if it is possible to unify this interface across teleops instead of duck-typing.
    """
    return (
        bool(teleop.feedback_features)
        and hasattr(teleop, "disable_torque")
        and hasattr(teleop, "enable_torque")
    )


def get_teleop_action(teleop: Teleoperator, observation: RobotObservation) -> RobotAction:
    """Read the action for this observation, including any wireless remote input.

    The remote arrives through the robot. Keep its original receipt time so that polling a cached
    observation cannot renew a command. Joint feedback can move an actuated leader.
    """
    if (
        "wireless_remote" in observation
        and not teleop_supports_feedback(teleop)
        and "wireless_remote" in teleop.feedback_features
    ):
        feedback = {"wireless_remote": observation["wireless_remote"]}
        if "wireless_remote_received_at" in observation:
            feedback["wireless_remote_received_at"] = observation["wireless_remote_received_at"]
        teleop.send_feedback(feedback)
    return teleop.get_action()


def teleop_smooth_move_to(
    teleop: ActuatedTeleoperator,
    target_pos: RobotAction,
    duration_s: float = 2.0,
    fps: int = 30,
    *,
    cancelled: Callable[[], bool] | None = None,
) -> None:
    """Smoothly move an actuated teleop to ``target_pos`` via linear interpolation.

    Requires the teleoperator to support feedback (i.e. have non-empty
    ``feedback_features`` and implement ``disable_torque`` / ``enable_torque``).

    ``target_pos`` is expected to be in the teleop's action/feedback key space.
    For homogeneous setups (e.g. SO-101 leader + SO-101 follower) this matches
    the robot action key space directly.

    TODO(Maxime): This blocks up to ``duration_s`` seconds; during this time the
    follower robot does not receive new actions, which could be an issue on LeKiwi.
    """
    if cancelled is not None and cancelled():
        return
    teleop.enable_torque()
    current = teleop.get_action()
    steps = max(int(duration_s * fps), 1)

    for step in range(steps + 1):
        if cancelled is not None and cancelled():
            return
        t = step / steps
        interp = {
            k: current[k] * (1 - t) + target_pos[k] * t if k in target_pos else current[k] for k in current
        }
        teleop.send_feedback(interp)
        time.sleep(1 / fps)


def neutral_base_action(keys: Iterable[str]) -> dict[str, float]:
    """Keep the base and joystick at rest while interpolating joint positions."""
    return dict.fromkeys((key for key in keys if key.endswith(".vel") or key.startswith("remote.")), 0.0)


def follower_smooth_move_to(
    robot: Any,
    current: RobotObservation,
    target: RobotAction,
    duration_s: float = 1.0,
    fps: int = 30,
    *,
    cancelled: Callable[[], bool] | None = None,
) -> None:
    """Move the follower's commanded joints from their starting positions to the teleop pose.

    A mobile robot can accept joint positions and velocity commands together. Keep the base
    and joystick at rest while the arm moves. Never send observed but uncommanded joints.
    """
    positions = [key for key in target if key.endswith((".pos", ".q"))]
    if not positions:
        return
    if missing := set(positions) - current.keys():
        raise ValueError(f"Smooth handover requires starting positions for {sorted(missing)}")
    neutral = neutral_base_action(target)
    steps = max(int(duration_s * fps), 1)
    for step in range(steps + 1):
        if cancelled is not None and cancelled():
            return
        t = step / steps
        interp = {key: current[key] * (1 - t) + target[key] * t for key in positions}
        robot.send_action({**neutral, **interp})
        time.sleep(1 / fps)
