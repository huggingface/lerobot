# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

"""Resolve the action and observation features shared by recording and rollout."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

from lerobot.configs import PipelineFeatureType
from lerobot.controllers import ControlledRobot
from lerobot.datasets import aggregate_pipeline_dataset_features, create_initial_features
from lerobot.lerobot_types import RobotAction
from lerobot.utils.constants import ACTION
from lerobot.utils.feature_utils import build_dataset_frame, combine_feature_dicts, hw_to_dataset_features

if TYPE_CHECKING:
    from lerobot.processor import DataProcessorPipeline
    from lerobot.robots import Robot
    from lerobot.teleoperators import Teleoperator


def controlled_action_layouts(robot: Robot) -> list[dict[str, type]]:
    """Return the action sets a controlled robot accepts: all its actions, or the controller inputs alone.

    The list is empty for other robots, whose processors may change the action names.
    """
    if not isinstance(robot, ControlledRobot):
        return []
    full, controller_inputs = robot.action_features, robot.controller.action_features
    if not controller_inputs or controller_inputs == full:
        return [full]
    return [full, controller_inputs]


def processed_action_names(processor: DataProcessorPipeline, action: dict[str, type | tuple]) -> list[str]:
    """Return the exact action keys the processor outputs, which `build_dataset_frame` looks up."""
    features = processor.transform_features(create_initial_features(action=action))
    return list(features.get(PipelineFeatureType.ACTION, {}))


def _unique_action_names(names: Collection[str]) -> set[str]:
    unique = set(names)
    if len(unique) != len(names):
        raise ValueError(f"Duplicate action names: {list(names)}")
    return unique


def _describe_name_mismatch(actual: set[str], expected: set[str]) -> str:
    return f"missing {sorted(expected - actual)}, unknown {sorted(actual - expected)}"


def validate_action_names(names: Collection[str], expected: Collection[str]) -> None:
    """Require the same action names, allowing the processor and policy to use different orders."""
    actual = _unique_action_names(names)
    required = _unique_action_names(expected)
    if actual != required:
        raise ValueError(f"Action names do not match: {_describe_name_mismatch(actual, required)}")


def resolve_action_layout(
    layouts: Sequence[Mapping[str, type | tuple]], names: Sequence[str] | None, *, width: int | None = None
) -> dict[str, type | tuple]:
    """Return the matching layout in the robot's declared order.

    Names must match exactly, regardless of order. Without names, the width must identify a single layout.
    """
    if names is None:
        candidates = [layout for layout in layouts if layout and len(layout) == width]
        if len(candidates) != 1:
            widths = [len(layout) for layout in layouts]
            raise ValueError(
                f"Cannot select a layout of width {width} without action names. Available widths: {widths}"
            )
        return dict(candidates[0])

    if width is not None and len(names) != width:
        raise ValueError(f"Expected {width} action names, got {len(names)}")
    actual = _unique_action_names(names)
    matches = [layout for layout in layouts if layout and layout.keys() == actual]
    if len(matches) == 1:
        return dict(matches[0])
    if matches:
        raise ValueError(f"Ambiguous action names: {list(names)}")

    differences = [_describe_name_mismatch(actual, set(layout)) for layout in layouts]
    raise ValueError(f"Unsupported action layout of width {len(names)}: " + " or ".join(differences))


def build_action_frame(features: dict[str, dict], action: RobotAction) -> dict[str, np.ndarray]:
    """Build a dense action frame for replay. Live controllers can accept partial updates."""
    try:
        frame = build_dataset_frame(features, action, prefix=ACTION)
    except KeyError as error:
        raise ValueError(f"Cannot record an action missing {error}") from error

    # Check the stored float32 values: None becomes NaN and a finite input can overflow.
    values = frame[ACTION]
    if values.shape != tuple(features[ACTION]["shape"]):
        raise ValueError(f"Expected one scalar per recorded action component, got shape {values.shape}")
    finite = np.isfinite(values)
    if not finite.all():
        invalid = [features[ACTION]["names"][i] for i in np.flatnonzero(~finite)]
        raise ValueError(f"Cannot record non-finite action components: {invalid}")
    return frame


def aggregate_recording_features(
    teleop_action_processor: DataProcessorPipeline | None,
    robot_observation_processor: DataProcessorPipeline,
    action: dict[str, type | tuple],
    observation: dict[str, type | tuple],
    *,
    teleop: Teleoperator | None = None,
    action_layouts: Sequence[Mapping[str, type | tuple]] = (),
    use_videos: bool = True,
) -> dict[str, dict]:
    """Build the dataset columns from the processed actions and observations.

    Args:
        teleop_action_processor: The pipeline applied to recorded inputs, or `None` for direct policy outputs.
        robot_observation_processor: The pipeline applied to robot observations.
        action: A dictionary of action feature names to their types.
        observation: A dictionary of observation feature names to their types/shapes.
        teleop: The teleoperator whose actions are recorded. Used only with `action_layouts`.
        action_layouts: The action sets a controlled robot accepts. The processed action keys must match
            one exactly, and that layout defines the action columns and their order.
        use_videos: Whether to store images as videos.

    Returns:
        A dictionary of features formatted for a Hugging Face LeRobot Dataset.

    Raises:
        ValueError: If the processed actions do not identify a unique action layout.
    """
    if action_layouts:
        # Validate before dataset conversion strips prefixes such as "action.".
        if teleop_action_processor is None:
            names = list(action)
        else:
            source = teleop.action_features if teleop is not None else action
            names = processed_action_names(teleop_action_processor, source)
        action = resolve_action_layout(action_layouts, names)

    if action_layouts or teleop_action_processor is None:
        action_columns = hw_to_dataset_features(action, ACTION, use_video=use_videos)
    else:
        action_columns = aggregate_pipeline_dataset_features(
            pipeline=teleop_action_processor,
            initial_features=create_initial_features(action=action),
            use_videos=use_videos,
        )
    return combine_feature_dicts(
        action_columns,
        aggregate_pipeline_dataset_features(
            pipeline=robot_observation_processor,
            initial_features=create_initial_features(observation=observation),
            use_videos=use_videos,
        ),
    )
