#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

from lerobot.lerobot_types import (
    EnvAction,
    EnvTransition,
    PolicyAction,
    RobotAction,
    RobotObservation,
    TransitionKey,
)

from .base_input_mapping import BaseInputMappingStep
from .batch_processor import AddBatchDimensionProcessorStep
from .converters import (
    batch_to_transition,
    create_transition,
    from_tensor_to_numpy,
    identity_transition,
    observation_to_transition,
    policy_action_to_transition,
    policy_output_to_transition,
    robot_action_observation_to_transition,
    robot_action_to_transition,
    transition_to_batch,
    transition_to_observation,
    transition_to_policy_action,
    transition_to_prediction,
    transition_to_robot_action,
)
from .delta_action_processor import MapDeltaActionToRobotActionStep, MapTensorToDeltaActionDictStep
from .device_processor import DeviceProcessorStep
from .env_processor import IsaaclabArenaProcessorStep, LiberoProcessorStep
from .factory import (
    DefaultPolicyProcessorSteps,
    load_pretrained_policy_processors,
    make_default_policy_processor_steps,
    make_default_pre_post_processors,
    make_default_processors,
    make_default_robot_action_processor,
    make_default_robot_observation_processor,
    make_default_teleop_action_processor,
    make_policy_processor_pipelines,
)
from .gamepad_base_processor import GamepadToBaseActionProcessorStep
from .gym_action_processor import (
    Numpy2TorchActionProcessorStep,
    Numpy2TorchTeleopActionProcessorStep,
    Torch2NumpyActionProcessorStep,
)
from .hil_processor import (
    AddTeleopActionAsComplimentaryDataStep,
    AddTeleopEventsAsInfoStep,
    GripperPenaltyProcessorStep,
    GymHILAdapterProcessorStep,
    GymHILInfoAdapterStep,
    GymHILTeleopDataAdapterStep,
    ImageCropResizeProcessorStep,
    InterventionActionProcessorStep,
    RewardClassifierProcessorStep,
    TimeLimitProcessorStep,
)
from .hold_joints_processor import HoldUncommandedJointsProcessorStep
from .image_augmentation_processor import ImageAugmentationProcessorStep
from .joint_affine_processor import JointAffineProcessorStep
from .joint_reorder_processor import JointReorderProcessorStep
from .keyboard_base_processor import KeyboardToBaseActionProcessorStep
from .newline_task_processor import NewLineTaskProcessorStep
from .normalize_processor import (
    NormalizerProcessorStep,
    UnnormalizerProcessorStep,
    _NormalizationMixin,
    hotswap_stats,
)
from .observation_processor import VanillaObservationProcessorStep
from .pipeline import (
    ActionProcessorStep,
    ComplementaryDataProcessorStep,
    DataProcessorPipeline,
    DoneProcessorStep,
    IdentityProcessorStep,
    InfoProcessorStep,
    ObservationProcessorStep,
    PolicyActionProcessorStep,
    PolicyProcessorPipeline,
    ProcessorKwargs,
    ProcessorStep,
    ProcessorStepRegistry,
    RewardProcessorStep,
    RobotActionProcessorStep,
    RobotProcessorPipeline,
    TruncatedProcessorStep,
)
from .policy_robot_bridge import (
    PolicyActionToRobotActionProcessorStep,
    RobotActionToPolicyActionProcessorStep,
)
from .relative_action_processor import (
    AbsoluteActionsProcessorStep,
    RelativeActionsProcessorStep,
    bind_relative_anchor,
    to_absolute_actions,
    to_relative_actions,
)
from .rename_processor import RenameObservationsProcessorStep, rename_batch_keys, rename_keys, rename_stats
from .render_messages_processor import RenderRuntimeMessagesStep, RenderTrainingMessagesStep
from .tokenizer_processor import (
    ACTION_TOKENIZER_DIR,
    ActionTokenizerProcessorStep,
    TokenizerProcessorStep,
    decode_fast_actions,
    encode_fast_actions,
    fast_ids_to_paligemma_ids,
    paligemma_ids_to_fast_ids,
)

__all__ = [
    "BaseInputMappingStep",
    "GamepadToBaseActionProcessorStep",
    "HoldUncommandedJointsProcessorStep",
    "KeyboardToBaseActionProcessorStep",
    "ActionProcessorStep",
    "AddTeleopActionAsComplimentaryDataStep",
    "AddTeleopEventsAsInfoStep",
    "ComplementaryDataProcessorStep",
    "ImageAugmentationProcessorStep",
    "batch_to_transition",
    "create_transition",
    "from_tensor_to_numpy",
    "identity_transition",
    "observation_to_transition",
    "policy_action_to_transition",
    "policy_output_to_transition",
    "robot_action_observation_to_transition",
    "robot_action_to_transition",
    "transition_to_observation",
    "transition_to_policy_action",
    "transition_to_prediction",
    "transition_to_robot_action",
    "DeviceProcessorStep",
    "DoneProcessorStep",
    "EnvAction",
    "EnvTransition",
    "GymHILAdapterProcessorStep",
    "GymHILInfoAdapterStep",
    "GymHILTeleopDataAdapterStep",
    "GripperPenaltyProcessorStep",
    "hotswap_stats",
    "IdentityProcessorStep",
    "ImageCropResizeProcessorStep",
    "InfoProcessorStep",
    "InterventionActionProcessorStep",
    "JointAffineProcessorStep",
    "JointReorderProcessorStep",
    "DefaultPolicyProcessorSteps",
    "load_pretrained_policy_processors",
    "make_default_policy_processor_steps",
    "make_default_pre_post_processors",
    "make_default_processors",
    "make_default_teleop_action_processor",
    "make_default_robot_action_processor",
    "make_default_robot_observation_processor",
    "make_policy_processor_pipelines",
    "AbsoluteActionsProcessorStep",
    "RelativeActionsProcessorStep",
    "bind_relative_anchor",
    "MapDeltaActionToRobotActionStep",
    "MapTensorToDeltaActionDictStep",
    "NewLineTaskProcessorStep",
    "_NormalizationMixin",
    "NormalizerProcessorStep",
    "Numpy2TorchActionProcessorStep",
    "Numpy2TorchTeleopActionProcessorStep",
    "ObservationProcessorStep",
    "PolicyAction",
    "PolicyActionProcessorStep",
    "PolicyProcessorPipeline",
    "ProcessorKwargs",
    "ProcessorStep",
    "ProcessorStepRegistry",
    "RobotAction",
    "RobotActionProcessorStep",
    "RobotObservation",
    "rename_batch_keys",
    "rename_keys",
    "rename_stats",
    "RenameObservationsProcessorStep",
    "RenderRuntimeMessagesStep",
    "RenderTrainingMessagesStep",
    "RewardClassifierProcessorStep",
    "RewardProcessorStep",
    "DataProcessorPipeline",
    "IsaaclabArenaProcessorStep",
    "LiberoProcessorStep",
    "TimeLimitProcessorStep",
    "AddBatchDimensionProcessorStep",
    "RobotProcessorPipeline",
    "TokenizerProcessorStep",
    "ACTION_TOKENIZER_DIR",
    "ActionTokenizerProcessorStep",
    "decode_fast_actions",
    "encode_fast_actions",
    "fast_ids_to_paligemma_ids",
    "paligemma_ids_to_fast_ids",
    "Torch2NumpyActionProcessorStep",
    "RobotActionToPolicyActionProcessorStep",
    "PolicyActionToRobotActionProcessorStep",
    "transition_to_batch",
    "TransitionKey",
    "TruncatedProcessorStep",
    "to_absolute_actions",
    "to_relative_actions",
    "UnnormalizerProcessorStep",
    "VanillaObservationProcessorStep",
]
