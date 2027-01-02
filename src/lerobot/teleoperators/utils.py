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

from enum import Enum
from typing import TYPE_CHECKING, cast

from lerobot.utils.import_utils import make_device_from_device_class

from .config import TeleoperatorConfig

if TYPE_CHECKING:
    from .teleoperator import Teleoperator


class TeleopEvents(Enum):
    """Shared constants for teleoperator events across teleoperators."""

    SUCCESS = "success"
    FAILURE = "failure"
    RERECORD_EPISODE = "rerecord_episode"
    IS_INTERVENTION = "is_intervention"
    TERMINATE_EPISODE = "terminate_episode"


def make_teleoperator_from_config(
    config: TeleoperatorConfig, *, arm_action_prefix: str = ""
) -> "Teleoperator":
    # TODO(Steven): Consider just using the make_device_from_device_class for all types
    if config.type == "composite":
        from lerobot.processor import BaseInputMappingStep

        from .composite import CompositeTeleoperator, CompositeTeleoperatorConfig
        from .gamepad import GamepadTeleop

        config = cast(CompositeTeleoperatorConfig, config)
        base = make_teleoperator_from_config(config.base)
        if isinstance(base, GamepadTeleop) and base.config.use_gripper:
            raise ValueError("A gamepad base input requires --teleop.base.use_gripper=false.")
        if isinstance(base, GamepadTeleop) and base.config.right_stick_axis is None:
            base.right_stick_axis = "x"
        mapping_type = BaseInputMappingStep.get_known_choices().get(base.name)
        mapping = config.mapping
        if mapping is None:
            mapping = mapping_type() if mapping_type is not None else None
        elif mapping_type is None or not isinstance(mapping, mapping_type):
            raise ValueError(f"The base mapping must match the {base.name!r} base input.")
        devices = [(base, "")]
        if config.arm is not None:
            devices.append((make_teleoperator_from_config(config.arm), arm_action_prefix))
        return CompositeTeleoperator(devices, config, mapping=mapping)
    elif config.type == "keyboard":
        from .keyboard import KeyboardTeleop

        return KeyboardTeleop(config)
    elif config.type == "koch_leader":
        from .koch_leader import KochLeader

        return KochLeader(config)
    elif config.type == "omx_leader":
        from .omx_leader import OmxLeader

        return OmxLeader(config)
    elif config.type == "so100_leader":
        from .so_leader import SO100Leader

        return SO100Leader(config)
    elif config.type == "so101_leader":
        from .so_leader import SO101Leader

        return SO101Leader(config)
    elif config.type == "mock_teleop":
        from tests.mocks.mock_teleop import MockTeleop

        return MockTeleop(config)
    elif config.type == "gamepad":
        from .gamepad.teleop_gamepad import GamepadTeleop

        return GamepadTeleop(config)
    elif config.type == "keyboard_ee":
        from .keyboard.teleop_keyboard import KeyboardEndEffectorTeleop

        return KeyboardEndEffectorTeleop(config)
    elif config.type == "homunculus_glove":
        from .homunculus import HomunculusGlove

        return HomunculusGlove(config)
    elif config.type == "homunculus_arm":
        from .homunculus import HomunculusArm

        return HomunculusArm(config)
    elif config.type == "unitree_g1":
        from .unitree_g1 import UnitreeG1Teleoperator

        return UnitreeG1Teleoperator(config)
    elif config.type == "bi_so_leader":
        from .bi_so_leader import BiSOLeader

        return BiSOLeader(config)
    elif config.type == "openarm_leader":
        from .openarm_leader import OpenArmLeader

        return OpenArmLeader(config)
    elif config.type == "bi_openarm_leader":
        from .bi_openarm_leader import BiOpenArmLeader

        return BiOpenArmLeader(config)
    elif config.type == "openarm_mini":
        from .openarm_mini import OpenArmMini

        return OpenArmMini(config)  
    elif config.type == "ds4_arm":
        from .ds4_arm import DS4ArmTeleop

        return DS4ArmTeleop(config)
    elif config.type == "bi_openarm_mini":
        from .bi_openarm_mini import BiOpenArmMini

        return BiOpenArmMini(config)
    elif config.type == "rebot_102_leader":
        from .rebot_102_leader import RebotArm102Leader

        return RebotArm102Leader(config)
    elif config.type == "bi_rebot_102_leader":
        from .bi_rebot_102_leader import BiRebot102Leader

        return BiRebot102Leader(config)
    elif config.type == "metal_leader":
        from .metal_leader import MetalLeader

        return MetalLeader(config)
    elif config.type == "bi_metal_leader":
        from .bi_metal_leader import BiMetalLeader

        return BiMetalLeader(config)
    else:
        try:
            return cast("Teleoperator", make_device_from_device_class(config))
        except Exception as e:
            raise ValueError(f"Error creating robot with config {config}: {e}") from e
