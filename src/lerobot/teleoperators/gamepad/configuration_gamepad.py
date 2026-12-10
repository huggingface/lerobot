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

from dataclasses import dataclass, field
from math import isfinite

from ..config import TeleoperatorConfig
from ..joint_jog import JointJogConfig


@TeleoperatorConfig.register_subclass("gamepad")
@dataclass
class GamepadTeleopConfig(TeleoperatorConfig):
    use_gripper: bool = True
    # Use hidapi instead of pygame for controllers that pygame cannot detect reliably.
    hidapi_fallback: bool = False


@TeleoperatorConfig.register_subclass("gamepad_base")
@dataclass
class GamepadBaseTeleopConfig(TeleoperatorConfig):
    device_index: int = 0
    forward_axis: int = 1
    lateral_axis: int = 0
    yaw_axis: int = 2
    invert_forward: bool = True
    invert_lateral: bool = True
    invert_yaw: bool = True
    enable_button: int = 4
    deadzone: float = 0.15
    linear_speed: float = 0.1
    lateral_speed: float = 0.1
    angular_speed: float = 30.0
    joint_jog: JointJogConfig = field(default_factory=JointJogConfig)
    jog_axis: int = 3
    selection_hat: int = 0

    def __post_init__(self) -> None:
        for value in (
            self.device_index,
            self.forward_axis,
            self.lateral_axis,
            self.yaw_axis,
            self.enable_button,
            self.jog_axis,
            self.selection_hat,
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    "Gamepad device, axis, button, and hat indices must be nonnegative integers."
                )
        if len({self.forward_axis, self.lateral_axis, self.yaw_axis}) != 3:
            raise ValueError("Base axes must be distinct.")
        if self.joint_jog.names and self.jog_axis in {self.forward_axis, self.lateral_axis, self.yaw_axis}:
            raise ValueError("Joint jog axis must be separate from base axes.")
        if not isfinite(self.deadzone) or not 0 <= self.deadzone < 1:
            raise ValueError("deadzone must be finite and between 0 (inclusive) and 1 (exclusive).")
        if any(not isfinite(v) or v < 0 for v in (self.linear_speed, self.lateral_speed, self.angular_speed)):
            raise ValueError("Gamepad speeds must be finite and nonnegative.")
