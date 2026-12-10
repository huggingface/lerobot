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

"""Configurable pygame joystick mapping for planar bases and optional joint jogging."""

import importlib
import logging
from math import copysign, isfinite
from types import ModuleType
from typing import Any

from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.errors import DeviceNotConnectedError
from lerobot.utils.import_utils import require_package

from ..joint_jog import JointJogger
from ..teleoperator import Teleoperator
from .configuration_gamepad import GamepadBaseTeleopConfig


def _load_pygame() -> ModuleType:
    # Loading SDL during CLI registration can conflict with OpenCV on macOS.
    require_package("pygame", extra="gamepad")
    return importlib.import_module("pygame")


class GamepadBaseTeleop(Teleoperator):
    """Left stick translates, right stick turns; hold the configured enable button."""

    config_class = GamepadBaseTeleopConfig
    name = "gamepad_base"

    def __init__(self, config: GamepadBaseTeleopConfig) -> None:
        super().__init__(config)
        self.config = config
        self._joystick: Any = None
        self._pygame: Any = None
        self._jogger = JointJogger(config.joint_jog)

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(("x.vel", "y.vel", "theta.vel", *self.config.joint_jog.names), float)

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._joystick is not None

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        pygame = self._pygame = _load_pygame()
        pygame.display.init()
        pygame.joystick.init()
        try:
            if self.config.device_index >= pygame.joystick.get_count():
                raise DeviceNotConnectedError("No gamepad at the configured device_index.")
            self._joystick = pygame.joystick.Joystick(self.config.device_index)
            self._joystick.init()
            axes = [self.config.forward_axis, self.config.lateral_axis, self.config.yaw_axis]
            if self.config.joint_jog.names:
                axes.append(self.config.jog_axis)
                if self._joystick.get_numhats() <= self.config.selection_hat:
                    raise ValueError("Configured joint selection hat is unavailable.")
            if max(axes) >= self._joystick.get_numaxes():
                raise ValueError("Configured gamepad axis is unavailable.")
            if self.config.enable_button >= self._joystick.get_numbuttons():
                raise ValueError("Configured gamepad enable button is unavailable.")
            self._jogger.reset()
            logging.info(
                "Gamepad: %s; hold button %s to move.", self._joystick.get_name(), self.config.enable_button
            )
        except Exception:
            self.disconnect()
            raise

    def _axis(self, index: int, invert: bool = True) -> float:
        value = float(self._joystick.get_axis(index))
        if not isfinite(value):
            raise ValueError("Gamepad reported a non-finite axis.")
        magnitude = min(1.0, abs(value))
        if magnitude <= self.config.deadzone:
            return 0.0
        value = copysign((magnitude - self.config.deadzone) / (1.0 - self.config.deadzone), value)
        return -value if invert else value

    @check_if_not_connected
    def get_action(self, observation: RobotObservation | None = None) -> RobotAction:
        if observation is not None:
            self._jogger.observe(observation)
        pygame = self._pygame
        for event in pygame.event.get():
            if (
                event.type == pygame.JOYDEVICEREMOVED
                and event.instance_id == self._joystick.get_instance_id()
            ):
                self.disconnect()
                raise DeviceNotConnectedError("Gamepad disconnected.")
        enabled = bool(self._joystick.get_button(self.config.enable_button))
        action = {
            "x.vel": self._axis(self.config.forward_axis, self.config.invert_forward)
            * self.config.linear_speed
            if enabled
            else 0.0,
            "y.vel": self._axis(self.config.lateral_axis, self.config.invert_lateral)
            * self.config.lateral_speed
            if enabled
            else 0.0,
            "theta.vel": self._axis(self.config.yaw_axis, self.config.invert_yaw) * self.config.angular_speed
            if enabled
            else 0.0,
        }
        selection, direction = 0, 0.0
        if self.config.joint_jog.names:
            selection = int(self._joystick.get_hat(self.config.selection_hat)[0])
            direction = self._axis(self.config.jog_axis) if enabled else 0.0
        action.update(self._jogger.action(direction, selection))
        return action

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    def disconnect(self) -> None:
        if self._joystick is not None:
            self._joystick.quit()
            self._joystick = None
        self._jogger.reset()
        # Do not globally quit pygame: visualization/other input devices may own it.
