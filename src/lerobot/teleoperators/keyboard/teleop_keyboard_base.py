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

"""Keyboard input mapped to planar base actions before device composition."""

from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.processor.keyboard_base_processor import (
    KeyboardToBaseActionProcessorStep,
    make_keyboard_base_processor,
)
from lerobot.utils.errors import DeviceNotConnectedError

from ..joint_jog import JointJogger
from .configuration_keyboard import KeyboardBaseTeleopConfig
from .teleop_keyboard import KeyboardTeleop


class KeyboardBaseTeleop(KeyboardTeleop):
    """Produce x.vel, y.vel (m/s), and theta.vel (deg/s) without consulting a robot."""

    config_class = KeyboardBaseTeleopConfig
    name = "keyboard_base"

    def __init__(self, config: KeyboardBaseTeleopConfig) -> None:
        super().__init__(config)
        self.config = config
        self.action_processor = make_keyboard_base_processor(
            KeyboardToBaseActionProcessorStep(
                key_bindings=dict(config.key_bindings),
                linear_speeds=config.linear_speeds,
                angular_speeds=config.angular_speeds,
            )
        )
        self._jogger = JointJogger(config.joint_jog)

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(("x.vel", "y.vel", "theta.vel", *self.config.joint_jog.names), float)

    def connect(self, calibrate: bool = True) -> None:
        super().connect(calibrate=calibrate)
        if not self.is_connected:
            raise DeviceNotConnectedError("Keyboard capture is unavailable; check desktop input permissions.")
        self.current_pressed.clear()
        while not self.event_queue.empty():
            self.event_queue.get_nowait()
        self.action_processor.reset()
        self._jogger.reset()

    def get_action(self, observation: RobotObservation | None = None) -> RobotAction:
        if observation is not None:
            self._jogger.observe(observation)
        keys = super().get_action(observation=observation)
        action = self.action_processor((keys, observation or {}))
        direction = int(self.config.increase_joint_key in keys) - int(self.config.decrease_joint_key in keys)
        selection = int(self.config.next_joint_key in keys) - int(self.config.previous_joint_key in keys)
        action.update(self._jogger.action(direction, selection))
        return action
