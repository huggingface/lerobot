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

"""YAM in a sim env: its CAN bus reads the env's state and writes its action."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..sim_robot import register_twin
from .mit_control import MitCommand, MotorStates

if TYPE_CHECKING:
    from ..sim_robot import SimPort


# YAM's I2RT CAN timeout, in register ticks, which the robot requires its motors to have.
_YAM_CAN_TIMEOUT_TICKS = 8000


class SimMitMotorsBus:
    """YAM's CAN bus (`MitMotorsBus`) in a sim env: motor space, in radians, as the bus speaks.

    Each read of the motor states steps the env, as the arm's control loop polls the motors. The state is
    `<motor>.pos`, `.vel` and `.torque`. Each MIT command sets `<motor>.pos`, `.vel`, `.kp`, `.kd` and `.tau`, the
    feedforward torque: the env's motor applies `tau + kp * (pos - q) + kd * (vel - dq)` until the next command, as
    the motor's driver does. With torque off, the gains and torque are zero.
    """

    def __init__(self, bus: Any, port: SimPort):
        self.motor_names: tuple[str, ...] = bus.motor_names
        self.port: str = bus.port
        self._port = port
        self.enabled = False

    def connect(self) -> None:
        self.enabled = False

    def disconnect(self) -> None:
        self.disable_torque()

    def set_mit_mode(self) -> None:
        pass

    def can_timeouts(self) -> dict[str, int]:
        return dict.fromkeys(self.motor_names, _YAM_CAN_TIMEOUT_TICKS)

    def read_states(self) -> Any:
        self._port.step()
        return self._states()

    def enable_torque_at(self, hold: np.ndarray) -> None:
        self._limp(hold)
        self.enabled = True

    def send_mit(self, motor: str, command: Any) -> None:
        self._port.write_command(
            {
                f"{motor}.pos": command.position,
                f"{motor}.vel": command.velocity,
                f"{motor}.kp": command.kp,
                f"{motor}.kd": command.kd,
                f"{motor}.tau": command.torque,
            }
        )

    def disable_torque(self) -> None:
        if self.enabled:
            self._limp(np.zeros(len(self.motor_names)))
            self.enabled = False

    def _states(self) -> Any:
        state = self._port.read_state()
        return MotorStates(
            *(
                np.asarray([state[f"{motor}.{suffix}"] for motor in self.motor_names], dtype=float)
                for suffix in ("pos", "vel", "torque")
            )
        )

    def _limp(self, position: np.ndarray) -> None:
        """Command zero gains and torque, as the bus does around enabling and disabling torque."""
        for motor, value in zip(self.motor_names, position, strict=True):
            self.send_mit(motor, MitCommand(float(value), 0.0, 0.0, 0.0, 0.0))


register_twin(
    "lerobot.robots.yam_follower.yam_follower._YamMotorsBus",
    lambda bus, port, _: SimMitMotorsBus(bus, port),
    steps_on_action=False,
)
