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

"""The Metal arm in a sim env: its CAN bus reads the env's state and writes its action."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..sim_robot import register_twin
from ..yam_follower.mit_control import MitCommand
from ..yam_follower.sim import SimMitMotorsBus

if TYPE_CHECKING:
    from ..sim_robot import SimPort


class SimMetalMotorsBus(SimMitMotorsBus):
    """The Metal arm's CAN bus (`MetalMotorsBus`) in a sim env: YAM's MIT bus, plus Metal's confirmed commands.

    Every motor answers every frame: each feedback is fresh and confirms what was sent. A hold `preload`ed with
    torque off is what the motors apply once `enable`d, as on hardware.
    """

    def __init__(self, bus: Any, port: SimPort):
        super().__init__(bus, port)
        self._hold_gains: tuple[np.ndarray, np.ndarray] = (bus.hold_kp, bus.hold_kd)
        self._preload: dict[str, Any] = {}
        self._received = dict.fromkeys(self.motor_names, 0)

    def connect(self) -> None:
        super().connect()
        self._preload = {}

    def disconnect(self, release: bool = True) -> None:
        if release:
            self.disable_torque()

    def read_fresh(self) -> tuple[Any, np.ndarray, np.ndarray]:
        fresh: np.ndarray = np.ones(len(self.motor_names), dtype=bool)
        return self._states(), fresh, fresh & self.enabled

    def sample(self) -> tuple[Any, np.ndarray, dict[str, int]]:
        self._received = {name: count + 1 for name, count in self._received.items()}
        return self._states(), np.ones(len(self.motor_names), dtype=bool), dict(self._received)

    def enable_torque_at(self, hold: np.ndarray) -> None:
        self.preload(hold)
        self.enable()

    def preload(self, hold: np.ndarray) -> None:
        bus_kp, bus_kd = self._hold_gains
        self._preload = {
            name: MitCommand(float(value), 0.0, float(kp), float(kd), 0.0)
            for name, value, kp, kd in zip(self.motor_names[:-1], hold[:-1], bus_kp, bus_kd, strict=True)
        }
        self._preload[self.motor_names[-1]] = MitCommand(float(hold[-1]), 0.0, 0.0, 0.0, 0.0)

    def enable(self) -> None:
        self.enabled = True
        for name, command in self._preload.items():
            self.send_mit(name, command)

    def send_confirmed(self, commands: dict[str, Any], enabled: bool) -> list[str]:
        if enabled != self.enabled:
            return list(commands)
        if enabled:
            for name, command in commands.items():
                self.send_mit(name, command)
        else:
            self._preload.update(commands)
        return []


register_twin(
    "lerobot.robots.metal_follower.mit_bus.MetalMotorsBus",
    lambda bus, port, _: SimMetalMotorsBus(bus, port),
    steps_on_action=False,
)
