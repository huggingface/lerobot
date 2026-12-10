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

"""Optional joint jogging shared by keyboard and gamepad base teleoperators."""

import logging
import time
from dataclasses import dataclass, field
from math import isfinite

from lerobot.lerobot_types import RobotObservation


@dataclass
class JointJogConfig:
    # Host-native position feature names, e.g. left_shoulder_pan.pos or z.pos.
    names: tuple[str, ...] = ()
    speed: float = 5.0  # native units per second
    max_target_error: float = 5.0
    limits: dict[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(set(self.names)) != len(self.names) or any(not name.endswith(".pos") for name in self.names):
            raise ValueError("Joint jogging needs unique .pos feature names.")
        if any(not isfinite(v) or v <= 0 for v in (self.speed, self.max_target_error)):
            raise ValueError("Joint jog speed and maximum target error must be finite and positive.")
        if self.limits.keys() - set(self.names):
            raise ValueError("Joint limits must refer to configured joint names.")
        for bounds in self.limits.values():
            if len(bounds) != 2 or not all(isfinite(v) for v in bounds) or bounds[0] > bounds[1]:
                raise ValueError("Joint limits must be finite [minimum, maximum] pairs.")


class JointJogger:
    """Jog one selected joint, retaining targets for the others until reset."""

    def __init__(self, config: JointJogConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self._targets: dict[str, float] = {}
        self._observed: dict[str, float] = {}
        self._fresh = False
        self._index = 0
        self._selection = 0
        self._last_time: float | None = None

    def observe(self, observation: RobotObservation) -> None:
        values = {name: float(observation[name]) for name in self.config.names}
        if any(not isfinite(value) for value in values.values()):
            raise ValueError("Joint jogging requires finite measured positions.")
        self._observed = values
        self._fresh = True

    def action(self, direction: float, selection: int = 0) -> dict[str, float]:
        if not self.config.names:
            return {}
        if not self._fresh:
            raise RuntimeError(
                "Pass observation=robot.get_observation() to teleop.get_action() for each joint jog action."
            )
        self._fresh = False
        now = time.monotonic()
        dt = 0.0 if self._last_time is None else min(now - self._last_time, 0.1)
        self._last_time = now
        if not self._targets:
            self._targets = dict(self._observed)
        if selection and selection != self._selection:
            self._index = (self._index + selection) % len(self.config.names)
            logging.info("Jogging joint: %s", self.config.names[self._index])
        self._selection = selection
        name = self.config.names[self._index]
        if not isfinite(direction):
            raise ValueError("Joint jog input must be finite.")
        if direction:
            target = self._targets[name] + max(-1.0, min(1.0, direction)) * self.config.speed * dt
            measured = self._observed[name]
            target = max(
                measured - self.config.max_target_error, min(measured + self.config.max_target_error, target)
            )
            if name in self.config.limits:
                low, high = self.config.limits[name]
                target = max(low, min(high, target))
            self._targets[name] = target
        return dict(self._targets)
