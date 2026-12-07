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

"""Local simulation selected by an Asimov CLI host; no robot network transport is opened."""

import math

from lerobot.envs.configs import AsimovSimEnvConfig
from lerobot.lerobot_types import RobotAction
from lerobot.utils.decorators import check_if_not_connected

from ..sim_robot import SimRobot, SimRobotConfig
from .config_asimov import AsimovConfig
from .constants import BASE_ACTIONS


def is_simulation_host(host: str) -> bool:
    """Recognize the explicit local simulator selector, including a DNS-style trailing dot."""
    return host.lower().rstrip(".").endswith(".simulation")


class AsimovSimRobot(SimRobot):
    """The Asimov command limits around the shared simulation lifecycle."""

    record_sent_action = True

    def __init__(self, config: AsimovConfig) -> None:
        cameras = {}
        for name, camera in config.cameras.items():
            if camera.type != "asimov" or name not in {"front", "overview"}:
                raise ValueError(
                    "Asimov simulation cameras must use type=asimov and names front or overview."
                )
            if camera.width is None or camera.height is None:
                raise ValueError("Simulation cameras need explicit width and height.")
            cameras[name] = (camera.width, camera.height)
        self._limits = (config.max_linear_velocity, config.max_lateral_velocity, config.max_angular_velocity)
        super().__init__(
            SimRobotConfig(
                id=config.id,
                calibration_dir=config.calibration_dir,
                env=AsimovSimEnvConfig(
                    fps=config.simulation_fps, cameras=cameras, velocity_limits=self._limits
                ),
            )
        )

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        unknown = set(action) - set(BASE_ACTIONS)
        if unknown:
            raise ValueError(f"Unknown Asimov actions: {sorted(unknown)}")
        command = {name: float(action.get(name, 0.0)) for name in BASE_ACTIONS}
        if not all(math.isfinite(value) for value in command.values()):
            raise ValueError("Asimov velocity commands must be finite.")
        command = {
            name: max(-limit, min(limit, command[name]))
            for name, limit in zip(BASE_ACTIONS, self._limits, strict=True)
        }
        if self.episode_ended:
            raise RuntimeError("The simulation episode ended; start a new episode before sending actions.")
        return super().send_action(command)
