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
"""Configuration for the DJI Ryze Tello drone."""

from dataclasses import dataclass

from ..config import RobotConfig

# Normalized stick commands in [-1, 1], in dataset order. Positive is forward, right, up and clockwise.
TELLO_ACTION_KEYS = ("forward.vel", "right.vel", "up.vel", "yaw.vel")


@RobotConfig.register_subclass("tello")
@dataclass
class TelloConfig(RobotConfig):
    """Configuration for a DJI Ryze Tello drone, controlled over the drone's own Wi-Fi network.

    The Tello needs no calibration.

    Args:
        host (`str`, *optional*, defaults to `"192.168.10.1"`):
            IP address of the drone. The default is the drone's address on its own Wi-Fi network.
        takeoff (`bool`, *optional*, defaults to `False`):
            Take off at the end of `connect()`. Without it the drone stays on the ground and only streams
            video and telemetry. It always lands on `disconnect()`.
        max_speed (`int`, *optional*, defaults to 25):
            RC stick value, out of 100, sent for an action of 1.0.
        min_battery (`int`, *optional*, defaults to 20):
            Lowest battery percentage at which `connect()` takes off.
        command_timeout_s (`float`, *optional*, defaults to 0.25):
            Seconds without a new action after which the drone is sent neutral sticks, so it hovers instead
            of repeating the last command. It keeps hovering until the next action or `disconnect()`.
        id (`str | None`, *optional*):
            Drone identifier.
        calibration_dir (`pathlib.Path | None`, *optional*):
            Unused: the Tello needs no calibration.
    """

    host: str = "192.168.10.1"
    takeoff: bool = False
    max_speed: int = 25
    min_battery: int = 20
    command_timeout_s: float = 0.25

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0 < self.max_speed <= 100:
            raise ValueError(f"max_speed must be in (0, 100]; got {self.max_speed}")
        if self.command_timeout_s <= 0:
            raise ValueError(f"command_timeout_s must be positive; got {self.command_timeout_s}")
