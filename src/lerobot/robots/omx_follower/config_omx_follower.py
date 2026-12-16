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

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from ..config import RobotConfig, hardware_address


@RobotConfig.register_subclass("omx_follower")
@dataclass
class OmxFollowerConfig(RobotConfig):
    # Port to connect to the arm
    port: str | None = hardware_address()

    disable_torque_on_disconnect: bool = True

    # `max_relative_target` limits the magnitude of the relative positional target vector for safety purposes.
    # Set this to a positive scalar to have the same value for all motors, or a dictionary that maps motor
    # names to the max_relative_target value for that motor.
    max_relative_target: float | dict[str, float] | None = None

    # `joint_limits` clips each goal position to a `(min, max)` range before it is sent to the arm, in the same
    # units as the actions (-100 to 100 by default, degrees when `use_degrees=True`, 0 to 100 for the gripper).
    # OMX arms use factory calibration (range 0 to 4095) and extended position mode, so neither LeRobot nor the
    # motors limit the joints to the arm's mechanical range: a leader arm can command a follower joint past its
    # mechanical stop, and the motor then keeps pushing against it. Measure the range of your own arm and set it
    # here, e.g. `--robot.joint_limits="{shoulder_lift: [-64.0, 43.0]}"`. Joints that are not listed are not
    # clipped. `None` (default) disables clipping.
    joint_limits: dict[str, tuple[float, float]] | None = None

    # cameras
    cameras: dict[str, CameraConfig] = field(default_factory=dict)

    # Set to `True` for backward compatibility with previous policies/dataset
    use_degrees: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.joint_limits is not None:
            for joint, (min_limit, max_limit) in self.joint_limits.items():
                if min_limit > max_limit:
                    raise ValueError(
                        f"joint_limits for '{joint}' must be (min, max), got ({min_limit}, {max_limit})."
                    )
