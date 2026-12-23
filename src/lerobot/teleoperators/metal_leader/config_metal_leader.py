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

"""Configuration of a Metal arm used as a leader."""

from copy import deepcopy
from dataclasses import MISSING, dataclass, field, fields
from typing import Any

from lerobot.robots.metal_follower import MetalFollowerConfig

from ..config import TeleoperatorConfig


def _follower_default(name: str) -> Any:
    source = MetalFollowerConfig.__dataclass_fields__[name]
    if source.default_factory is not MISSING:
        return field(default_factory=source.default_factory)
    return field(default=source.default)


@dataclass
class MetalLeaderConfig:
    """Settings of one Metal leader arm, which floats, gravity compensated, with a free gripper."""

    port: str
    initial_position_deg: list[float] | None = _follower_default("initial_position_deg")
    initial_tolerance_deg: float = _follower_default("initial_tolerance_deg")
    gravity_factors: list[float] = _follower_default("gravity_factors")
    urdf_path: str | None = None
    float_kd: list[float] = _follower_default("float_kd")
    coulomb_friction: list[float] = _follower_default("coulomb_friction")
    gripper_kd: float = 0.1
    use_degrees: bool = True
    control_frequency: float = _follower_default("control_frequency")
    feedback_timeout_s: float = _follower_default("feedback_timeout_s")

    def __post_init__(self) -> None:
        self.arm_config()

    def arm_config(self) -> MetalFollowerConfig:
        """Return the follower settings this leader runs with; building them validates the values."""
        values = {item.name: deepcopy(getattr(self, item.name)) for item in fields(MetalLeaderConfig)}
        return MetalFollowerConfig(idle_mode="float", gripper_kp=0.0, **values)


@TeleoperatorConfig.register_subclass("metal_leader")
@dataclass
class MetalLeaderTeleopConfig(TeleoperatorConfig, MetalLeaderConfig):
    """A Metal arm used as a leader.

    It never receives an action: it floats, gravity compensated, with a free gripper, and you move it by
    hand. The options have the meaning they have in `MetalFollowerRobotConfig`.

    Args:
        port (`str`):
            SocketCAN interface of the arm, such as `can1`.
        initial_position_deg (`list[float] | None`, *optional*):
            Position, in degrees, the arm must be in before torque is enabled; `None` skips this check.
        initial_tolerance_deg (`float`, *optional*, defaults to 11.5):
            Allowed distance from `initial_position_deg`, in degrees.
        gravity_factors (`list[float]`, *optional*):
            Per-joint multipliers of the gravity torques.
        urdf_path (`str | None`, *optional*):
            Local Metal URDF for gravity compensation, instead of the one downloaded from the Hub.
        float_kd (`list[float]`, *optional*):
            Damping gains of the six arm joints.
        coulomb_friction (`list[float]`, *optional*):
            Coulomb friction of each joint, in newton-metres; zeros disable its compensation.
        gripper_kd (`float`, *optional*, defaults to 0.1):
            Damping gain of the gripper, which has no position gain.
        use_degrees (`bool`, *optional*, defaults to `True`):
            Whether joints use degrees and the gripper 0 to 100. `False` gives radians and 0 to 1.
        control_frequency (`float`, *optional*, defaults to 100.0):
            Control loop frequency in hertz.
        feedback_timeout_s (`float`, *optional*, defaults to 0.3):
            Maximum age of each motor's feedback; older feedback stops control.
        id (`str | None`, *optional*):
            Teleoperator identifier.
        calibration_dir (`pathlib.Path | None`, *optional*):
            Unused: Metal has no calibration file.
    """

    def __post_init__(self) -> None:
        MetalLeaderConfig.__post_init__(self)
