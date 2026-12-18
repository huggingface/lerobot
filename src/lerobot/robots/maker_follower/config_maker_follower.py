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

"""Configuration shared by single-arm and bimanual Maker Arm followers."""

import math
from dataclasses import dataclass, field
from typing import Literal

from lerobot.cameras import CameraConfig

from ..config import RobotConfig
from ..yam_follower.mit_control import _GRIPPER_FRICTION_NM

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll")
MOTOR_NAMES = (*JOINT_NAMES, "gripper")
MAKER_FEATURE_NAMES = tuple(f"{name}.pos" for name in MOTOR_NAMES)
# Motor angles in degrees from the maker-arm SDK profile (maker_arm_v1.yaml): the mechanical stops,
# backed off by 0.05 rad. The zero pose is folded against the base with the gripper fully closed, at the
# stops of shoulder_lift, elbow_flex and the gripper.
JOINT_LIMITS_DEG = (
    (-158.2, 156.1),
    (-175.3, -3.2),
    (2.8, 236.1),
    (-65.2, 104.0),
    (-97.6, 78.0),
    (-153.2, 152.0),
)
# The gripper's stroke runs from its closed stop, at the zero pose, to fully open; actions stop at the limit.
GRIPPER_CLOSED_DEG = 0.0
GRIPPER_LIMIT_DEG = -2.5
GRIPPER_OPEN_DEG = -96.0
# How close to the zero pose, the folded rest, the arm must be for torque to go off on disconnect. A shoulder
# released further up can tip back past its balance point.
REST_TOLERANCE_DEG = 5.0
# Position ranges, in radians, an RS02 motor's firmware may map: ±12.5 up to firmware 0.2.2.11, ±12.57 after.
RS02_POSITION_RANGES_RAD = (12.5, 12.57)


@dataclass
class MakerFollowerConfig:
    """Settings of one Maker Arm follower, shared by the single-arm and bimanual robots."""

    port: str
    initial_position_deg: list[float] | None = field(default_factory=lambda: [0.0] * 6)
    initial_tolerance_deg: float = REST_TOLERANCE_DEG
    kp: list[float] = field(default_factory=lambda: [60.0, 150.0, 90.0, 30.0, 30.0, 30.0])
    kd: list[float] = field(default_factory=lambda: [4.0, 4.5, 3.0, 2.0, 2.0, 2.0])
    gripper_kp: float = 20.0
    gripper_kd: float = 0.5
    gripper_torque_limit_nm: float = 1.0
    gripper_hold_torque_nm: float = 0.5
    max_joint_speed_deg_s: float = 90.0
    max_gripper_speed: float = 3.0
    max_tracking_error_deg: float = 8.5
    gravity_compensation: bool = True
    gravity_factors: list[float] = field(default_factory=lambda: [1.0] * 6)
    urdf_path: str | None = None
    idle_mode: Literal["hold", "float"] = "hold"
    float_kd: list[float] = field(default_factory=lambda: [0.1] * 6)
    friction_compensation: bool = False
    coulomb_friction: list[float] = field(default_factory=lambda: [0.145, 0.141, 0.241, 0.23, 0.141, 0.134])
    return_speed_deg_s: float | None = 30.0
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    use_degrees: bool = True
    use_velocity_and_torque: bool = False
    control_frequency: float = 100.0
    feedback_timeout_s: float = 0.25
    command_timeout_s: float = 1.0
    rs02_position_range_rad: float | None = None

    def __post_init__(self) -> None:
        # A short list would shift the gripper's command onto an arm joint.
        for name in ("kp", "kd", "gravity_factors", "float_kd", "coulomb_friction"):
            if len(getattr(self, name)) != 6:
                raise ValueError(f"{name} must contain six values; got {len(getattr(self, name))}")
        # A negative factor flips the gravity torque, and a negative gain or friction pushes away from the target.
        for name in ("kp", "kd", "gravity_factors", "float_kd", "coulomb_friction"):
            if not all(math.isfinite(value) and value >= 0 for value in getattr(self, name)):
                raise ValueError(f"{name} must not be negative; got {getattr(self, name)}")
        if not (math.isfinite(self.gripper_kd) and self.gripper_kd >= 0):
            raise ValueError(f"gripper_kd must not be negative; got {self.gripper_kd}")
        # A speed or band below zero inverts the controller's clipping; the loop divides by its frequency, and
        # the return on disconnect by its speed; freshness is judged against the feedback timeout.
        # The blocked gripper's force limit is divided by its position gain.
        for name in (
            "initial_tolerance_deg",
            "gripper_kp",
            "gripper_torque_limit_nm",
            "max_joint_speed_deg_s",
            "max_gripper_speed",
            "max_tracking_error_deg",
            "control_frequency",
            "feedback_timeout_s",
            "command_timeout_s",
        ):
            if not (math.isfinite(value := getattr(self, name)) and value > 0):
                raise ValueError(f"{name} must be positive; got {value}")
        if self.return_speed_deg_s is not None and not (
            math.isfinite(self.return_speed_deg_s) and self.return_speed_deg_s > 0
        ):
            raise ValueError(f"return_speed_deg_s must be positive or null; got {self.return_speed_deg_s}")
        if self.initial_position_deg is not None:
            if len(self.initial_position_deg) != 6:
                raise ValueError(
                    f"initial_position_deg must contain six values or be null; got "
                    f"{len(self.initial_position_deg)}"
                )
            # No measured angle is far from a NaN, so one would switch its joint's check off.
            if not all(math.isfinite(value) for value in self.initial_position_deg):
                raise ValueError(f"initial_position_deg must be finite; got {self.initial_position_deg}")
        if self.rs02_position_range_rad not in (None, *RS02_POSITION_RANGES_RAD):
            raise ValueError(
                f"rs02_position_range_rad must be one of {RS02_POSITION_RANGES_RAD} or null; got "
                f"{self.rs02_position_range_rad}"
            )
        # The blocked gripper holds the force limit plus its friction, so less would be a negative limit.
        if not (
            math.isfinite(self.gripper_hold_torque_nm) and self.gripper_hold_torque_nm >= _GRIPPER_FRICTION_NM
        ):
            raise ValueError(
                f"gripper_hold_torque_nm must be at least {_GRIPPER_FRICTION_NM}; got {self.gripper_hold_torque_nm}"
            )
        if self.idle_mode == "float" and not self.gravity_compensation:
            raise ValueError(
                "idle_mode='float' needs gravity_compensation. "
                "Enable it with --robot.gravity_compensation=true."
            )


@RobotConfig.register_subclass("maker_follower")
@dataclass
class MakerFollowerRobotConfig(RobotConfig, MakerFollowerConfig):
    """Configuration for a single Maker Arm follower.

    Args:
        port (`str`):
            SocketCAN interface of the arm, such as `can0`.
        initial_position_deg (`list[float] | None`, *optional*):
            Position, in degrees, the arm must be in before torque is enabled; the arm isn't moved there.
            Zeros are the zero pose, folded against the base; `None` skips this check. Disconnecting turns torque
            off on its own only after a start within 5 degrees of the zero pose, whatever this is.
        initial_tolerance_deg (`float`, *optional*, defaults to 5.0):
            Allowed distance from `initial_position_deg`, in degrees. The default is the distance from the zero
            pose within which disconnecting turns torque off; an arm started further away is left holding.
        kp (`list[float]`, *optional*):
            MIT position gains of the six arm joints, from the maker-arm SDK.
        kd (`list[float]`, *optional*):
            MIT damping gains of the six arm joints, from the maker-arm SDK.
        gripper_kp (`float`, *optional*, defaults to 20.0):
            MIT position gain of the gripper.
        gripper_kd (`float`, *optional*, defaults to 0.5):
            MIT damping gain of the gripper.
        gripper_torque_limit_nm (`float`, *optional*, defaults to 1.0):
            Cap on the gripper motor's closing torque, in newton-metres, when each command is sent; until the next
            command, it rises by the gripper's position gain times how far the gripper is pushed open.
        gripper_hold_torque_nm (`float`, *optional*, defaults to 0.5):
            Gripper motor torque once the gripper is blocked on an object, in newton-metres.
        max_joint_speed_deg_s (`float`, *optional*, defaults to 90.0):
            Maximum joint speed, in degrees per second.
        max_gripper_speed (`float`, *optional*, defaults to 3.0):
            Maximum gripper speed, in full strokes per second.
        max_tracking_error_deg (`float`, *optional*, defaults to 8.5):
            Maximum difference between the measured and commanded joint positions, in degrees.
        gravity_compensation (`bool`, *optional*, defaults to `True`):
            Whether to compensate gravity with the Maker Arm v1 model, downloaded on first use.
        gravity_factors (`list[float]`, *optional*):
            Per-joint multipliers of the gravity torques. Check them again after adding cameras or a payload,
            which the model doesn't include.
        urdf_path (`str | None`, *optional*):
            Local gravity model to use instead of the one on the Hub.
        idle_mode (`Literal["hold", "float"]`, *optional*, defaults to `"hold"`):
            What the arm does before the first action and after `command_timeout_s` without one: `hold`
            keeps the position, `float` lets you move the arm by hand.
        float_kd (`list[float]`, *optional*):
            Damping gains in float mode.
        friction_compensation (`bool`, *optional*, defaults to `False`):
            Whether float mode compensates the joints' Coulomb friction.
        coulomb_friction (`list[float]`, *optional*):
            Coulomb friction of each joint, in newton-metres, from the identified model.
        return_speed_deg_s (`float | None`, *optional*, defaults to 30.0):
            Speed, in degrees per second, at which disconnecting returns the joints to the pose they had when
            torque was enabled. Torque then goes off only if that pose was a rest pose and the arm settled there;
            `None` skips the return, with the same check.
        cameras (`dict[str, CameraConfig]`, *optional*):
            Cameras attached to this arm.
        use_degrees (`bool`, *optional*, defaults to `True`):
            Whether joints use degrees and the gripper 0 to 100. `False` gives radians and 0 to 1.
        use_velocity_and_torque (`bool`, *optional*, defaults to `False`):
            Whether observations include motor velocity and torque.
        control_frequency (`float`, *optional*, defaults to 100.0):
            Control loop frequency in hertz.
        feedback_timeout_s (`float`, *optional*, defaults to 0.25):
            Maximum age of each motor's feedback.
        command_timeout_s (`float`, *optional*, defaults to 1.0):
            Time without an action before the arm goes idle, see `idle_mode`.
        rs02_position_range_rad (`float | None`, *optional*):
            Position range, 12.5 or 12.57 radians, of the RS02 motors (`shoulder_lift` and `elbow_flex`) on
            firmware older than 0.2.3.32: 12.5 up to firmware 0.2.2.11, 12.57 after. That firmware can't report
            its version, so connecting refuses such motors while this is `None`. Later firmware ignores it.
        id (`str | None`, *optional*):
            Robot identifier.
        calibration_dir (`pathlib.Path | None`, *optional*):
            Unused: the Maker Arm has no calibration file.
    """

    def __post_init__(self) -> None:
        RobotConfig.__post_init__(self)
        MakerFollowerConfig.__post_init__(self)
