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

"""Straight-line moves of an arm's end effector, planned on `RobotKinematics`."""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from huggingface_hub import snapshot_download

from lerobot.utils import require_package
from lerobot.utils.constants import ROBOT_URDFS_REPO_ID
from lerobot.utils.import_utils import _placo_available

from .kinematics import RobotKinematics

# placo installs pinocchio.
if TYPE_CHECKING or _placo_available:
    import pinocchio as pin
    import placo

# TCP position in metres in the URDF base frame, then roll, pitch and yaw in degrees, as in a URDF `rpy`.
DIMENSIONS = ("x", "y", "z", "roll", "pitch", "yaw")
# Arms with 6 or more joints reach the full pose. With fewer, orientation gets a tiny IK weight so it never pulls
# the TCP off the line (0.01 pulls it 5 mm), and it is not checked.
_FULL_POSE_JOINTS = 6
_FULL_ORIENTATION_WEIGHT = 1.0
_PARTIAL_ORIENTATION_WEIGHT = 0.001
_ORIENTATION_TOLERANCE_DEG = 2.0
# Tolerance of the joint speed check, and how many times a path is solved again with more steps.
_VELOCITY_MARGIN = 1e-6
_VELOCITY_RETRIES = 4


@dataclass
class EndEffectorConfig:
    """Configuration of the end effector a `MotionPlanner` moves.

    Args:
        urdf_path (`str`):
            URDF path in the `lerobot/robot-urdfs` dataset (e.g. `so101/so101_new_calib.urdf`) or on disk. Its
            meshes are downloaded with it.
        target_frame_name (`str`, *optional*, defaults to `"gripper_frame_link"`):
            URDF frame of the end effector.
        joints (`list[str]`):
            Actions of the arm joints, from base to end effector. With 6 or more, the planner reaches the full
            pose. With fewer, it reaches the position only.
        urdf_joint_names (`list[str]`, *optional*):
            URDF joint of each entry in `joints`. Defaults to the action name without `.pos`.
        joint_units (`str`, *optional*, defaults to `"degrees"`):
            Units of the joint actions: `"degrees"` or `"radians"`.
        gripper (`str`, *optional*):
            Action that opens and closes the gripper.
        tool_offset_m (`list[float]`, *optional*, defaults to `[0.0, 0.0, 0.0]`):
            Tool center point (TCP) in `target_frame_name`, in metres. This is the point the planner moves.
        end_effector_bounds (`dict[str, list[float]]`):
            Lowest (`min`) and highest (`max`) TCP position of a target, in metres.
        max_linear_velocity (`float`, *optional*, defaults to `0.05`):
            TCP speed limit, in metres per second.
        max_angular_velocity (`float`, *optional*, defaults to `45.0`):
            End-effector turn speed limit, in degrees per second.
        position_tolerance_m (`float`, *optional*, defaults to `0.005`):
            Largest TCP error allowed at any step of a path, in metres.
    """

    urdf_path: str = ""
    target_frame_name: str = "gripper_frame_link"
    joints: list[str] = field(default_factory=list)
    urdf_joint_names: list[str] | None = None
    joint_units: str = "degrees"
    gripper: str | None = None
    tool_offset_m: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    end_effector_bounds: dict[str, list[float]] = field(default_factory=dict)
    max_linear_velocity: float = 0.05
    max_angular_velocity: float = 45.0
    position_tolerance_m: float = 0.005

    def __post_init__(self) -> None:
        """Check the configuration before the robot connects."""
        if not self.urdf_path or not self.joints:
            raise ValueError("end_effector needs a urdf_path and the joints that place the end effector")
        if self.urdf_joint_names is not None and len(self.urdf_joint_names) != len(self.joints):
            raise ValueError("end_effector.urdf_joint_names needs one URDF joint per action of joints")
        if self.joint_units not in ("degrees", "radians"):
            raise ValueError("end_effector.joint_units must be degrees or radians")
        if set(self.end_effector_bounds) != {"min", "max"}:
            raise ValueError("end_effector.end_effector_bounds needs a min and a max")
        vectors = {
            "tool_offset_m": self.tool_offset_m,
            "end_effector_bounds.min": self.end_effector_bounds["min"],
            "end_effector_bounds.max": self.end_effector_bounds["max"],
        }
        for name, vector in vectors.items():
            if len(vector) != 3 or not all(math.isfinite(value) for value in vector):
                raise ValueError(f"end_effector.{name} needs three finite numbers")
        low, high = self.end_effector_bounds["min"], self.end_effector_bounds["max"]
        if not all(a < b for a, b in zip(low, high, strict=True)):
            raise ValueError("end_effector.end_effector_bounds.min must be below its max on every axis")
        speeds = (self.max_linear_velocity, self.max_angular_velocity, self.position_tolerance_m)
        if not all(value > 0 for value in speeds):
            raise ValueError(
                "end_effector.max_linear_velocity, max_angular_velocity and position_tolerance_m must be positive"
            )


class MotionPlanningError(Exception):
    """Raised when a path cannot run as asked. The message says why."""


class MotionPlanner:
    """Plan straight-line moves of an arm's end effector.

    A path has one point per control step. The TCP moves in a straight line while the end effector turns along
    the shortest rotation. Each point is solved with IK from the previous one, inside the joint limits.

    **Attributes**:
        - **config** (`EndEffectorConfig`) -- The end effector and its limits.
        - **kinematics** (`RobotKinematics`) -- Forward and inverse kinematics on the URDF.
        - **full_pose** (`bool`) -- Whether the arm reaches the full pose (6 or more joints) or the position only.
    """

    def __init__(self, config: EndEffectorConfig, joint_limits: dict[str, tuple[float, float]]):
        """Load the URDF and set the solver's joint limits.

        Args:
            config (`EndEffectorConfig`):
                The end effector and its limits.
            joint_limits (`dict[str, tuple[float, float]]`):
                Lowest and highest target of each joint action, in its units.
        """
        require_package("placo", extra="kinematics")
        self.config = config
        names = config.urdf_joint_names or [action.removesuffix(".pos") for action in config.joints]
        self.kinematics = RobotKinematics(
            _local_urdf_path(config.urdf_path), target_frame_name=config.target_frame_name, joint_names=names
        )
        # Keep the solver inside both these limits and the URDF's.
        for name, action in zip(names, config.joints, strict=True):
            low, high = np.radians(self._to_degrees(np.array(joint_limits[action], dtype=float)))
            urdf_low, urdf_high = self.kinematics.robot.get_joint_limits(name)
            self.kinematics.robot.set_joint_limits(name, max(low, urdf_low), min(high, urdf_high))
        self.kinematics.solver.enable_joint_limits(True)
        self.full_pose = len(config.joints) >= _FULL_POSE_JOINTS
        self._tool = np.eye(4)
        self._tool[:3, 3] = config.tool_offset_m

    def pose(self, positions: dict[str, float]) -> dict[str, float]:
        """Compute the end-effector pose from joint positions.

        Args:
            positions (`dict[str, float]`):
                Value of every action in `config.joints`.

        Returns:
            `dict[str, float]`: The pose, keyed by `DIMENSIONS`.
        """
        transform = self._tcp_transform(positions)
        rpy = np.degrees(pin.rpy.matrixToRpy(transform[:3, :3]))
        return dict(zip(DIMENSIONS, (float(value) for value in (*transform[:3, 3], *rpy)), strict=True))

    def plan_cartesian_path(
        self,
        start: dict[str, float],
        targets: dict[str, float],
        max_velocities: dict[str, float],
        fps: int,
        max_steps: int | None = None,
    ) -> list[dict[str, float]]:
        """Plan a straight-line move of the end effector to a pose.

        Dimensions missing from `targets` keep their value at `start`.

        Args:
            start (`dict[str, float]`):
                Target of every action when the move starts.
            targets (`dict[str, float]`):
                Goal value by dimension (see `DIMENSIONS`).
            max_velocities (`dict[str, float]`):
                Speed limit of each action, in its units per second.
            fps (`int`):
                Control rate. The path has one point per control step.
            max_steps (`int`, *optional*):
                Most points the path may have. A longer move is rejected before it is solved.

        Returns:
            `list[dict[str, float]]`: Target of every action at each control step.

        Raises:
            MotionPlanningError: If the goal is outside `end_effector_bounds`, a step misses its point, a joint
                would exceed its speed limit, or the path needs more than `max_steps` points.
        """
        config = self.config
        start_transform = self._tcp_transform(start)
        goal = {**self.pose(start), **targets}
        point = np.array([goal["x"], goal["y"], goal["z"]])
        low, high = config.end_effector_bounds["min"], config.end_effector_bounds["max"]
        if np.any(point < low) or np.any(point > high):
            raise MotionPlanningError(
                f"Target ({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f}) m is outside end_effector_bounds "
                f"{low} to {high}"
            )
        goal_transform = np.eye(4)
        goal_transform[:3, :3] = pin.rpy.rpyToMatrix(*np.radians([goal["roll"], goal["pitch"], goal["yaw"]]))
        goal_transform[:3, 3] = point
        distance = float(np.linalg.norm(point - start_transform[:3, 3]))
        turn = _angle_deg(start_transform, goal_transform)
        duration = max(distance / config.max_linear_velocity, turn / config.max_angular_velocity)
        steps = max(1, math.ceil(duration * fps - 1e-9))
        # If a joint moves too fast, solve again with more steps. If it stays too fast, the IK jumped between
        # solutions.
        for _ in range(_VELOCITY_RETRIES):
            if max_steps is not None and steps > max_steps:
                raise MotionPlanningError(
                    f"The move takes at least {steps / fps:.2f} s at the speed limits, more than the "
                    f"{max_steps / fps:.2f} s allowed"
                )
            trajectory = self._solve(start, start_transform, goal_transform, steps)
            ratio = _fastest_step(start, trajectory, max_velocities, fps)
            if ratio <= 1 + _VELOCITY_MARGIN:
                return trajectory
            steps = math.ceil(steps * ratio * 1.1)
        raise MotionPlanningError(
            "A joint would turn faster than its max_velocity on the way, even split into short steps: try an "
            "intermediate pose first"
        )

    def _solve(
        self, start: dict[str, float], start_transform: np.ndarray, goal_transform: np.ndarray, steps: int
    ) -> list[dict[str, float]]:
        """Solve the IK at each step, and reject the path if a step misses its point."""
        weight = _FULL_ORIENTATION_WEIGHT if self.full_pose else _PARTIAL_ORIENTATION_WEIGHT
        tool_inverse = np.linalg.inv(self._tool)
        trajectory = []
        positions = dict(start)
        for step in range(1, steps + 1):
            wanted = np.asarray(placo.interpolate_frames(start_transform, goal_transform, step / steps))
            solved = self.kinematics.inverse_kinematics(
                self._to_degrees(self._joint_values(positions)),
                wanted @ tool_inverse,
                orientation_weight=weight,
            )
            positions = {
                **positions,
                **dict(zip(self.config.joints, self._from_degrees(solved), strict=True)),
            }
            reached = self._tcp_transform(positions)
            miss = float(np.linalg.norm(reached[:3, 3] - wanted[:3, 3]))
            turn = _angle_deg(wanted, reached)
            if miss > self.config.position_tolerance_m or (
                self.full_pose and turn > _ORIENTATION_TOLERANCE_DEG
            ):
                where = ", ".join(f"{value:.3f}" for value in wanted[:3, 3])
                raise MotionPlanningError(
                    f"Step {step} of {steps} misses its point by {miss * 1000:.0f} mm and its orientation by "
                    f"{turn:.0f} degrees: the arm cannot reach ({where}) m in that orientation"
                )
            trajectory.append(positions)
        return trajectory

    def _tcp_transform(self, positions: dict[str, float]) -> np.ndarray:
        """Return the TCP pose in the base frame, as a 4x4 transform."""
        frame = self.kinematics.forward_kinematics(self._to_degrees(self._joint_values(positions)))
        return frame @ self._tool

    def _joint_values(self, positions: dict[str, float]) -> np.ndarray:
        return np.array([positions[action] for action in self.config.joints], dtype=float)

    def _to_degrees(self, values: np.ndarray) -> np.ndarray:
        return np.degrees(values) if self.config.joint_units == "radians" else values

    def _from_degrees(self, values: np.ndarray) -> list[float]:
        return [float(v) for v in (np.radians(values) if self.config.joint_units == "radians" else values)]


def _local_urdf_path(urdf: str) -> str:
    """Return a local path to `urdf`, downloading it and its meshes if needed."""
    if Path(urdf).is_file():
        return urdf
    folder = Path(urdf).parent.as_posix()
    root = snapshot_download(ROBOT_URDFS_REPO_ID, repo_type="dataset", allow_patterns=[f"{folder}/*"])
    path = Path(root) / urdf
    if not path.is_file():
        raise FileNotFoundError(f"{urdf} is neither a local file nor a file in {ROBOT_URDFS_REPO_ID}")
    return str(path)


def _angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    """Return the angle between the orientations of two transforms, in degrees."""
    return math.degrees(float(np.linalg.norm(pin.log3(first[:3, :3].T @ second[:3, :3]))))


def _fastest_step(
    start: dict[str, float], trajectory: list[dict[str, float]], max_velocities: dict[str, float], fps: int
) -> float:
    """Return the largest step of any action, as a fraction of its speed limit."""
    ratio = 0.0
    previous = start
    for positions in trajectory:
        for action, value in positions.items():
            ratio = max(ratio, abs(value - previous[action]) * fps / max_velocities[action])
        previous = positions
    return ratio
