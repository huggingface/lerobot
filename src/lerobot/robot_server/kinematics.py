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

"""Cartesian moves for the robot server: straight-line moves of the gripper to a pose, on `RobotKinematics`."""

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download

from lerobot.model.kinematics import RobotKinematics
from lerobot.utils.constants import ROBOT_URDFS_REPO_ID

# A gripper pose: position in metres in the URDF's base frame, `pitch` in degrees below horizontal of the
# approach axis (90 points straight down), and `roll` the roll joint's position.
DIMENSIONS = ("x", "y", "z", "pitch", "roll")
# Damped least-squares steps per waypoint, the damping, and how much pointing counts next to position: a pitch
# the arm cannot hold at a point costs pitch, not position.
_SOLVER_STEPS = 30
_DAMPING = 1e-4
_POINTING_WEIGHT = 0.3
# A step may exceed a joint's speed limit by this fraction before the move is split into more steps, and the
# move is planned at most this many times.
_SPEED_MARGIN = 1e-6
_SPEED_RETRIES = 4


@dataclass
class EndEffectorConfig:
    """The gripper `move_to` drives: its URDF, the joints that place it, and how it may move.

    Args:
        urdf (`str`):
            A file in the `lerobot/robot-urdfs` dataset (`so101/so101_new_calib.urdf`), or a local URDF path. Its
            meshes are downloaded with it.
        frame (`str`, *optional*, defaults to `"gripper_frame_link"`):
            URDF frame of the gripper.
        joints (`list[str]`):
            Arm actions that place the gripper. Each one's URDF joint is its name without `.pos`.
        roll_joint (`str`, *optional*):
            Action that turns the gripper about its approach axis; a `roll` target sets it directly.
        gripper (`str`, *optional*):
            Action that opens and closes the gripper, so a `move_to` can move it on the way.
        tool_offset_m (`list[float]`, *optional*, defaults to `[0, 0, 0]`):
            The grasp point in `frame`: where `move_to` puts `x`, `y`, `z`.
        approach_axis (`list[float]`, *optional*, defaults to `[0, 0, 1]`):
            Direction the gripper points along, in `frame`. `pitch` is its angle below horizontal.
        workspace_min_m (`list[float]`):
            Lowest `x`, `y`, `z` a target may have.
        workspace_max_m (`list[float]`):
            Highest `x`, `y`, `z` a target may have.
        max_linear_speed (`float`, *optional*, defaults to `0.05`):
            Fastest the grasp point moves, in metres per second. Joint speed limits still apply.
        position_tolerance_m (`float`, *optional*, defaults to `0.005`):
            Largest distance between a waypoint and the solved grasp point; a move with a larger one is refused.
    """

    urdf: str = ""
    frame: str = "gripper_frame_link"
    joints: list[str] = field(default_factory=list)
    roll_joint: str | None = None
    gripper: str | None = None
    tool_offset_m: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    approach_axis: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    workspace_min_m: list[float] = field(default_factory=list)
    workspace_max_m: list[float] = field(default_factory=list)
    max_linear_speed: float = 0.05
    position_tolerance_m: float = 0.005

    def __post_init__(self) -> None:
        """Reject a configuration `move_to` could not use, before the robot connects."""
        if not self.urdf or not self.joints:
            raise ValueError("end_effector needs a urdf and the joints that place the gripper")
        vectors = {
            "tool_offset_m": self.tool_offset_m,
            "approach_axis": self.approach_axis,
            "workspace_min_m": self.workspace_min_m,
            "workspace_max_m": self.workspace_max_m,
        }
        for name, vector in vectors.items():
            if len(vector) != 3 or not all(math.isfinite(value) for value in vector):
                raise ValueError(f"end_effector.{name} needs three finite numbers")
        if not all(low < high for low, high in zip(self.workspace_min_m, self.workspace_max_m, strict=True)):
            raise ValueError("end_effector.workspace_min_m must be below workspace_max_m on every axis")
        if not np.linalg.norm(self.approach_axis) > 0:
            raise ValueError("end_effector.approach_axis must not be zero")
        if not self.max_linear_speed > 0 or not self.position_tolerance_m > 0:
            raise ValueError("end_effector.max_linear_speed and position_tolerance_m must be positive")


class MoveToRefusedError(Exception):
    """A `move_to` that cannot run as asked: the reason names the target, the limit or the step at fault."""


class GripperKinematics:
    """The gripper's pose from joint positions, and the joint waypoints of a straight-line move to a pose.

    `RobotKinematics` loads the URDF and gives the forward kinematics. A 5-joint arm can't take a full 6D pose, so
    each waypoint is solved here for what it can take: damped least squares on the URDF's Jacobian, inside the
    joint limits, places the grasp point and tilts the approach axis to `pitch` with the `joints`; the roll joint
    is set directly. Joint positions are in degrees, as the robot's actions.
    """

    def __init__(self, config: EndEffectorConfig, joint_limits: dict[str, tuple[float, float]]):
        """Load the URDF.

        Args:
            config (`EndEffectorConfig`): The gripper and how it may move.
            joint_limits (`dict[str, tuple[float, float]]`): Lowest and highest target of each action, in degrees;
                the solver stays inside them.
        """
        self.config = config
        # Forward kinematics sets the placing joints, then the roll joint.
        self._actions = [*config.joints, *([config.roll_joint] if config.roll_joint else [])]
        self.kinematics = RobotKinematics(
            _urdf_path(config.urdf),
            target_frame_name=config.frame,
            joint_names=[action.removesuffix(".pos") for action in self._actions],
        )
        self.robot = self.kinematics.robot
        self._columns = [self.robot.get_joint_v_offset(joint.removesuffix(".pos")) for joint in config.joints]
        self._low = np.radians([joint_limits[action][0] for action in config.joints])
        self._high = np.radians([joint_limits[action][1] for action in config.joints])
        self._offset = np.asarray(config.tool_offset_m, dtype=float)
        self._axis = np.asarray(config.approach_axis, dtype=float) / np.linalg.norm(config.approach_axis)
        # The first joint turns the arm about the vertical: pitch is measured in the plane through its axis.
        self._pan_axis = self.robot.get_T_world_frame(config.joints[0].removesuffix(".pos"))[:2, 3].copy()

    def pose(self, positions: dict[str, float]) -> dict[str, float]:
        """Return the gripper pose at joint `positions` (degrees): `x`, `y`, `z`, `pitch` and `roll`."""
        transform = self._forward(positions)
        roll_joint = self.config.roll_joint
        return {
            **dict(zip(("x", "y", "z"), (float(v) for v in self._grasp_point(transform)), strict=True)),
            "pitch": self._pitch(transform),
            "roll": float(positions[roll_joint]) if roll_joint else 0.0,
        }

    def plan_move_to(
        self,
        start: dict[str, float],
        targets: dict[str, float],
        speed_limits: dict[str, float],
        fps: int,
    ) -> list[dict[str, float]]:
        """Return the joint targets, one per control step, that move the gripper in a straight line.

        Dimensions left out of `targets` keep their value at `start`. Position, pitch and roll change together.

        Args:
            start (`dict[str, float]`): Every action's target when the move starts.
            targets (`dict[str, float]`): Goal values by dimension (see `DIMENSIONS`).
            speed_limits (`dict[str, float]`): Largest change per second of each action.
            fps (`int`): Control rate: one waypoint per step.

        Raises:
            MoveToRefusedError: The goal is outside the workspace, or a step misses its point by more than
                `position_tolerance_m` or would need a joint outside its limits.
        """
        config = self.config
        if "roll" in targets and config.roll_joint is None:
            raise MoveToRefusedError("This gripper has no roll joint: leave roll out")
        current = self.pose(start)
        goal = {**current, **targets}
        if not -90 <= goal["pitch"] <= 90:
            raise MoveToRefusedError(f"pitch {goal['pitch']:g} is outside [-90, 90]")
        point = np.array([goal["x"], goal["y"], goal["z"]])
        if np.any(point < config.workspace_min_m) or np.any(point > config.workspace_max_m):
            raise MoveToRefusedError(
                f"Target ({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f}) m is outside the workspace "
                f"{config.workspace_min_m} to {config.workspace_max_m}"
            )
        origin = np.array([current["x"], current["y"], current["z"]])
        steps = max(1, math.ceil(np.linalg.norm(point - origin) / (config.max_linear_speed / fps) - 1e-9))
        # Pitch and roll turn joints too: while a step turns one faster than its limit, use more steps. A step
        # that stays too fast however short the steps get is a jump between solutions, and is refused.
        for _ in range(_SPEED_RETRIES):
            waypoints = self._solve(start, origin, point, current, goal, steps)
            ratio = _fastest_step(start, waypoints, speed_limits, fps)
            if ratio <= 1 + _SPEED_MARGIN:
                return waypoints
            steps = math.ceil(steps * ratio * 1.1)
        raise MoveToRefusedError(
            "A joint would turn faster than its max_speed on the way, even split into short steps: try an "
            "intermediate pose first"
        )

    def _solve(
        self,
        start: dict[str, float],
        origin: np.ndarray,
        point: np.ndarray,
        current: dict[str, float],
        goal: dict[str, float],
        steps: int,
    ) -> list[dict[str, float]]:
        waypoints = []
        positions = dict(start)
        for step in range(1, steps + 1):
            fraction = step / steps
            waypoint_point = origin + (point - origin) * fraction
            pitch = current["pitch"] + (goal["pitch"] - current["pitch"]) * fraction
            if self.config.roll_joint is not None:
                positions[self.config.roll_joint] = (
                    current["roll"] + (goal["roll"] - current["roll"]) * fraction
                )
            positions = self._inverse(positions, waypoint_point, pitch)
            miss = float(np.linalg.norm(self._grasp_point(self._forward(positions)) - waypoint_point))
            if miss > self.config.position_tolerance_m:
                raise MoveToRefusedError(
                    f"Step {step} of {steps} misses its point by {miss * 1000:.0f} mm: the arm cannot reach "
                    f"({waypoint_point[0]:.3f}, {waypoint_point[1]:.3f}, {waypoint_point[2]:.3f}) m at pitch "
                    f"{pitch:.0f}"
                )
            waypoints.append(dict(positions))
        return waypoints

    def _inverse(self, positions: dict[str, float], point: np.ndarray, pitch: float) -> dict[str, float]:
        """Joint positions near `positions` that put the grasp point at `point` with the approach axis at `pitch`."""
        outward = point[:2] - self._pan_axis
        outward = np.append(outward / max(float(np.linalg.norm(outward)), 1e-9), 0.0)
        angle = math.radians(pitch)
        direction = math.cos(angle) * outward + math.sin(angle) * np.array([0.0, 0.0, -1.0])
        joints = np.radians([positions[action] for action in self.config.joints])
        solved = dict(positions)
        for _ in range(_SOLVER_STEPS):
            solved.update(zip(self.config.joints, np.degrees(joints), strict=True))
            transform = self._forward(solved)
            rotation = transform[:3, :3]
            lever = rotation @ self._offset
            jacobian = self.robot.frame_jacobian(self.config.frame, "local_world_aligned")[:, self._columns]
            linear, angular = jacobian[:3], jacobian[3:]
            # The grasp point moves with the frame's origin plus the turn of its lever: v + w x lever.
            point_jacobian = linear - _skew(lever) @ angular
            error = np.concatenate(
                [
                    point - (transform[:3, 3] + lever),
                    _POINTING_WEIGHT * np.cross(rotation @ self._axis, direction),
                ]
            )
            stacked = np.vstack([point_jacobian, _POINTING_WEIGHT * angular])
            step = np.linalg.solve(stacked.T @ stacked + _DAMPING * np.eye(len(joints)), stacked.T @ error)
            joints = np.clip(joints + step, self._low, self._high)
        solved.update(zip(self.config.joints, np.degrees(joints), strict=True))
        return solved

    def _forward(self, positions: dict[str, float]) -> np.ndarray:
        return self.kinematics.forward_kinematics(np.array([positions[action] for action in self._actions]))

    def _grasp_point(self, transform: np.ndarray) -> np.ndarray:
        return transform[:3, 3] + transform[:3, :3] @ self._offset

    def _pitch(self, transform: np.ndarray) -> float:
        approach = transform[:3, :3] @ self._axis
        return math.degrees(math.asin(float(np.clip(-approach[2], -1.0, 1.0))))


def _skew(vector: np.ndarray) -> np.ndarray:
    """The matrix that takes the cross product with `vector`."""
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _urdf_path(urdf: str) -> str:
    """Return a local path to `urdf`: a file on disk, or one in the robot-urdfs dataset with its meshes."""
    if Path(urdf).is_file():
        return urdf
    folder = Path(urdf).parent.as_posix()
    root = snapshot_download(ROBOT_URDFS_REPO_ID, repo_type="dataset", allow_patterns=[f"{folder}/*"])
    path = Path(root) / urdf
    if not path.is_file():
        raise FileNotFoundError(f"{urdf} is neither a local file nor a file in {ROBOT_URDFS_REPO_ID}")
    return str(path)


def _fastest_step(
    start: dict[str, float], waypoints: list[dict[str, float]], speed_limits: dict[str, float], fps: int
) -> float:
    """Largest per-step change of any action, as a fraction of what its speed limit allows in one step."""
    ratio = 0.0
    previous = start
    for waypoint in waypoints:
        for action, value in waypoint.items():
            ratio = max(ratio, abs(value - previous[action]) * fps / speed_limits[action])
        previous = waypoint
    return ratio
