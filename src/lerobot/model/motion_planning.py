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
from lerobot.utils.rotation import Rotation

from .kinematics import RobotKinematics

# placo installs pinocchio.
if TYPE_CHECKING or _placo_available:
    import pinocchio as pin
    import placo

# TCP position in metres in the URDF base frame, then where the gripper points, in degrees: `pitch` below
# horizontal (90 points straight down), `yaw` the heading from x toward y, and `roll` the turn of the jaws about the
# pointing direction (0 when they close horizontally). Pointing straight down or up, `yaw` turns the jaws and `roll`
# is 0.
DIMENSIONS = ("x", "y", "z", "pitch", "yaw", "roll")
ANGLES = ("pitch", "yaw", "roll")
# Within this many degrees of vertical, the gripper points straight down or up.
_VERTICAL_DEG = 5.0
# Weights of the placo tasks. The TCP's point weighs far more than the gripper's turn: an arm that cannot reach both
# keeps the point. An angle the move sets weighs 1, one it leaves out `_KEPT_WEIGHT`. The regularization keeps the
# joints from swinging where one reaches its limit.
_POINT_WEIGHT = 1e4
_KEPT_WEIGHT = 0.1
_IK_REGULARIZATION = 1e-3
# Within this many degrees of vertical, a kept roll swings fast for a small tilt: the jaw line is kept instead.
_KEPT_VERTICAL_DEG = 20.0
# Largest error of a held angle where the move ends, in degrees.
_ORIENTATION_TOLERANCE_DEG = 2.0
# Each point runs `_IK_ROUNDS` rounds of `_IK_ITERATIONS` solves, aiming the frame again between rounds: the TCP's
# offset from it turns with the gripper. Each solve turns a joint at most `_IK_MAX_STEP` radians.
_IK_ITERATIONS = 8
_IK_ROUNDS = 2
_IK_MAX_STEP = 0.2
# The pointing direction is aimed at most this many degrees past where it is, in pitch and in heading: far targets
# make the solver trade one for the other.
_IK_AIM_DEG = 5.0
# Tolerance of the joint speed check, and how many times a path is solved again with more steps.
_VELOCITY_MARGIN = 1e-6
_VELOCITY_RETRIES = 4
# How many suggested angles a refused move tries before it names one.
_SUGGESTION_TRIES = 2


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
            Actions of the arm joints, from base to end effector.
        urdf_joint_names (`list[str]`, *optional*):
            URDF joint of each entry in `joints`. Defaults to the action name without `.pos`.
        joint_units (`str`, *optional*, defaults to `"degrees"`):
            Units of the joint actions: `"degrees"` or `"radians"`.
        gripper (`str`, *optional*):
            Action that opens and closes the gripper.
        tool_offset_m (`list[float]`, *optional*, defaults to `[0.0, 0.0, 0.0]`):
            Tool center point (TCP) in `target_frame_name`, in metres. This is the point the planner moves.
        approach_axis (`list[float]`, *optional*, defaults to `[0.0, 0.0, 1.0]`):
            Direction the gripper points, from the wrist toward the fingertips, in `target_frame_name`.
        closing_axis (`list[float]`, *optional*, defaults to `[1.0, 0.0, 0.0]`):
            Direction the jaws close along, in `target_frame_name`. Perpendicular to `approach_axis`.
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
    approach_axis: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    closing_axis: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])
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
            "approach_axis": self.approach_axis,
            "closing_axis": self.closing_axis,
            "end_effector_bounds.min": self.end_effector_bounds["min"],
            "end_effector_bounds.max": self.end_effector_bounds["max"],
        }
        for name, vector in vectors.items():
            if len(vector) != 3 or not all(math.isfinite(value) for value in vector):
                raise ValueError(f"end_effector.{name} needs three finite numbers")
        approach, closing = np.asarray(self.approach_axis), np.asarray(self.closing_axis)
        if not (np.linalg.norm(approach) > 0 and np.linalg.norm(closing) > 0):
            raise ValueError("end_effector.approach_axis and closing_axis must not be zero")
        if abs(approach @ closing) > 1e-3 * np.linalg.norm(approach) * np.linalg.norm(closing):
            raise ValueError("end_effector.closing_axis must be perpendicular to approach_axis")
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

    # For a path that misses only angles: angles near them the arm can hold where it ends.
    nearest: dict[str, float] | None = None


class MotionPlanner:
    """Plan straight-line moves of an arm's end effector.

    A path has one point per control step. The TCP moves in a straight line while the end effector turns along
    the shortest rotation. Each point is solved with `RobotKinematics.inverse_kinematics` from the previous one,
    inside the joint limits: its frame task places the TCP, and two axis-align tasks point the gripper (`pitch` and
    `yaw`) and turn its jaws (`roll`), to the angles the move sets, keeping the others where they can. A 6-joint arm
    keeps them all. A 5-joint arm such as the SO-101 holds two angles at a point, `pitch` and `roll` (or `yaw`
    pointing straight down): its heading follows where the TCP goes. Tilting from straight down or up without a
    `yaw`, the gripper tilts outward, away from the base.

    **Attributes**:
        - **config** (`EndEffectorConfig`) -- The end effector and its limits.
        - **kinematics** (`RobotKinematics`) -- Forward kinematics on the URDF.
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
        robot = self.kinematics.robot
        # Keep the solver inside both these limits and the URDF's, in radians. With `dt` 1, the velocity limits cap
        # the turn of each joint in one solve.
        limits = []
        for name, action in zip(names, config.joints, strict=True):
            low, high = np.radians(self._to_degrees(np.array(joint_limits[action], dtype=float)))
            urdf_low, urdf_high = robot.get_joint_limits(name)
            limits.append((max(low, urdf_low), min(high, urdf_high)))
            robot.set_joint_limits(name, *limits[-1])
            robot.set_velocity_limit(name, _IK_MAX_STEP)
        self._low, self._high = np.array(limits).T
        solver = self.kinematics.solver
        solver.dt = 1.0
        solver.enable_velocity_limits(True)
        solver.add_regularization_task(_IK_REGULARIZATION)
        self._tool = np.eye(4)
        self._tool[:3, 3] = config.tool_offset_m
        # The gripper's axes in the TCP frame: pointing (x), jaw closing (y) and their normal (z).
        approach = np.asarray(config.approach_axis, dtype=float) / np.linalg.norm(config.approach_axis)
        closing = np.asarray(config.closing_axis, dtype=float)
        closing = closing - (closing @ approach) * approach
        closing /= np.linalg.norm(closing)
        self._gripper = np.column_stack([approach, closing, np.cross(approach, closing)])
        # `RobotKinematics.inverse_kinematics` places the TCP with its frame task; two axis-align tasks turn the
        # gripper: one points it (`pitch` and `yaw`), one turns its jaws (`roll`, or `yaw` pointing straight down).
        self._pointing = solver.add_axisalign_task(
            config.target_frame_name, approach, np.array([1.0, 0.0, 0.0])
        )
        self._jaws = solver.add_axisalign_task(config.target_frame_name, closing, np.array([0.0, 1.0, 0.0]))

    def pose(self, positions: dict[str, float]) -> dict[str, float]:
        """Compute the end-effector pose from joint positions.

        Args:
            positions (`dict[str, float]`):
                Value of every action in `config.joints`.

        Returns:
            `dict[str, float]`: The pose, keyed by `DIMENSIONS`.
        """
        transform = self._tcp_transform(positions)
        x, y, z = (float(value) for value in transform[:3, 3])
        return {"x": x, "y": y, "z": z, **_angles(transform[:3, :3] @ self._gripper)}

    def plan_cartesian_path(
        self,
        start: dict[str, float],
        targets: dict[str, float],
        max_velocities: dict[str, float],
        fps: int,
        max_steps: int | None = None,
    ) -> list[dict[str, float]]:
        """Plan a straight-line move of the end effector to a pose.

        Dimensions missing from `targets` keep their value at `start`: the position always, the angles where the
        arm can hold them with the ones `targets` sets. Pointing straight down or up, `roll` is 0 unless set.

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
            MotionPlanningError: If the goal is outside `end_effector_bounds` or `pitch` is outside [-90, 90], a
                step misses its point or an angle `targets` sets, a joint would exceed its speed limit, or the path
                needs more than `max_steps` points. A path that misses only angles names angles the arm can hold
                there instead, once a path to them is planned.
        """
        try:
            return self._plan(start, targets, max_velocities, fps, max_steps)
        except MotionPlanningError as error:
            # Name angles the arm can hold instead, once a path to them is planned. Where the angles are coupled
            # (a 5-joint arm's heading moves a little with its roll), the first guess can miss: try where it landed.
            attempt: MotionPlanningError = error
            for _ in range(_SUGGESTION_TRIES):
                if attempt.nearest is None:
                    break
                suggestion = {**targets, **attempt.nearest}
                try:
                    self._plan(start, suggestion, max_velocities, fps, max_steps)
                except MotionPlanningError as missed:
                    attempt = missed
                    continue
                angles = ", ".join(
                    f"{angle} {round(suggestion[angle])}" for angle in ANGLES if angle in suggestion
                )
                raise MotionPlanningError(
                    f"{error}. At this point it can hold {angles}: ask for those, or move the TCP first"
                ) from None
            raise

    def _plan(
        self,
        start: dict[str, float],
        targets: dict[str, float],
        max_velocities: dict[str, float],
        fps: int,
        max_steps: int | None,
    ) -> list[dict[str, float]]:
        config = self.config
        if not -90 <= targets.get("pitch", 0) <= 90:
            raise MotionPlanningError(f"pitch {targets['pitch']:g} is outside [-90, 90]")
        start_transform = self._tcp_transform(start)
        start_pose = self.pose(start)
        goal = {**start_pose, **targets}
        point = np.array([goal["x"], goal["y"], goal["z"]])
        low, high = config.end_effector_bounds["min"], config.end_effector_bounds["max"]
        if np.any(point < low) or np.any(point > high):
            raise MotionPlanningError(
                f"Target ({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f}) m is outside end_effector_bounds "
                f"{low} to {high}"
            )
        held = [angle for angle in ANGLES if angle in targets]
        # Pointing straight down or up, a `yaw` the move sets is the jaw line: `roll` is 0 unless set. Otherwise the
        # jaws keep their turn.
        if _is_vertical(goal) and "yaw" in targets and "roll" not in targets:
            goal["roll"] = 0.0
        goal_transform = start_transform.copy()
        if held:
            angles = np.radians([goal["roll"], goal["pitch"], goal["yaw"]])
            goal_transform[:3, :3] = pin.rpy.rpyToMatrix(*angles) @ self._gripper.T
        goal_transform[:3, 3] = point
        distance = float(np.linalg.norm(point - start_transform[:3, 3]))
        # The end effector turns along the shortest rotation: its angle sets the duration, not the angles' changes.
        turn = math.degrees(
            float(
                np.linalg.norm(
                    Rotation.from_matrix(start_transform[:3, :3].T @ goal_transform[:3, :3]).as_rotvec()
                )
            )
        )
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
            trajectory = self._solve(start, start_transform, goal_transform, held, steps)
            ratio = _fastest_step(start, trajectory, max_velocities, fps)
            if ratio <= 1 + _VELOCITY_MARGIN:
                return trajectory
            steps = math.ceil(steps * ratio * 1.1)
        raise MotionPlanningError(
            "A joint would turn faster than its max_velocity on the way, even split into short steps: try an "
            "intermediate pose first"
        )

    def _solve(
        self,
        start: dict[str, float],
        start_transform: np.ndarray,
        goal_transform: np.ndarray,
        targeted: list[str],
        steps: int,
    ) -> list[dict[str, float]]:
        """Solve the IK at each step. Reject the path if a step misses its point, or the last one an angle `targeted`.

        On the way, `yaw` changes meaning where the gripper turns to or from pointing straight down, and a 5-joint
        arm's heading follows the TCP: the held angles are checked where the move ends.
        """
        trajectory = []
        positions = dict(start)
        start_angles = _angles(start_transform[:3, :3] @ self._gripper)
        # Moving to point straight down or up, `yaw` is the jaw line all the way, and a held roll is a held yaw.
        vertical = _is_vertical(_angles(goal_transform[:3, :3] @ self._gripper))
        held = {"yaw" if angle == "roll" and vertical else angle for angle in targeted}
        for step in range(1, steps + 1):
            wanted = np.asarray(placo.interpolate_frames(start_transform, goal_transform, step / steps))
            angles = _angles(wanted[:3, :3] @ self._gripper, vertical)
            positions = self._inverse(positions, wanted, vertical, held, start_angles)
            reached = self._tcp_transform(positions)
            miss = float(np.linalg.norm(reached[:3, 3] - wanted[:3, 3]))
            reached_angles = _angles(reached[:3, :3] @ self._gripper, vertical)
            errors = {
                angle: abs(_wrap_deg(reached_angles[angle] - angles[angle]))
                for angle in ANGLES
                if angle in held
            }
            off = {
                angle: error
                for angle, error in errors.items()
                if step == steps and error > _ORIENTATION_TOLERANCE_DEG
            }
            if miss > self.config.position_tolerance_m or off:
                where = ", ".join(f"{value:.3f}" for value in wanted[:3, 3])
                misses = (
                    [f"its point by {miss * 1000:.0f} mm"] if miss > self.config.position_tolerance_m else []
                )
                misses += [f"{angle} by {error:.0f} degrees" for angle, error in off.items()]
                holding = ", ".join(f"{angle} {round(angles[angle])}" for angle in ANGLES if angle in held)
                error = MotionPlanningError(
                    f"Step {step} of {steps} misses {' and '.join(misses)}: the arm cannot reach ({where}) m"
                    + (f" holding {holding}" if holding else "")
                )
                if miss <= self.config.position_tolerance_m:
                    # The angles the IK reached are the nearest the arm holds here. Take the missed ones a
                    # tolerance back toward the start, as the whole degrees the message gives: the very edge of
                    # reach can need a joint to turn too fast.
                    nearest = _angles(reached[:3, :3] @ self._gripper)
                    tolerance = _ORIENTATION_TOLERANCE_DEG
                    error.nearest = {
                        angle: float(
                            round(
                                nearest[angle]
                                - np.clip(
                                    _wrap_deg(nearest[angle] - start_angles[angle]), -tolerance, tolerance
                                )
                            )
                        )
                        for angle in off
                    }
                raise error
            trajectory.append(positions)
        return trajectory

    def _inverse(
        self,
        positions: dict[str, float],
        wanted: np.ndarray,
        vertical: bool,
        held: set[str],
        kept: dict[str, float],
    ) -> dict[str, float]:
        """Return joint positions near `positions` that put the TCP at `wanted`, holding the `held` angles.

        The TCP comes first: its frame task weighs far more than the gripper's. The `held` angles take their value in
        `wanted` (with `vertical`, `yaw` is the jaw line). Of the others, `pitch` and `roll` take their value in
        `kept`, and the heading stays where `positions` has it: a 5-joint arm's heading follows the TCP.
        """
        aim = math.radians(_IK_AIM_DEG)
        joints = self._to_degrees(self._joint_values(positions))
        frame = self.kinematics.forward_kinematics(joints)
        current, target = frame[:3, :3] @ self._gripper, wanted[:3, :3] @ self._gripper
        # Point the gripper.
        heading_held = "yaw" in held and not vertical
        wanted_pitch, wanted_heading = _direction_angles(target[:, 0])
        current_pitch, heading = _direction_angles(current[:, 0])
        pitch = wanted_pitch if "pitch" in held else math.radians(kept["pitch"])
        if heading is None:
            # Pointing straight down or up, tilt toward the held heading, or outward, away from the base.
            outward = math.atan2(wanted[1, 3], wanted[0, 3]) if np.linalg.norm(wanted[:2, 3]) > 1e-6 else 0.0
            heading = wanted_heading if heading_held and wanted_heading is not None else outward
        elif heading_held and wanted_heading is not None:
            heading += float(np.clip(_wrap(wanted_heading - heading), -aim, aim))
        pitch = current_pitch + float(np.clip(pitch - current_pitch, -aim, aim))
        pointing = np.array(
            [math.cos(pitch) * math.cos(heading), math.cos(pitch) * math.sin(heading), -math.sin(pitch)]
        )
        # Turn the jaws. Roll is measured from the heading, which a 5-joint arm's TCP moves: a roll the move sets is
        # built on the heading the gripper has now. Pointing straight down, a held yaw is the target's jaw line. A
        # roll the move leaves out is kept the same way, except near vertical, where roll swings fast for a small
        # tilt: there the jaw line is carried along as the pointing turns.
        jaws_held = "roll" in held or ("yaw" in held and vertical)
        if "roll" in held:
            gripper = pin.rpy.rpyToMatrix(float(pin.rpy.matrixToRpy(target)[0]), pitch, heading)
        elif jaws_held:
            gripper = target
        elif abs(math.degrees(pitch)) < 90 - _KEPT_VERTICAL_DEG and not _is_vertical(kept):
            gripper = pin.rpy.rpyToMatrix(math.radians(kept["roll"]), pitch, heading)
        else:
            gripper = _turn_between(current[:, 0], pointing) @ current
        jaws = gripper[:, 1] - (gripper[:, 1] @ pointing) * pointing
        self._pointing.targetAxis_world = _off_axis(pointing, current[:, 0])
        self._pointing.configure("pointing", "soft", 1.0 if "pitch" in held or heading_held else _KEPT_WEIGHT)
        self._jaws.targetAxis_world = _off_axis(jaws / np.linalg.norm(jaws), current[:, 1])
        self._jaws.configure("jaws", "soft", 1.0 if jaws_held else _KEPT_WEIGHT)
        target_frame = wanted.copy()
        for _ in range(_IK_ROUNDS):
            # The TCP is offset from the frame: aim the frame where it puts the TCP on its point.
            target_frame[:3, 3] = wanted[:3, 3] - frame[:3, :3] @ self._tool[:3, 3]
            joints = self.kinematics.inverse_kinematics(
                joints,
                target_frame,
                position_weight=_POINT_WEIGHT,
                orientation_weight=0.0,
                max_iters=_IK_ITERATIONS,
            )
            frame = self.kinematics.robot.get_T_world_frame(self.config.target_frame_name)
        # The QP meets the limits up to its tolerance: clip, since the server rejects any target past them.
        solved = self._from_degrees(np.degrees(np.clip(np.radians(joints), self._low, self._high)))
        return {**positions, **dict(zip(self.config.joints, solved, strict=True))}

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


def _angles(gripper: np.ndarray, vertical: bool | None = None) -> dict[str, float]:
    """Return `pitch`, `yaw` and `roll` of the gripper's axes (`MotionPlanner._gripper`) in the base frame.

    `vertical` reads them as pointing straight down or up (`yaw` the jaw line, `roll` 0) or not. By default, it is
    whether the gripper points within `_VERTICAL_DEG` of vertical.
    """
    roll, pitch, yaw = (float(value) for value in np.degrees(pin.rpy.matrixToRpy(gripper)))
    if vertical if vertical is not None else abs(pitch) >= 90 - _VERTICAL_DEG:
        # Pointing straight down or up, yaw and roll turn about the same axis: yaw takes the whole turn.
        closing = gripper[:, 1]
        yaw, roll = math.degrees(math.atan2(-closing[0], closing[1])), 0.0
    return {"pitch": pitch, "yaw": yaw, "roll": roll}


def _is_vertical(angles: dict[str, float]) -> bool:
    return abs(angles["pitch"]) >= 90 - _VERTICAL_DEG


def _direction_angles(direction: np.ndarray) -> tuple[float, float | None]:
    """Return the pitch below horizontal and the heading of a unit `direction`, in radians: no heading if vertical."""
    pitch = math.asin(float(np.clip(-direction[2], -1.0, 1.0)))
    if math.hypot(direction[0], direction[1]) < 1e-6:
        return pitch, None
    return pitch, math.atan2(direction[1], direction[0])


def _off_axis(target: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Return `target`, or a direction a micro-radian off it where it is parallel to `axis`.

    placo's axis-align task turns its axis about their cross product: parallel, the solver returns NaN.
    """
    if np.linalg.norm(np.cross(target, axis)) > 1e-9:
        return target
    other = np.array([1.0, 0.0, 0.0]) if abs(target[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    nudged = target + 1e-6 * np.cross(target, other)
    return nudged / np.linalg.norm(nudged)


def _turn_between(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the smallest rotation taking the unit vector `first` to `second`."""
    axis = np.cross(first, second)
    angle = math.atan2(float(np.linalg.norm(axis)), float(first @ second))
    if angle < 1e-9:
        return np.eye(3)
    return Rotation.from_rotvec(axis / np.linalg.norm(axis) * angle).as_matrix()


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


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
