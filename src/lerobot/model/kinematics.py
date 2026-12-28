# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lerobot.utils.import_utils import require_package

_placo_runtime_error: ImportError | None = None

if TYPE_CHECKING:
    import placo
else:
    try:
        import placo  # type: ignore[import-not-found]
    except ImportError as _placo_import_err:
        placo = None
        _placo_runtime_error = _placo_import_err


def _raise_if_placo_unusable() -> None:
    if placo is None and _placo_runtime_error is not None:
        raise ImportError(
            f"placo is installed but failed to import: {_placo_runtime_error!s}"
        ) from _placo_runtime_error


class RobotKinematics:
    """Robot kinematics using placo library for forward and inverse kinematics."""

    def __init__(
        self,
        urdf_path: str,
        target_frame_name: str = "gripper_frame_link",
        joint_names: list[str] | None = None,
        joint_signs: list[int] | None = None,
        joint_offsets_deg: list[float] | None = None,
    ):
        """
        Initialize placo-based kinematics solver.

        Args:
            urdf_path (str): Path to the robot URDF file
            target_frame_name (str): Name of the end-effector frame in the URDF
            joint_names (list[str] | None): List of joint names to use for the kinematics solver
            joint_signs (list[int] | None): Per-joint direction signs (+1 or -1) mapping motor degrees to URDF degrees
            joint_offsets_deg (list[float] | None): Per-joint zero offsets in degrees (`q_urdf = sign * q_motor + offset`)
        """
        require_package("placo", extra="placo-dep")
        _raise_if_placo_unusable()

        self.robot = placo.RobotWrapper(urdf_path)
        self.solver = placo.KinematicsSolver(self.robot)
        self.solver.mask_fbase(True)  # Fix the base

        self.target_frame_name = target_frame_name

        # Set joint names
        self.joint_names = list(self.robot.joint_names()) if joint_names is None else joint_names

        n_joints = len(self.joint_names)
        self.joint_signs = np.ones(n_joints) if joint_signs is None else np.asarray(joint_signs, dtype=float)
        self.joint_offsets_deg = (
            np.zeros(n_joints) if joint_offsets_deg is None else np.asarray(joint_offsets_deg, dtype=float)
        )
        if self.joint_signs.shape != (n_joints,) or not np.all(np.isin(self.joint_signs, (-1.0, 1.0))):
            raise ValueError(f"joint_signs must have {n_joints} values of +1 or -1, got {joint_signs}")
        if self.joint_offsets_deg.shape != (n_joints,):
            raise ValueError(f"joint_offsets_deg must have {n_joints} values, got {joint_offsets_deg}")

        # Initialize frame task for IK
        self.tip_frame = self.solver.add_frame_task(self.target_frame_name, np.eye(4))

    def motor_to_urdf_deg(self, motor_pos_deg: np.ndarray) -> np.ndarray:
        """Map calibrated motor joint angles (degrees) to URDF joint coordinates (degrees)."""
        return self.joint_signs * motor_pos_deg[: len(self.joint_names)] + self.joint_offsets_deg

    def urdf_to_motor_deg(self, urdf_pos_deg: np.ndarray) -> np.ndarray:
        """Map URDF joint coordinates (degrees) back to calibrated motor joint angles (degrees)."""
        return self.joint_signs * (urdf_pos_deg[: len(self.joint_names)] - self.joint_offsets_deg)

    def forward_kinematics(self, joint_pos_deg: np.ndarray) -> np.ndarray:
        """
        Compute forward kinematics for given joint configuration given the target frame name in the constructor.

        Args:
            joint_pos_deg: Joint positions in degrees (numpy array)

        Returns:
            4x4 transformation matrix of the end-effector pose
        """

        # Convert degrees to radians
        joint_pos_rad = np.deg2rad(self.motor_to_urdf_deg(joint_pos_deg))

        # Update joint positions in placo robot
        for i, joint_name in enumerate(self.joint_names):
            self.robot.set_joint(joint_name, joint_pos_rad[i])

        # Update kinematics
        self.robot.update_kinematics()

        # Get the transformation matrix
        return self.robot.get_T_world_frame(self.target_frame_name)

    def inverse_kinematics(
        self,
        current_joint_pos: np.ndarray,
        desired_ee_pose: np.ndarray,
        position_weight: float = 1.0,
        orientation_weight: float = 0.01,
        max_iters: int = 8,
    ) -> np.ndarray:
        """
        Compute inverse kinematics using placo solver.

        Args:
            current_joint_pos: Current joint positions in degrees (used as initial guess)
            desired_ee_pose: Target end-effector pose as a 4x4 transformation matrix
            position_weight: Weight for position constraint in IK
            orientation_weight: Weight for orientation constraint in IK, set to 0.0 to only constrain position
            max_iters: Number of placo Newton steps to run.

        Returns:
            Joint positions in degrees that achieve the desired end-effector pose
        """

        # Convert current joint positions to radians for initial guess
        current_joint_rad = np.deg2rad(self.motor_to_urdf_deg(current_joint_pos))

        # Set current joint positions as initial guess
        for i, joint_name in enumerate(self.joint_names):
            self.robot.set_joint(joint_name, current_joint_rad[i])

        # Update the target pose for the frame task
        self.tip_frame.T_world_frame = desired_ee_pose

        # Configure the task based on position_only flag
        self.tip_frame.configure(self.target_frame_name, "soft", position_weight, orientation_weight)

        # Solve IK.
        for _ in range(max_iters):
            self.solver.solve(True)
            self.robot.update_kinematics()

        # Extract joint positions
        joint_pos_rad = []
        for joint_name in self.joint_names:
            joint = self.robot.get_joint(joint_name)
            joint_pos_rad.append(joint)

        # Convert back to degrees
        joint_pos_deg = self.urdf_to_motor_deg(np.rad2deg(joint_pos_rad))

        # Preserve gripper position if present in current_joint_pos
        if len(current_joint_pos) > len(self.joint_names):
            result = np.zeros_like(current_joint_pos)
            result[: len(self.joint_names)] = joint_pos_deg
            result[len(self.joint_names) :] = current_joint_pos[len(self.joint_names) :]
            return result
        else:
            return joint_pos_deg


class GravityCompensation:
    """Joint torques that hold a fixed-base URDF model against gravity, computed with Placo."""

    def __init__(
        self,
        urdf_path: str | Path,
        joint_names: Sequence[str],
        base_frame: str,
    ) -> None:
        """
        Load a robot model for gravity compensation.

        Args:
            urdf_path (`str | Path`):
                Path to the URDF model.
            joint_names (`Sequence[str]`):
                Model joints to compensate, in the order torques are returned.
            base_frame (`str`):
                Name of the fixed base frame in the model.
        """
        require_package("placo", extra="placo-dep")
        _raise_if_placo_unusable()

        self.robot = placo.RobotWrapper(str(urdf_path))
        self.joint_names = list(joint_names)
        self.base_frame = base_frame

    def torques(
        self, joint_pos_rad: np.ndarray, extra_joint_pos: dict[str, float] | None = None
    ) -> np.ndarray:
        """
        Compute the torques that hold a configuration against gravity.

        Args:
            joint_pos_rad (`np.ndarray`):
                Positions of `joint_names` in radians.
            extra_joint_pos (`dict[str, float]`, *optional*):
                Positions of other model joints whose mass still loads the compensated joints (e.g. gripper
                fingers), in model units.

        Returns:
            `np.ndarray`: Torques in Nm for each joint in `joint_names`.
        """
        for joint_name, position in zip(self.joint_names, joint_pos_rad, strict=True):
            self.robot.set_joint(joint_name, float(position))
        for joint_name, position in (extra_joint_pos or {}).items():
            self.robot.set_joint(joint_name, float(position))
        self.robot.update_kinematics()
        torques = self.robot.static_gravity_compensation_torques_dict(self.base_frame)
        return np.asarray([torques[joint_name] for joint_name in self.joint_names])
