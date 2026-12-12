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

"""Tests of `MotionPlanner`: straight-line end-effector moves, rejected whole when any step fails."""

import numpy as np
import pytest

pytest.importorskip("placo")

from lerobot.model import RobotKinematics  # noqa: E402
from tests.fixtures.arm_urdf import ARM_URDF  # noqa: E402

JOINTS = ["pan", "lift", "elbow", "wrist", "roll"]


@pytest.fixture
def urdf_path(tmp_path):
    path = tmp_path / "arm.urdf"
    path.write_text(ARM_URDF)
    return str(path)


def test_inverse_kinematics_starts_from_the_joints_it_is_given(urdf_path):
    seed = np.array([0.0, 20.0, 40.0, 30.0, 0.0])
    target = RobotKinematics(urdf_path, "tip", JOINTS).forward_kinematics(
        np.array([5.0, 25.0, 35.0, 30.0, 0.0])
    )
    # A forward kinematics call leaves the model at another pose, as an observation step does between two actions.
    moved = RobotKinematics(urdf_path, "tip", JOINTS)
    moved.forward_kinematics(np.array([40.0, -30.0, 60.0, -20.0, 10.0]))
    fresh = RobotKinematics(urdf_path, "tip", JOINTS)

    solved = moved.inverse_kinematics(seed, target, max_iters=1)

    np.testing.assert_allclose(solved, fresh.inverse_kinematics(seed, target, max_iters=1), atol=1e-6)


def test_inverse_kinematics_moves_only_the_joints_it_is_given(urdf_path):
    kinematics = RobotKinematics(urdf_path, "tip", ["pan", "lift", "elbow"])
    target = RobotKinematics(urdf_path, "tip", JOINTS).forward_kinematics(
        np.array([10.0, 20.0, 30.0, 40.0, 0.0])
    )

    kinematics.inverse_kinematics(np.zeros(3), target, orientation_weight=0.0)

    assert kinematics.robot.get_joint("wrist") == 0.0
    assert kinematics.robot.get_joint("roll") == 0.0
