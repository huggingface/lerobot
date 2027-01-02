#!/usr/bin/env python

# Copyright 2027 The HuggingFace Inc. team. All rights reserved.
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

import numpy as np
import pytest

pytest.importorskip("placo")

from lerobot.model.kinematics import RobotKinematics  # noqa: E402

JOINT_NAMES = ["pan", "lift", "elbow", "wrist_flex", "wrist_roll"]
JOINT_AXES = ["0 0 1", "0 1 0", "0 1 0", "0 1 0", "1 0 0"]
Q_START = np.array([40.0, -60.0, 80.0, 30.0, 50.0])


@pytest.fixture
def urdf_path(tmp_path):
    """A 5-DoF arm with the joint layout of an SO-101."""
    inertial = '<inertial><mass value="0.1"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial>'
    parts = [f'<link name="base">{inertial}</link>']
    parent = "base"
    for name, axis in zip(JOINT_NAMES, JOINT_AXES, strict=True):
        parts.append(
            f'<link name="{name}_link">{inertial}</link>'
            f'<joint name="{name}" type="revolute"><parent link="{parent}"/><child link="{name}_link"/>'
            f'<origin xyz="0.1 0 0.02"/><axis xyz="{axis}"/>'
            '<limit lower="-3" upper="3" effort="10" velocity="10"/></joint>'
        )
        parent = f"{name}_link"
    parts.append(
        f'<link name="tip">{inertial}</link><joint name="tip_joint" type="fixed">'
        f'<parent link="{parent}"/><child link="tip"/><origin xyz="0.1 0 0"/></joint>'
    )
    path = tmp_path / "arm.urdf"
    path.write_text(f'<robot name="arm">{"".join(parts)}</robot>')
    return str(path)


def make_kinematics(urdf_path):
    return RobotKinematics(urdf_path, target_frame_name="tip", joint_names=JOINT_NAMES)


@pytest.mark.parametrize("max_iters", [1, 8])
def test_first_inverse_kinematics_call_keeps_a_reached_target(urdf_path, max_iters):
    target = make_kinematics(urdf_path).forward_kinematics(Q_START)

    result = make_kinematics(urdf_path).inverse_kinematics(Q_START, target, max_iters=max_iters)

    np.testing.assert_allclose(result, Q_START, atol=1e-3)


def test_inverse_kinematics_does_not_depend_on_the_previous_call(urdf_path):
    kinematics = make_kinematics(urdf_path)
    target = kinematics.forward_kinematics(Q_START + 5.0)

    kinematics.forward_kinematics(Q_START)
    expected = kinematics.inverse_kinematics(Q_START, target, max_iters=1)
    kinematics.forward_kinematics(-Q_START)
    result = kinematics.inverse_kinematics(Q_START, target, max_iters=1)

    np.testing.assert_allclose(result, expected, atol=1e-6)
