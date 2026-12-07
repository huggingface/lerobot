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

"""move_to: straight-line gripper moves solved on the server, refused whole when any step fails."""

import math

import numpy as np
import pytest

from lerobot.robot_server.kinematics import GripperKinematics, MoveToRefusedError
from tests.fixtures.arm_urdf import ARM_ACTIONS, ARM_FPS, ARM_SPEEDS, ARM_START, ARM_URDF, arm_config

# IK runs on placo, from the `kinematics` extra.
pytest.importorskip("placo")


@pytest.fixture
def urdf_path(tmp_path):
    path = tmp_path / "arm.urdf"
    path.write_text(ARM_URDF)
    return path


@pytest.fixture
def kinematics(urdf_path):
    return GripperKinematics(arm_config(urdf_path), dict.fromkeys(ARM_ACTIONS, (-160.0, 160.0)))


def _point(pose: dict[str, float]) -> np.ndarray:
    return np.array([pose["x"], pose["y"], pose["z"]])


def test_a_move_ends_at_its_target_along_a_straight_line(kinematics):
    start = kinematics.pose(ARM_START)
    goal = {"x": 0.2, "y": 0.05, "z": 0.1, "pitch": 60.0}

    waypoints = kinematics.plan_move_to(ARM_START, goal, ARM_SPEEDS, ARM_FPS)

    end = kinematics.pose(waypoints[-1])
    assert np.linalg.norm(_point(end) - [0.2, 0.05, 0.1]) < 0.005
    assert end["pitch"] == pytest.approx(60, abs=2)
    line = _point(goal) - _point(start)
    for waypoint in waypoints:
        offset = _point(kinematics.pose(waypoint)) - _point(start)
        assert np.linalg.norm(offset - line * (offset @ line) / (line @ line)) < 0.005
    previous = ARM_START
    for waypoint in waypoints:  # no action changes faster than its speed limit
        assert all(abs(waypoint[a] - previous[a]) <= ARM_SPEEDS[a] / ARM_FPS + 1e-6 for a in ARM_ACTIONS)
        previous = waypoint


def test_dimensions_left_out_keep_their_value(kinematics):
    start = kinematics.pose(ARM_START)

    waypoints = kinematics.plan_move_to(ARM_START, {"z": start["z"] - 0.03}, ARM_SPEEDS, ARM_FPS)

    end = kinematics.pose(waypoints[-1])
    assert end["x"] == pytest.approx(start["x"], abs=0.005)
    assert end["y"] == pytest.approx(start["y"], abs=0.005)
    assert end["pitch"] == pytest.approx(start["pitch"], abs=2)
    assert waypoints[-1]["roll.pos"] == ARM_START["roll.pos"]
    assert waypoints[-1]["gripper.pos"] == ARM_START["gripper.pos"]  # the planner leaves the gripper alone


def test_roll_turns_the_roll_joint_in_place(kinematics):
    waypoints = kinematics.plan_move_to(ARM_START, {"roll": 45.0}, ARM_SPEEDS, ARM_FPS)

    assert waypoints[-1]["roll.pos"] == pytest.approx(45)
    assert len(waypoints) >= math.ceil(
        45 / (ARM_SPEEDS["roll.pos"] / ARM_FPS)
    )  # within the roll joint's speed limit
    assert np.linalg.norm(_point(kinematics.pose(waypoints[-1])) - _point(kinematics.pose(ARM_START))) < 0.005


@pytest.mark.parametrize(
    "targets, message",
    [
        ({"z": -0.1}, "outside the workspace"),
        ({"x": 0.39, "y": 0.0, "z": 0.45}, "misses its point"),  # in the workspace, out of the arm's reach
        ({"pitch": 120.0}, r"outside \[-90, 90\]"),
    ],
)
def test_a_move_that_cannot_run_is_refused_whole(kinematics, targets, message):
    with pytest.raises(MoveToRefusedError, match=message):
        kinematics.plan_move_to(ARM_START, targets, ARM_SPEEDS, ARM_FPS)


def test_roll_needs_a_roll_joint(urdf_path):
    kinematics = GripperKinematics(
        arm_config(urdf_path, roll_joint=None), dict.fromkeys(ARM_ACTIONS, (-160.0, 160.0))
    )

    with pytest.raises(MoveToRefusedError, match="no roll joint"):
        kinematics.plan_move_to(ARM_START, {"roll": 10.0}, ARM_SPEEDS, ARM_FPS)


def test_the_solver_stays_inside_the_server_limits(urdf_path):
    limits = {**dict.fromkeys(ARM_ACTIONS, (-160.0, 160.0)), "elbow.pos": (-160.0, 70.0)}
    kinematics = GripperKinematics(arm_config(urdf_path), limits)

    try:
        waypoints = kinematics.plan_move_to(
            ARM_START, {"x": 0.12, "y": 0.0, "z": 0.2, "pitch": 30.0}, ARM_SPEEDS, ARM_FPS
        )
    except MoveToRefusedError:
        return  # refusing is fine; leaving the limit is not
    assert all(waypoint["elbow.pos"] <= 70.0 + 1e-6 for waypoint in waypoints)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"joints": []}, "needs a urdf and the joints"),
        ({"workspace_min_m": [0.0, 0.0, 0.6]}, "below workspace_max_m"),
        ({"tool_offset_m": [0.0, 0.0]}, "three finite numbers"),
        ({"approach_axis": [0.0, 0.0, 0.0]}, "must not be zero"),
    ],
)
def test_bad_end_effector_settings_are_rejected(urdf_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        arm_config(urdf_path, **overrides)
