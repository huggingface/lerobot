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

import math
import re

import numpy as np
import pytest

# IK runs on placo, from the `kinematics` extra.
pytest.importorskip("placo")

from lerobot.model.motion_planning import ANGLES, MotionPlanner, MotionPlanningError  # noqa: E402
from lerobot.utils.rotation import Rotation  # noqa: E402
from tests.fixtures.arm_urdf import (  # noqa: E402
    ARM_ACTIONS,
    ARM_FPS,
    ARM_MAX_VELOCITIES,
    ARM_START,
    ARM_URDF,
    YAM_JOINTS,
    YAM_LIMITS,
    YAM_MAX_VELOCITIES,
    YAM_START,
    YAM_URDF,
    arm_config,
    yam_config,
)


@pytest.fixture
def urdf_path(tmp_path):
    path = tmp_path / "arm.urdf"
    path.write_text(ARM_URDF)
    return path


@pytest.fixture
def planner(urdf_path):
    return MotionPlanner(arm_config(urdf_path), dict.fromkeys(ARM_ACTIONS, (-160.0, 160.0)))


def _point(pose: dict[str, float]) -> np.ndarray:
    return np.array([pose["x"], pose["y"], pose["z"]])


def _in_units(values: dict, joint_units: str) -> dict:
    """YAM's joint values in `joint_units`. The fixture's are in degrees."""
    scale = math.pi / 180 if joint_units == "radians" else 1.0
    return {
        action: np.multiply(value, scale) if action in YAM_JOINTS else value
        for action, value in values.items()
    }


def _turn(first: float, second: float) -> float:
    """Return the turn between two angles in degrees, wrapped to [-180, 180)."""
    return (second - first + 180) % 360 - 180


def _within_velocity_limits(start, trajectory, max_velocities) -> bool:
    previous = start
    for positions in trajectory:
        if any(abs(positions[a] - previous[a]) > max_velocities[a] / ARM_FPS + 1e-6 for a in max_velocities):
            return False
        previous = positions
    return True


def test_a_move_ends_at_its_target_along_a_straight_line(planner):
    start = planner.pose(ARM_START)
    goal = {"x": 0.2, "y": 0.05, "z": 0.1}

    trajectory = planner.plan_cartesian_path(ARM_START, goal, ARM_MAX_VELOCITIES, ARM_FPS)

    assert np.linalg.norm(_point(planner.pose(trajectory[-1])) - [0.2, 0.05, 0.1]) < 0.005
    line = _point(goal) - _point(start)
    for positions in trajectory:
        offset = _point(planner.pose(positions)) - _point(start)
        assert np.linalg.norm(offset - line * (offset @ line) / (line @ line)) < 0.005
    assert _within_velocity_limits(ARM_START, trajectory, ARM_MAX_VELOCITIES)


def test_a_move_slows_down_for_its_slowest_joint(planner):
    # The duration from the linear speed alone would turn lift.pos faster than its 10 degrees per second.
    slow = {**ARM_MAX_VELOCITIES, "lift.pos": 10.0}
    goal = {"z": planner.pose(ARM_START)["z"] - 0.03}

    fast = planner.plan_cartesian_path(ARM_START, goal, ARM_MAX_VELOCITIES, ARM_FPS)
    slowed = planner.plan_cartesian_path(ARM_START, goal, slow, ARM_FPS)

    assert len(slowed) > len(fast)
    assert _within_velocity_limits(ARM_START, slowed, slow)
    assert planner.pose(slowed[-1])["z"] == pytest.approx(goal["z"], abs=0.005)


def test_dimensions_left_out_keep_their_value(planner):
    start = planner.pose(ARM_START)

    trajectory = planner.plan_cartesian_path(ARM_START, {"z": start["z"] - 0.03}, ARM_MAX_VELOCITIES, ARM_FPS)

    end = planner.pose(trajectory[-1])
    for dimension in ("x", "y"):
        assert end[dimension] == pytest.approx(start[dimension], abs=0.005)
    for dimension in ("roll", "pitch", "yaw"):
        assert end[dimension] == pytest.approx(start[dimension], abs=1)
    assert trajectory[-1]["gripper.pos"] == ARM_START["gripper.pos"]  # the planner leaves the gripper alone


def test_a_five_joint_arm_holds_pitch_and_roll_while_its_heading_follows_the_tcp(planner):
    start = planner.pose(ARM_START)

    tilted_positions = planner.plan_cartesian_path(
        ARM_START, {"pitch": 40, "roll": 0}, ARM_MAX_VELOCITIES, ARM_FPS
    )[-1]

    tilted = planner.pose(tilted_positions)
    assert tilted["pitch"] == pytest.approx(40, abs=2)
    assert tilted["roll"] == pytest.approx(0, abs=2)
    assert np.linalg.norm(_point(tilted) - _point(start)) < 0.005
    # Sideways, the arm turns toward the TCP and keeps the angles it can hold.
    moved = planner.pose(
        planner.plan_cartesian_path(tilted_positions, {"y": tilted["y"] + 0.05}, ARM_MAX_VELOCITIES, ARM_FPS)[
            -1
        ]
    )
    assert np.linalg.norm(_point(moved) - (_point(tilted) + [0, 0.05, 0])) < 0.005
    assert moved["yaw"] == pytest.approx(math.degrees(math.atan2(moved["y"], moved["x"])), abs=2)
    for angle in ("pitch", "roll"):
        assert moved[angle] == pytest.approx(tilted[angle], abs=2)


def test_a_five_joint_arm_holds_a_roll_when_its_tcp_is_off_the_roll_axis(urdf_path):
    # As between the SO-101's jaws: turning the jaws moves the TCP, so the pan turns, and the heading with it.
    planner = MotionPlanner(
        arm_config(urdf_path, tool_offset_m=[0.02, 0.0, 0.0]), dict.fromkeys(ARM_ACTIONS, (-160.0, 160.0))
    )

    end = planner.pose(
        planner.plan_cartesian_path(ARM_START, {"pitch": 60, "roll": 45}, ARM_MAX_VELOCITIES, ARM_FPS)[-1]
    )

    assert end["pitch"] == pytest.approx(60, abs=2)
    assert end["roll"] == pytest.approx(45, abs=2)


def test_pointing_straight_down_yaw_turns_the_jaws(planner):
    trajectory = planner.plan_cartesian_path(
        ARM_START, {"x": 0.18, "z": 0.08, "pitch": 90, "yaw": 30}, ARM_MAX_VELOCITIES, ARM_FPS
    )

    end = planner.pose(trajectory[-1])
    assert np.linalg.norm(_point(end) - [0.18, 0.0, 0.08]) < 0.005
    assert end["pitch"] == pytest.approx(90, abs=2)
    assert end["yaw"] == pytest.approx(30, abs=2)
    assert end["roll"] == 0.0


@pytest.mark.parametrize(
    "targets, miss",
    [
        ({"yaw": 30}, "yaw by 30 degrees"),  # a five-joint arm's heading follows the TCP
        ({"pitch": 60}, "pitch by 10 degrees"),  # past the edge of reach, where the elbow is straight
    ],
)
def test_an_angle_the_arm_cannot_hold_is_rejected_with_one_it_can(planner, targets, miss):
    with pytest.raises(MotionPlanningError, match=f"misses {miss}") as rejected:
        planner.plan_cartesian_path(ARM_START, targets, ARM_MAX_VELOCITIES, ARM_FPS)

    suggested = re.search(r"it can hold (.+): ask for those", str(rejected.value))
    assert suggested is not None
    angles = {name: float(value) for name, value in (part.split() for part in suggested[1].split(", "))}
    assert angles.keys() == targets.keys()
    end = planner.pose(planner.plan_cartesian_path(ARM_START, angles, ARM_MAX_VELOCITIES, ARM_FPS)[-1])
    for angle, value in angles.items():
        assert abs(_turn(end[angle], value)) < 2


@pytest.mark.parametrize("joint_units", ["degrees", "radians"])  # YAM's `use_degrees: false` gives radians
def test_a_six_joint_arm_reaches_every_angle_and_keeps_those_a_move_leaves_out(tmp_path, joint_units):
    path = tmp_path / "yam.urdf"
    path.write_text(YAM_URDF)
    yam = MotionPlanner(
        yam_config(path, joint_units=joint_units),
        {action: tuple(limit) for action, limit in _in_units(YAM_LIMITS, joint_units).items()},
    )
    # Reaching forward, pointing 45 degrees down: every joint is clear of its limits.
    tilted = {**YAM_START, **dict(zip(YAM_JOINTS, [0.0, 60.0, 60.0, -45.0, 0.0, 0.0], strict=True))}
    start_positions = _in_units(tilted, joint_units)
    max_velocities = _in_units(YAM_MAX_VELOCITIES, joint_units)
    start = yam.pose(start_positions)
    goal = {"pitch": start["pitch"] - 15, "yaw": start["yaw"] + 45, "roll": start["roll"] + 20}

    trajectory = yam.plan_cartesian_path(start_positions, goal, max_velocities, ARM_FPS)

    end = yam.pose(trajectory[-1])
    assert np.linalg.norm(_point(end) - _point(start)) < 0.005
    for angle, value in goal.items():
        assert abs(_turn(end[angle], value)) < 2
    assert _within_velocity_limits(start_positions, trajectory, max_velocities)
    # Moving the TCP keeps all three angles.
    moved = yam.pose(
        yam.plan_cartesian_path(
            trajectory[-1], {"x": end["x"] + 0.05, "z": end["z"] - 0.05}, max_velocities, ARM_FPS
        )[-1]
    )
    assert np.linalg.norm(_point(moved) - (_point(end) + [0.05, 0, -0.05])) < 0.005
    for angle in ANGLES:
        assert abs(_turn(moved[angle], end[angle])) < 2


def test_a_move_lasts_long_enough_for_its_turn(tmp_path):
    path = tmp_path / "yam.urdf"
    path.write_text(YAM_URDF)
    yam = MotionPlanner(yam_config(path), {action: tuple(limit) for action, limit in YAM_LIMITS.items()})
    fast_joints = dict.fromkeys(YAM_MAX_VELOCITIES, 1000.0)

    # From pointing straight down, three angles change at once: the turn is larger than any one of them.
    trajectory = yam.plan_cartesian_path(
        YAM_START, {"pitch": 45, "yaw": 90, "roll": 45}, fast_joints, ARM_FPS
    )

    first, last = (yam._tcp_transform(positions)[:3, :3] for positions in (YAM_START, trajectory[-1]))
    turn = math.degrees(np.linalg.norm(Rotation.from_matrix(first.T @ last).as_rotvec()))
    assert len(trajectory) / ARM_FPS >= turn / yam.config.max_angular_velocity - 1 / ARM_FPS


@pytest.mark.parametrize(
    "targets, message",
    [
        ({"z": -0.1}, "outside end_effector_bounds"),
        ({"x": 0.39, "y": 0.0, "z": 0.45}, "misses its point"),  # inside the bounds, out of the arm's reach
        ({"pitch": 120}, r"outside \[-90, 90\]"),
    ],
)
def test_a_move_that_cannot_run_is_rejected_whole(planner, targets, message):
    with pytest.raises(MotionPlanningError, match=message):
        planner.plan_cartesian_path(ARM_START, targets, ARM_MAX_VELOCITIES, ARM_FPS)


def test_a_move_longer_than_its_step_limit_is_rejected_before_it_is_solved(planner, monkeypatch):
    solved_steps = []
    solve = planner._solve
    monkeypatch.setattr(planner, "_solve", lambda *args: solved_steps.append(args[-1]) or solve(*args))

    # Lowering the TCP 10 cm at 0.1 m/s takes 30 steps at 30 Hz.
    z = planner.pose(ARM_START)["z"]
    with pytest.raises(MotionPlanningError, match="more than the 0.33 s allowed"):
        planner.plan_cartesian_path(ARM_START, {"z": z - 0.1}, ARM_MAX_VELOCITIES, ARM_FPS, max_steps=10)
    # The planner runs on the control loop: it never solves more steps than the move allows.
    assert sum(solved_steps) <= 10


def test_the_solver_stays_inside_the_server_limits(urdf_path):
    limits = {**dict.fromkeys(ARM_ACTIONS, (-160.0, 160.0)), "elbow.pos": (-160.0, 70.0)}
    planner = MotionPlanner(arm_config(urdf_path), limits)

    # Without the server's limit this move takes the elbow to about 91.
    trajectory = planner.plan_cartesian_path(
        ARM_START, {"x": 0.12, "y": 0.0, "z": 0.2}, ARM_MAX_VELOCITIES, ARM_FPS
    )

    assert max(positions["elbow.pos"] for positions in trajectory) == pytest.approx(70.0, abs=1e-6)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"joints": []}, "needs a urdf_path and the joints"),
        ({"urdf_joint_names": ["pan"]}, "one URDF joint per action"),
        ({"joint_units": "turns"}, "degrees or radians"),
        ({"end_effector_bounds": {"min": [0.0, 0.0, 0.6], "max": [0.4, 0.4, 0.5]}}, "below its max"),
        ({"end_effector_bounds": {"min": [0.0, 0.0, 0.0]}}, "needs a min and a max"),
        ({"tool_offset_m": [0.0, 0.0]}, "three finite numbers"),
        ({"max_angular_velocity": 0.0}, "must be positive"),
        ({"approach_axis": [0.0, 0.0, 0.0]}, "must not be zero"),
        ({"closing_axis": [0.0, 0.0, 1.0]}, "perpendicular to approach_axis"),
    ],
)
def test_bad_end_effector_settings_are_rejected(urdf_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        arm_config(urdf_path, **overrides)
