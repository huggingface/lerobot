#!/usr/bin/env python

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

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import lerobot.robots.so_follower.so_follower as so_follower_module
from lerobot.robots.so_follower import (
    SO100Follower,
    SO100FollowerConfig,
)
from lerobot.utils.joint_timestamp_buffer import JointTimestampBuffer


def _make_bus_mock() -> MagicMock:
    """Return a bus mock with just the attributes used by the robot."""
    bus = MagicMock(name="FeetechBusMock")
    bus.is_connected = False

    def _connect():
        bus.is_connected = True

    def _disconnect(_disable=True):
        bus.is_connected = False

    bus.connect.side_effect = _connect
    bus.disconnect.side_effect = _disconnect

    @contextmanager
    def _dummy_cm():
        yield

    bus.torque_disabled.side_effect = _dummy_cm

    return bus


@pytest.fixture
def follower(tmp_path):
    bus_mock = _make_bus_mock()

    def _bus_side_effect(*_args, **kwargs):
        bus_mock.motors = kwargs["motors"]
        motors_order: list[str] = list(bus_mock.motors)

        bus_mock.sync_read.return_value = {motor: idx for idx, motor in enumerate(motors_order, 1)}
        bus_mock.sync_write.return_value = None
        bus_mock.write.return_value = None
        bus_mock.disable_torque.return_value = None
        bus_mock.enable_torque.return_value = None
        bus_mock.is_calibrated = True
        return bus_mock

    with (
        patch(
            "lerobot.robots.so_follower.so_follower.SerialMotorsBus",
            side_effect=_bus_side_effect,
        ),
        patch.object(SO100Follower, "configure", lambda self: None),
    ):
        cfg = SO100FollowerConfig(port="/dev/null", calibration_dir=tmp_path)
        robot = SO100Follower(cfg)
        yield robot
        if robot.is_connected:
            robot.disconnect()


def test_connect_disconnect(follower):
    assert not follower.is_connected

    follower.connect()
    assert follower.is_connected

    follower.disconnect()
    assert not follower.is_connected


def test_get_observation(follower):
    follower.connect()
    obs = follower.get_observation()

    expected_keys = {f"{m}.pos" for m in follower.bus.motors}
    assert set(obs.keys()) == expected_keys

    for idx, motor in enumerate(follower.bus.motors, 1):
        assert obs[f"{motor}.pos"] == idx


def test_observation_keys_match_features_with_mock_camera(follower):
    # `observation_features` and `get_observation()` must use the same depth predicate:
    # a bare mock camera is not a `DepthCamera`, so neither side may advertise `<cam>_depth`.
    cam = MagicMock(name="CameraMock")
    cam.height, cam.width = 480, 640
    follower.cameras = {"wrist": cam}
    follower.connect()

    obs = follower.get_observation()
    assert set(obs) == set(follower.observation_features)
    assert "wrist" in obs and "wrist_depth" not in obs


def test_get_observation_uses_read_retries(follower):
    # Feetech buses can intermittently fail a sync_read; the follower should forward the configured
    # retry count so transient failures don't abort the control loop (see #3131).
    follower.config.num_read_retries = 7
    follower.connect()
    follower.get_observation()

    follower.bus.sync_read.assert_called_once_with("Present_Position", num_retry=7)


def test_send_action_uses_read_retries(follower):
    follower.config.max_relative_target = 10.0
    follower.config.num_read_retries = 7
    follower.connect()

    action = {f"{motor}.pos": value * 10 for value, motor in enumerate(follower.bus.motors, 1)}
    follower.send_action(action)

    follower.bus.sync_read.assert_called_once_with("Present_Position", num_retry=7)


def test_send_action(follower):
    follower.connect()

    action = {f"{m}.pos": i * 10 for i, m in enumerate(follower.bus.motors, 1)}
    returned = follower.send_action(action)

    assert returned == action

    goal_pos = {m: (i + 1) * 10 for i, m in enumerate(follower.bus.motors)}
    follower.bus.sync_write.assert_called_once_with("Goal_Position", goal_pos)


def test_configure_writes_position_pid_coefficients():
    bus_mock = _make_bus_mock()
    bus_mock.motors = ["shoulder_pan"]
    robot = MagicMock()
    robot.bus = bus_mock
    robot.config = SO100FollowerConfig(
        port="/dev/null",
        position_p_coefficient=32,
        position_i_coefficient=1,
        position_d_coefficient=16,
    )

    SO100Follower.configure(robot)

    bus_mock.write.assert_any_call("P_Coefficient", "shoulder_pan", 32)
    bus_mock.write.assert_any_call("I_Coefficient", "shoulder_pan", 1)
    bus_mock.write.assert_any_call("D_Coefficient", "shoulder_pan", 16)


def test_get_observation_eye_hand_sync(follower):
    # With eye_hand_sync=True, use read_latest_with_timestamp to get the frame and its capture timestamp.
    cam = MagicMock(name="CameraMock")
    cam.height, cam.width = 480, 640
    cam.read_latest_with_timestamp.return_value = ("frame", 12345.0)
    follower.cameras = {"wrist": cam}
    follower.config.eye_hand_sync = True
    follower.connect()

    obs = follower.get_observation()

    cam.read_latest_with_timestamp.assert_called_once()
    cam.read_latest.assert_not_called()
    assert "wrist" in obs
    # The paired joint angles are still present in the observation.
    expected_state_keys = {f"{m}.pos" for m in follower.bus.motors}
    assert expected_state_keys <= set(obs)


def test_get_observation_default_no_sync(follower):
    # Default (eye_hand_sync=False) keeps the original read_latest path without timestamp pairing.
    cam = MagicMock(name="CameraMock")
    cam.height, cam.width = 480, 640
    cam.read_latest.return_value = "frame"
    follower.cameras = {"wrist": cam}
    follower.connect()

    obs = follower.get_observation()

    cam.read_latest.assert_called_once()
    cam.read_latest_with_timestamp.assert_not_called()
    assert "wrist" in obs


def test_get_observation_eye_hand_sync_is_camera_order_independent(follower, monkeypatch):
    # Regression test: the shared joint state must be determined by the camera capture
    # timestamps themselves (median reference), not by camera declaration order.
    def _make_cam(name, timestamp):
        cam = MagicMock(name=name)
        cam.height, cam.width = 480, 640
        cam.read_latest_with_timestamp.return_value = (f"{name}_frame", timestamp)
        return cam

    # Joint samples at 10.000 s (value 0) and 10.040 s (value 1). Camera timestamps
    # 10.018 s and 10.021 s straddle the midpoint: picking either camera directly selects
    # a different joint sample, while the median (10.0195 s) is nearest to the 10.000 s one.
    joints_early = {motor: 0 for motor in follower.bus.motors}
    joints_late = {motor: 1 for motor in follower.bus.motors}
    timestamps = {"wrist": 10.018, "front": 10.021}

    follower.config.eye_hand_sync = True
    follower.connect()
    # Pin the freshly read joint timestamp far from the synthetic camera timestamps.
    monkeypatch.setattr(so_follower_module, "time", SimpleNamespace(perf_counter=lambda: 20.0))

    results = []
    for order in (("wrist", "front"), ("front", "wrist")):
        follower._joint_timestamp_buffer = JointTimestampBuffer()
        follower._joint_timestamp_buffer.append(10.000, joints_early)
        follower._joint_timestamp_buffer.append(10.040, joints_late)
        cams = {name: _make_cam(name, ts) for name, ts in timestamps.items()}
        follower.cameras = {name: cams[name] for name in order}
        results.append(follower.get_observation())

    assert results[0] == results[1]
    for motor in follower.bus.motors:
        assert results[0][f"{motor}.pos"] == 0
