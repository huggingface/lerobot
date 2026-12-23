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
from unittest.mock import MagicMock, patch

import pytest

from lerobot.robots.omx_follower import OmxFollower, OmxFollowerConfig


def _make_bus_mock() -> MagicMock:
    """Return a bus mock with just the attributes used by the robot."""
    bus = MagicMock(name="DynamixelBusMock")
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


@contextmanager
def _make_follower(tmp_path, **config_kwargs):
    bus_mock = _make_bus_mock()

    def _bus_side_effect(*_args, **kwargs):
        bus_mock.motors = kwargs["motors"]
        bus_mock.sync_read.return_value = dict.fromkeys(bus_mock.motors, 0.0)
        bus_mock.is_calibrated = True
        return bus_mock

    with (
        patch(
            "lerobot.robots.omx_follower.omx_follower.SerialMotorsBus",
            side_effect=_bus_side_effect,
        ),
        patch.object(OmxFollower, "configure", lambda self: None),
    ):
        cfg = OmxFollowerConfig(port="/dev/null", calibration_dir=tmp_path, **config_kwargs)
        robot = OmxFollower(cfg)
        robot.connect()
        yield robot
        if robot.is_connected:
            robot.disconnect()


def test_send_action_without_joint_limits_is_unchanged(tmp_path):
    with _make_follower(tmp_path) as follower:
        action = {f"{m}.pos": -90.0 for m in follower.bus.motors}
        assert follower.send_action(action) == action
        follower.bus.sync_write.assert_called_once_with(
            "Goal_Position", dict.fromkeys(follower.bus.motors, -90.0)
        )


def test_send_action_clips_to_joint_limits(tmp_path):
    joint_limits = {"shoulder_lift": (-64.3, 43.1), "wrist_flex": (-54.2, 59.5)}
    with _make_follower(tmp_path, joint_limits=joint_limits) as follower:
        action = {
            "shoulder_pan.pos": -80.0,  # no limit configured: sent as is
            "shoulder_lift.pos": -67.8,  # below the minimum
            "elbow_flex.pos": 10.0,
            "wrist_flex.pos": 64.0,  # above the maximum
            "wrist_roll.pos": 0.0,
            "gripper.pos": 50.0,
        }
        sent = follower.send_action(action)

        expected = {**action, "shoulder_lift.pos": -64.3, "wrist_flex.pos": 59.5}
        assert sent == expected
        follower.bus.sync_write.assert_called_once_with(
            "Goal_Position", {k.removesuffix(".pos"): v for k, v in expected.items()}
        )


def test_joint_limits_are_applied_before_max_relative_target(tmp_path):
    # Present position is 0 for every motor (see the bus mock), so the clipped goal of -5 is within reach.
    with _make_follower(tmp_path, joint_limits={"shoulder_lift": (-5.0, 5.0)}, max_relative_target=10.0) as f:
        sent = f.send_action({"shoulder_lift.pos": -30.0})
        assert sent == {"shoulder_lift.pos": -5.0}


def test_joint_limits_reject_min_above_max():
    with pytest.raises(ValueError, match="must be \\(min, max\\)"):
        OmxFollowerConfig(port="/dev/null", joint_limits={"shoulder_lift": (10.0, -10.0)})


def test_joint_limits_reject_unknown_joint(tmp_path):
    with (
        pytest.raises(ValueError, match="unknown joints"),
        _make_follower(tmp_path, joint_limits={"shoulder": (-10.0, 10.0)}),
    ):
        pass
