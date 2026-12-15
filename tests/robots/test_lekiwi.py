#!/usr/bin/env python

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

import json
from unittest.mock import MagicMock

import pytest

pytest.importorskip("rustypot", reason="rustypot is required (install lerobot[serial-motors])")

from lerobot.motors import MotorCalibration
from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig


def test_lekiwi_calibrates_its_arm_by_hand_and_leaves_its_wheels_at_the_whole_encoder(tmp_path, monkeypatch):
    robot = LeKiwi(LeKiwiConfig(port="/dev/null", id="kiwi", calibration_dir=tmp_path, cameras={}))
    arm = {
        motor: MotorCalibration(
            id=robot.bus.motors[motor].id, drive_mode=0, homing_offset=10, range_min=100, range_max=200
        )
        for motor in robot.arm_motors
    }
    monkeypatch.setattr(robot.bus, "record_calibration", MagicMock(return_value=arm))
    monkeypatch.setattr(robot.bus, "write_calibration", MagicMock())

    robot.calibrate()

    robot.bus.record_calibration.assert_called_once_with(
        "position", full_turn_motors=["arm_wrist_roll"], motors=robot.arm_motors
    )
    assert robot.calibration == arm | {
        motor: MotorCalibration(
            id=robot.bus.motors[motor].id, drive_mode=0, homing_offset=0, range_min=0, range_max=4095
        )
        for motor in robot.base_motors
    }
    robot.bus.write_calibration.assert_called_once_with(robot.calibration)


def test_lekiwi_client_hold_stops_the_base_and_keeps_the_arm():
    pytest.importorskip("zmq")
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig

    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip="localhost", id="kiwi", cameras={}))
    robot._is_connected = True
    robot.zmq_cmd_socket = MagicMock()
    arm = [key for key in robot.action_features if key.endswith(".pos")]
    with pytest.raises(RuntimeError, match="arm position"):
        robot.hold()

    robot.last_remote_state = dict.fromkeys(robot.action_features, 1.0)
    robot.send_action({arm[0]: 5.0, "x.vel": 0.3})
    robot.hold()
    sent = json.loads(robot.zmq_cmd_socket.send_string.call_args.args[0])
    assert sent == {**dict.fromkeys(arm, 1.0), arm[0]: 5.0, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
