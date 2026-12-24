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

from types import SimpleNamespace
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


def test_lekiwi_host_does_not_follow_the_wall_clock(monkeypatch):
    """The clock is set back a minute while the base drives, and the commands stop."""
    zmq = pytest.importorskip("zmq", reason="pyzmq is required (install lerobot[lekiwi])")
    from lerobot.robots.lekiwi import lekiwi_host

    now, set_back, sleeps = 1000.0, 0.0, []

    def sleep(seconds):
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    def recv_string(flags):
        if now >= 1000.2:
            raise zmq.Again
        return '{"x.vel": 0.2}'

    def get_observation():
        nonlocal now, set_back
        now += 0.001
        if now >= 1000.2:
            set_back = 60.0
        return {}

    clock = SimpleNamespace(perf_counter=lambda: now, time=lambda: now - set_back, sleep=sleep)
    monkeypatch.setattr(lekiwi_host, "time", clock)
    robot = MagicMock(cameras={})
    robot.get_observation.side_effect = get_observation
    host = MagicMock(connection_time_s=1.0, watchdog_timeout_ms=200, max_loop_freq_hz=100)
    host.zmq_cmd_socket.recv_string.side_effect = recv_string
    monkeypatch.setattr(lekiwi_host, "LeKiwi", lambda config: robot)
    monkeypatch.setattr(lekiwi_host, "LeKiwiHost", lambda config: host)

    lekiwi_host.main(lekiwi_host.LeKiwiServerConfig())

    robot.stop_base.assert_called_once()
    assert max(sleeps) <= 1 / host.max_loop_freq_hz
