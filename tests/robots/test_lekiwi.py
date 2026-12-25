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

import subprocess
import sys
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


def test_lekiwi_turns_the_torque_of_its_wheels_off_when_it_cannot_tell_them_to_stop(tmp_path):
    robot = LeKiwi(
        LeKiwiConfig(
            port="/dev/null",
            id="kiwi",
            calibration_dir=tmp_path,
            cameras={},
            disable_torque_on_disconnect=False,
        )
    )
    robot.bus = MagicMock(is_connected=True)
    robot.bus.sync_write.side_effect = ConnectionError

    robot.disconnect()

    robot.bus.disable_torque.assert_called_once_with(robot.base_motors, num_retry=5)
    robot.bus.disconnect.assert_called_once_with(False)


HOST = """
import signal
import sys
from unittest.mock import MagicMock

import zmq

from lerobot.robots.lekiwi import lekiwi_host as host


first, *second = [getattr(signal, name) for name in sys.argv.pop().split()]


def disconnect():
    for signum in second:
        signal.raise_signal(signum)
    print("wheels stopped", flush=True)


robot = MagicMock(cameras={})
robot.get_observation.side_effect = lambda: signal.raise_signal(first) or {}
robot.disconnect.side_effect = disconnect
host.LeKiwi = lambda config: robot
host.LeKiwiHost = lambda config: MagicMock(
    connection_time_s=2, watchdog_timeout_ms=500, max_loop_freq_hz=30,
    zmq_cmd_socket=MagicMock(recv_string=MagicMock(side_effect=zmq.Again)),
)
host.main(host.LeKiwiServerConfig())
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("signals", ["SIGINT", "SIGTERM", "SIGHUP", "SIGTERM SIGHUP", "SIGHUP SIGTERM"])
def test_lekiwi_host_stops_the_wheels_however_it_is_told_to_end(signals):
    """The second signal of a pair arrives during the shutdown, as when the computer goes down."""
    pytest.importorskip("zmq", reason="pyzmq is required (install lerobot[lekiwi])")
    done = subprocess.run([sys.executable, "-c", HOST, signals], capture_output=True, text=True, timeout=120)
    assert "wheels stopped" in done.stdout, done.stderr
