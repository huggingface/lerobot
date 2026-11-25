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

"""Mocked CAN hardware for the single-arm and bimanual Maker Arm follower tests."""

import struct
import threading
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from lerobot.motors.robstride import robstride as robstride_module
from lerobot.robots.maker_follower import MakerFollower, mit_bus
from lerobot.robots.maker_follower.config_maker_follower import MOTOR_NAMES
from lerobot.robots.yam_follower import mit_control

HOST_ID = 0xFD
# Velocity and torque ranges of the RS00, and of the RS02 of motors 2 and 3.
_RANGES = {motor_id: (44.0, 17.0) if motor_id in (2, 3) else (33.0, 14.0) for motor_id in range(1, 8)}
_P_MAX = 12.57


def _to_uint(value, low, high, bits):
    value = min(max(value, low), high)
    return int((value - low) / (high - low) * ((1 << bits) - 1))


def _to_float(value, low, high, bits):
    return value / ((1 << bits) - 1) * (high - low) + low


def feedback_frame(motor_id, position, torque=0.0, velocity=0.0, flags=0, mode=0, temperature=30.0):
    """MIT feedback of one motor: radians, newton-metres, radians per second, byte 6 flags, mode and °C."""
    v_max, t_max = _RANGES[motor_id]
    q = _to_uint(position, -_P_MAX, _P_MAX, 16)
    v = _to_uint(velocity, -v_max, v_max, 12)
    t = _to_uint(torque, -t_max, t_max, 12)
    tenths = round(temperature * 10)
    status = (mode << 6) | flags | (tenths >> 8)
    return bytes(
        [motor_id, q >> 8, q & 0xFF, v >> 4, ((v & 0xF) << 4) | (t >> 8), t & 0xFF, status, tenths & 0xFF]
    )


def decode_mit(data):
    """Position (rad), kp and kd of an MIT command frame."""
    q = (data[0] << 8) | data[1]
    kp = ((data[3] & 0xF) << 8) | data[4]
    kd = (data[5] << 4) | (data[6] >> 4)
    return _to_float(q, -_P_MAX, _P_MAX, 16), _to_float(kp, 0, 500, 12), _to_float(kd, 0, 5, 12)


def is_command(data, opcode):
    return bytes(data[:6]) == b"\xff" * 6 and data[7] == opcode


class FakeRobstrideCan:
    """python-can bus of motors 1 to 7, answering like RobStride motors in MIT mode."""

    def __init__(self):
        ids = range(1, 8)
        self.positions = dict.fromkeys(ids, 0.0)
        self.velocities = dict.fromkeys(ids, 0.0)
        self.torques = dict.fromkeys(ids, 0.0)
        self.flags = dict.fromkeys(ids, 0)
        self.enabled = dict.fromkeys(ids, False)
        # Run mode of motors whose firmware has parameter access; they also report their mode.
        self.params = {motor_id: {0x7005: 0} for motor_id in ids}
        self.mode_bits = set(ids)
        # Fault words that only the fault query reports, and replies that answer every command.
        self.fault_words: dict[int, int] = {}
        self.faults: dict[int, bytes] = {}
        self.silent: set[int] = set()
        self.ignore: dict[int, set[int]] = {}  # opcode to the motors that ignore it
        self.send_errors: set[int] = set()
        # Motor ID to how many of its next replies are dropped, or arrive only after its next command.
        self.drop: dict[int, int] = {}
        self.delay: dict[int, int] = {}
        self.delayed: dict[int, list] = {}
        self.sent: list[tuple[int, bytes]] = []
        self.replies: deque = deque()
        self.lock = threading.Lock()
        self.closed = False

    def make_legacy(self, motor_id):
        """Old firmware: no parameters, no mode bits."""
        del self.params[motor_id]
        self.mode_bits.discard(motor_id)

    def send(self, msg, timeout=None):
        arbitration_id, data = msg.arbitration_id, bytes(msg.data)
        with self.lock:
            motor_id = arbitration_id & 0xFF
            if motor_id in self.send_errors:
                raise OSError("CAN write failed")
            self.sent.append((arbitration_id, data))
            self.replies.extend(self.delayed.pop(motor_id, []))
            if motor_id in self.silent:
                return
            if arbitration_id & 0x700 == 0x300:
                self._parameter(arbitration_id, data)
                return
            opcode = data[7] if bytes(data[:6]) == b"\xff" * 6 else None
            if motor_id in self.ignore.get(opcode, ()):
                return
            if motor_id in self.faults:
                reply = bytes([motor_id]) + self.faults[motor_id]
            elif opcode == 0xFB and data[6] == 0:
                reply = bytes([motor_id]) + self.fault_words.get(motor_id, 0).to_bytes(4, "little") + bytes(3)
            else:
                if opcode == 0xFE:
                    self.positions[motor_id] = 0.0
                elif opcode == 0xFC:
                    self.enabled[motor_id] = True
                elif opcode == 0xFD:
                    self.enabled[motor_id] = False
                mode = 2 if self.enabled[motor_id] and motor_id in self.mode_bits else 0
                reply = feedback_frame(
                    motor_id,
                    self.positions[motor_id],
                    self.torques[motor_id],
                    self.velocities[motor_id],
                    self.flags[motor_id],
                    mode,
                )
            frame = SimpleNamespace(arbitration_id=HOST_ID, data=bytearray(reply))
            if self.drop.get(motor_id):
                self.drop[motor_id] -= 1
            elif self.delay.get(motor_id):
                self.delay[motor_id] -= 1
                self.delayed.setdefault(motor_id, []).append(frame)
            else:
                self.replies.append(frame)

    def _parameter(self, arbitration_id, data):
        motor_id, index = arbitration_id & 0xFF, struct.unpack_from("<H", data)[0]
        params = self.params.get(motor_id, {})
        if arbitration_id & 0x700 == 0x300 and index in params:
            reply = struct.pack("<H2xI", index, params[index])
            self.replies.append(SimpleNamespace(arbitration_id=arbitration_id, data=bytearray(reply)))

    def recv(self, timeout=None):
        with self.lock:
            return self.replies.popleft() if self.replies else None

    def shutdown(self):
        self.closed = True

    def frames_to(self, arbitration_id):
        with self.lock:
            return [data for sent_id, data in self.sent if sent_id == arbitration_id]


def use_fake_can(monkeypatch, fake=None):
    """Route `RobstrideMotorsBus` to a `FakeRobstrideCan`, without python-can installed."""
    fake = FakeRobstrideCan() if fake is None else fake
    monkeypatch.setattr(robstride_module, "require_package", lambda *a, **kw: None)
    fake_can = SimpleNamespace(
        Message=SimpleNamespace, CanError=OSError, interface=SimpleNamespace(Bus=lambda **kwargs: fake)
    )
    monkeypatch.setattr(robstride_module, "can", fake_can)
    monkeypatch.setattr(mit_bus, "can", fake_can, raising=False)
    return fake


def raw_states(gripper=0.0):
    position = np.array([0, 0, 0, 0, 0, 0, gripper], dtype=float)
    return mit_control.MotorStates(position=position, velocity=np.zeros(7), torque=np.zeros(7))


def mock_bus(states=None):
    bus = MagicMock(spec=mit_bus.MakerMotorsBus)
    bus.enabled = False
    bus.motor_ids = dict(zip(MOTOR_NAMES, range(1, 8), strict=True))
    bus.motor_names = MOTOR_NAMES
    bus.has_parameters = dict.fromkeys(MOTOR_NAMES, True)
    bus.legacy_motors = []
    bus.torque_unknown = []
    bus.confirm_torque_off.return_value = True
    bus.read_each.return_value = (raw_states(), np.ones(7, dtype=bool))
    bus.send_confirmed.return_value = []
    bus.sample.return_value = (raw_states(), np.ones(7, dtype=bool), dict.fromkeys(MOTOR_NAMES, 0))
    bus.read_states.return_value = raw_states() if states is None else states
    return bus


def attach_bus(arm: MakerFollower, bus):
    arm.bus = arm.controller._bus = bus
    return bus


def mock_hardware(arm: MakerFollower, monkeypatch):
    """Mock the arm's bus, and replace its control loop with one that returns at once."""
    attach_bus(arm, mock_bus())
    monkeypatch.setattr(arm.controller, "_run", lambda: None)


def mark_running(controller: mit_control.MitController):
    """Make the controller report active, with a finished thread that stop() can join."""
    controller._thread = threading.Thread(target=lambda: None)
    controller._thread.start()


def make_ready(arm: MakerFollower, position=None):
    """Mark the arm connected, with its controller active at `position` (zeros by default)."""
    arm._connected = True
    position = np.zeros(7) if position is None else np.asarray(position, dtype=float)
    zeros = np.zeros(7)
    # The base method skips the start check, so tests can start anywhere.
    mit_control.MitController._set_initial_state(
        arm.controller, mit_control.JointState(position=position, velocity=zeros, torque=zeros)
    )
    arm._start_position = position.copy()
    mark_running(arm.controller)


def save_calibration(arm: MakerFollower):
    """Save a calibration, as `calibrate()` does after setting the zero."""
    arm.calibration = {
        name: robstride_module.MotorCalibration(
            id=i, drive_mode=0, homing_offset=0, range_min=-180, range_max=180
        )
        for i, name in enumerate(MOTOR_NAMES, start=1)
    }
    arm._save_calibration()
