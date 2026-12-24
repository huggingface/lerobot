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

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from lerobot.robots.maker_follower import MakerFollower, maker_follower as maker_module, mit_bus
from lerobot.robots.maker_follower.config_maker_follower import MOTOR_NAMES
from lerobot.robots.yam_follower import mit_control


def without_hardware_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build Maker Arms without the maker extra: a `FakeMotorBridge` replaces MotorBridge."""
    monkeypatch.setattr(maker_module, "require_package", lambda *a, **kw: None)
    monkeypatch.setattr(maker_module, "require_robstride_mit", lambda: None)
    monkeypatch.setattr(mit_bus, "MotorBridgeController", FakeMotorBridge, raising=False)


def use_fake_bridge(
    monkeypatch: pytest.MonkeyPatch, fake: "FakeMotorBridge | None" = None
) -> "FakeMotorBridge":
    """Make every bus that connects open `fake`, a new `FakeMotorBridge` by default."""
    fake = FakeMotorBridge() if fake is None else fake

    def open_bridge(channel: str) -> FakeMotorBridge:
        fake.channel = channel
        return fake

    monkeypatch.setattr(mit_bus, "MotorBridgeController", open_bridge, raising=False)
    return fake


class FakeMotor:
    """MotorBridge handle of one RobStride MIT motor of a `FakeMotorBridge`."""

    def __init__(self, bridge: "FakeMotorBridge", name: str) -> None:
        self.bridge, self.name = bridge, name
        self.state: SimpleNamespace | None = None
        self.sequence = 0
        self.received_at = 0.0
        self.fault_word: int | None = None
        self.fault_legacy_format = False
        self.fault_sequence = 0
        self.fault_received_at = 0.0
        self.closed = False

    def send_mit(self, pos: float, vel: float, kp: float, kd: float, tau: float) -> None:
        self.bridge.send("mit", self.name, pos, vel, kp, kd, tau)

    def clear_error(self) -> None:
        self.bridge.send("clear", self.name)

    def enable(self) -> None:
        self._send_and_wait("enable")

    def disable(self) -> None:
        self._send_and_wait("disable")

    def _send_and_wait(self, kind: str) -> None:
        """Like MotorBridge, raise unless the motor answers the command with feedback."""
        before = self.sequence
        self.bridge.send(kind, self.name)
        self.bridge.poll_feedback_once()
        if self.sequence == before:
            raise RuntimeError(f"{kind} failed: robstride_mit response timeout")

    def robstride_mit_request_fault(self) -> None:
        self.bridge.send("fault_query", self.name)

    def robstride_mit_get_fault(self) -> SimpleNamespace | None:
        if self.fault_word is None:
            return None
        return SimpleNamespace(
            fault_word=self.fault_word,
            legacy_format=self.fault_legacy_format,
            age_s=time.monotonic() - self.fault_received_at,
            sequence=self.fault_sequence,
        )

    def robstride_mit_get_run_mode(self, timeout_ms: int = 120) -> int | None:
        self.bridge.sent.append(("run_mode", self.name))
        return self.bridge.run_modes.get(self.name)

    def get_state_snapshot(self) -> SimpleNamespace | None:
        if self.state is None:
            return None
        return SimpleNamespace(
            state=self.state,
            feedback_age_s=time.monotonic() - self.received_at,
            feedback_sequence=self.sequence,
        )

    def close(self) -> None:
        self.closed = True


class FakeMotorBridge:
    """MotorBridge with the Maker Arm's seven RobStride motors on the MIT protocol.

    Motors answer commands only: an MIT command, enable, disable or clear with feedback, a fault query with their
    fault word. Motor states are by name, in radians, radians per second and newton-metres. `sent` lists every
    frame as `(kind, motor, *values)`, and `queue` holds the replies not polled yet.

    Motors in `silent` don't answer; `ignore` maps a frame kind to the motors that ignore it; motors in `stuck`
    answer an enable or disable without changing torque; `send_errors` are motors whose frames can't be sent. `drop` and `delay` count, per motor, the next replies that are lost or
    that arrive only after the motor's next frame. `make_legacy` gives a motor old firmware: no run mode, a
    status code that stays 0 and a five-byte fault word. A motor's `warning` and `temperature` (°C) are those
    of its feedback.
    """

    def __init__(self, channel: str = "can0") -> None:
        self.channel = channel
        self.motors = {
            name: {
                "position": 0.0,
                "velocity": 0.0,
                "torque": 0.0,
                "enabled": False,
                "fault_flag": False,
                "warning": False,
                "temperature": 30.0,
            }
            for name in MOTOR_NAMES
        }
        self.fault_words: dict[str, int] = {}
        self.run_modes: dict[str, int] = dict.fromkeys(MOTOR_NAMES, 0)
        self.reports_status = set(MOTOR_NAMES)
        self.legacy_fault_format: set[str] = set()
        self.silent: set[str] = set()
        self.stuck: set[str] = set()
        self.ignore: dict[str, set[str]] = {}
        self.send_errors: set[str] = set()
        self.drop: dict[str, int] = {}
        self.delay: dict[str, int] = {}
        self.delayed: dict[str, list] = {}
        self.added: list[tuple[int, int, str]] = []
        self.handles: dict[str, FakeMotor] = {}
        self.queue: list[tuple[str, str, object]] = []
        self.sent: list[tuple] = []
        self.closed = False

    def add_robstride_mit_motor(self, motor_id: int, feedback_id: int, model: str) -> FakeMotor:
        self.added.append((motor_id, feedback_id, model))
        name = MOTOR_NAMES[motor_id - 1]
        self.handles[name] = FakeMotor(self, name)
        return self.handles[name]

    def make_legacy(self, name: str) -> None:
        del self.run_modes[name]
        self.reports_status.discard(name)
        self.legacy_fault_format.add(name)

    def send(self, kind: str, name: str, *values: float) -> None:
        if name in self.send_errors:
            raise OSError("CAN write failed")
        self.sent.append((kind, name, *values))
        self.queue.extend(self.delayed.pop(name, []))
        if name in self.silent or name in self.ignore.get(kind, ()):
            return
        if kind == "fault_query":
            reply = (name, "fault", (self.fault_words.get(name, 0), name in self.legacy_fault_format))
        else:
            if kind in ("enable", "disable") and name not in self.stuck:
                self.motors[name]["enabled"] = kind == "enable"
            reply = (name, "state", self.state(name))
        if self.drop.get(name):
            self.drop[name] -= 1
        elif self.delay.get(name):
            self.delay[name] -= 1
            self.delayed.setdefault(name, []).append(reply)
        else:
            self.queue.append(reply)

    def state(self, name: str) -> SimpleNamespace:
        """The motor's feedback as MotorBridge decodes it."""
        motor = self.motors[name]
        return SimpleNamespace(
            can_id=MOTOR_NAMES.index(name) + 1,
            arbitration_id=mit_bus.HOST_ID,
            status_code=2 if motor["enabled"] and name in self.reports_status else 0,
            pos=motor["position"],
            vel=motor["velocity"],
            torq=motor["torque"],
            t_mos=0.0,
            t_rotor=motor["temperature"],
            fault_code=int(motor["fault_flag"]) | (int(motor["warning"]) << 1),
        )

    def poll_feedback_once(self) -> None:
        now = time.monotonic()
        while self.queue:
            name, kind, value = self.queue.pop(0)
            handle = self.handles[name]
            if kind == "state":
                handle.state, handle.received_at = value, now
                handle.sequence += 1
            else:
                (handle.fault_word, handle.fault_legacy_format), handle.fault_received_at = value, now
                handle.fault_sequence += 1

    def close(self) -> None:
        self.closed = True

    def frames(self, name: str | None = None, kind: str | None = None) -> list[tuple]:
        """The frames sent, to one motor and of one kind if given."""
        return [
            frame
            for frame in self.sent
            if (name is None or frame[1] == name) and (kind is None or frame[0] == kind)
        ]

    def kinds(self, name: str) -> list[str]:
        return [frame[0] for frame in self.sent if frame[1] == name]

    def last_mit(self, name: str) -> SimpleNamespace | None:
        """The last MIT command sent to a motor."""
        frames = self.frames(name, "mit")
        if not frames:
            return None
        position, velocity, kp, kd, torque = frames[-1][2:]
        return SimpleNamespace(position=position, velocity=velocity, kp=kp, kd=kd, torque=torque)

    def enabled(self) -> list[bool]:
        return [motor["enabled"] for motor in self.motors.values()]

    def age(self, name: str, seconds: float, what: str = "state") -> None:
        """Make a motor's last feedback, or its last fault word, `seconds` older."""
        if what == "state":
            self.handles[name].received_at -= seconds
        else:
            self.handles[name].fault_received_at -= seconds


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
