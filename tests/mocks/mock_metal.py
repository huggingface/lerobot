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

"""Mocked CAN hardware for the Metal follower and leader tests."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from lerobot.robots.metal_follower import MetalFollower, metal_follower as metal_module, mit_bus
from lerobot.robots.yam_follower import mit_control


def without_hardware_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build Metal arms without the metal extra: a `FakeMotorBridge` replaces MotorBridge."""
    monkeypatch.setattr(metal_module, "require_package", lambda *a, **kw: None)
    monkeypatch.setattr(mit_bus, "MotorBridgeController", FakeMotorBridge, raising=False)


def raw_states(gripper=0.0):
    position = np.array([0, 0, 0, 0, 0, 0, gripper], dtype=float)
    return mit_control.MotorStates(position=position, velocity=np.zeros(7), torque=np.zeros(7))


def mock_bus(states=None):
    bus = MagicMock(spec=mit_bus.MetalMotorsBus)
    bus.motor_names = mit_bus.MOTOR_NAMES
    bus.enabled = False
    bus.read_states.return_value = raw_states() if states is None else states
    bus.read_fresh.return_value = (raw_states(), np.ones(7, dtype=bool), np.ones(7, dtype=bool))
    bus.send_confirmed.return_value = []
    counts = iter(range(1, 1_000_000))
    bus.sample.side_effect = lambda: (*bus.read_fresh()[:2], dict.fromkeys(mit_bus.MOTOR_NAMES, next(counts)))
    return bus


def attach_bus(arm: MetalFollower, bus):
    arm.bus = arm.controller._bus = bus
    return bus


def mock_hardware(arm: MetalFollower, monkeypatch: pytest.MonkeyPatch):
    """Mock the arm's bus, and replace its control loop with one that returns at once."""
    monkeypatch.setattr(arm.controller, "_run", lambda: None)
    return attach_bus(arm, mock_bus())


def mark_running(controller: mit_control.MitController):
    """Make the controller report active, with a finished thread that stop() can join."""
    controller._thread = threading.Thread(target=lambda: None)
    controller._thread.start()


def make_ready(arm: MetalFollower, position=None):
    """Mark the arm connected, with its controller active at `position` (zeros by default)."""
    arm._connected = True
    position = np.zeros(7) if position is None else np.asarray(position, dtype=float)
    zeros = np.zeros(7)
    # The base method skips the start check, so tests can start anywhere.
    mit_control.MitController._set_initial_state(
        arm.controller, mit_control.JointState(position=position, velocity=zeros, torque=zeros)
    )
    mark_running(arm.controller)


# MIT ranges (position in radians, velocity in radians per second, torque in newton-metres) of MotorBridge's
# stock model and of Metal's motors, from the Metal Arm v1 profile.
STOCK_RANGES = (12.5, 10.0, 28.0)
METAL_RANGES = {
    "shoulder_pan": (6.28, 10.0, 30.0),
    "shoulder_lift": (6.28, 10.0, 120.0),
    "elbow_flex": (6.28, 10.0, 30.0),
    "wrist_flex": (6.28, 10.0, 30.0),
    "wrist_yaw": (6.28, 30.0, 20.0),
    "wrist_roll": (6.28, 30.0, 20.0),
    "gripper": (6.28, 30.0, 20.0),
}


class FakeMotor:
    """MotorBridge handle of one motor of a `FakeMotorBridge`."""

    def __init__(self, bridge: "FakeMotorBridge", name: str) -> None:
        self.bridge, self.name = bridge, name
        self.state: SimpleNamespace | None = None
        self.sequence = 0
        self.received_at = 0.0
        self.closed = False

    def request_feedback(self) -> None:
        self.bridge.send("feedback", self.name)

    def send_mit(self, pos: float, vel: float, kp: float, kd: float, tau: float) -> None:
        self.bridge.send("mit", self.name, pos, vel, kp, kd, tau)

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
    """MotorBridge with seven Metal motors, which answer feedback requests, enable, disable and MIT commands.

    Motor states are by name, in radians, radians per second and newton-metres. Motors in `silent` don't answer;
    motors in `stuck` answer but ignore enable and disable. `sent` lists every frame as `(kind, motor, *values)`,
    and `queue` holds the replies not polled yet. Like MotorBridge, it reads and writes the values of its stock
    motor model, which `MetalMotorsBus` scales to Metal's.
    """

    def __init__(self, channel: str = "can0") -> None:
        self.channel = channel
        self.motors = {
            name: {"position": 0.0, "velocity": 0.0, "torque": 0.0, "status": 0} for name in METAL_RANGES
        }
        self.silent: set[str] = set()
        self.stuck: set[str] = set()
        self.added: list[tuple[int, int, str]] = []
        self.handles: dict[str, FakeMotor] = {}
        self.queue: list[tuple[str, SimpleNamespace]] = []
        self.sent: list[tuple] = []
        self.holds: list[dict] = []
        self.closed = False

    def add_damiao_motor(self, motor_id: int, feedback_id: int, model: str) -> FakeMotor:
        self.added.append((motor_id, feedback_id, model))
        name = list(METAL_RANGES)[motor_id - 1]
        self.handles[name] = FakeMotor(self, name)
        return self.handles[name]

    def send(self, kind: str, name: str, *values: float) -> None:
        self.sent.append((kind, name, *values))
        if kind in ("enable", "disable") and name not in self.stuck:
            self.motors[name]["status"] = int(kind == "enable")
        if name not in self.silent:
            self.queue.append((name, self.state(name)))

    def state(self, name: str) -> SimpleNamespace:
        """The motor's state frame as MotorBridge decodes it, with the stock model's ranges."""
        motor = self.motors[name]
        motor_id = list(METAL_RANGES).index(name) + 1
        pos, vel, torq = (
            motor[key] * stock / metal
            for key, stock, metal in zip(
                ("position", "velocity", "torque"), STOCK_RANGES, METAL_RANGES[name], strict=True
            )
        )
        return SimpleNamespace(
            can_id=motor_id,
            arbitration_id=motor_id + 0x10,
            status_code=motor["status"],
            pos=pos,
            vel=vel,
            torq=torq,
        )

    def enable_all(self) -> None:
        for name in METAL_RANGES:
            self.send("enable", name)

    def disable_all(self) -> None:
        for name in METAL_RANGES:
            self.send("disable", name)

    def poll_feedback_once(self) -> None:
        while self.queue:
            name, state = self.queue.pop(0)
            handle = self.handles[name]
            handle.state, handle.received_at = state, time.monotonic()
            handle.sequence += 1

    def close(self) -> None:
        self.closed = True

    def kinds(self) -> list[str]:
        return [frame[0] for frame in self.sent]


def fake_bridge(
    arm_or_bus: MetalFollower | mit_bus.MetalMotorsBus, feedback_timeout_s: float | None = None
) -> FakeMotorBridge:
    """Connect an arm's (or a bare) `MetalMotorsBus` to a `FakeMotorBridge`, without the checks of `connect`.

    The commands of each `send_confirmed` are recorded in `holds`.
    """
    bus = arm_or_bus.bus if isinstance(arm_or_bus, MetalFollower) else arm_or_bus
    fake = FakeMotorBridge()
    bus.motorbridge_controller = fake
    bus.motors = {
        name: fake.add_damiao_motor(
            motor_id, motor_id + mit_bus.FEEDBACK_ID_OFFSET, mit_bus.MOTORBRIDGE_MODEL
        )
        for motor_id, name in zip(mit_bus.MOTOR_IDS, mit_bus.MOTOR_NAMES, strict=True)
    }
    if feedback_timeout_s is not None:
        bus.feedback_timeout_s = feedback_timeout_s
    send_confirmed = bus.send_confirmed

    def record(commands: dict, enabled: bool) -> list[str]:
        fake.holds.append(dict(commands))
        return send_confirmed(commands, enabled)

    bus.send_confirmed = record
    return fake
