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

"""A fake robot and stub controllers for testing ``ControlledRobot`` without hardware.

The driver records every command it would put on the wire, in order, so tests assert on what reaches
the motors rather than on the wrapper's internals.
"""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from lerobot.controllers import Controller, LowLevelState
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.robots import Robot, RobotConfig

# Driver order. The controllers below read and write them in another order on purpose.
JOINTS = ("hip.q", "knee.q", "elbow.q", "wrist.q")
LEGS = ("knee.q", "hip.q")
ARMS = ("elbow.q", "wrist.q")
WAIT_S = 2.0


class FakeClock:
    """A clock that only moves when a test advances it."""

    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@dataclass(kw_only=True)
class FakeDriverConfig(RobotConfig):
    pass


class FakeDriver(Robot):
    """A robot that records each outgoing command as one packet. Four joints unless given others."""

    config_class = FakeDriverConfig
    name = "fake_driver"

    def __init__(
        self,
        config: FakeDriverConfig,
        clock: Callable[[], float] = time.monotonic,
        joints: tuple[str, ...] = JOINTS,
        direct: tuple[str, ...] = ARMS,
        cameras: dict[str, tuple[int, int, int]] | None = None,
    ) -> None:
        super().__init__(config)
        self.config = config
        self.clock = clock
        self.state_joint_names = self.writable_joint_names = joints
        self.direct_joint_names = direct
        self.camera_shapes = cameras or {}
        self.packets: list[tuple[Any, ...]] = []
        # When set, the arrival time of the last state: feedback stopped then, and keeps aging.
        self.feedback_at: float | None = None
        # Called once, on the controller thread, right after the next targets are published.
        self.after_targets: Callable[[], None] | None = None
        self.q = np.arange(len(joints), dtype=np.float32)
        self.connects = 0
        self.disconnects = 0
        self._connected = False
        self._lock = threading.RLock()
        self._published = threading.Condition()

    # Robot

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**dict.fromkeys(self.state_joint_names, float), **self.camera_shapes}

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(self.writable_joint_names, float)

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def connect(self, calibrate: bool = True) -> None:
        self.connects += 1
        self._connected = True

    def disconnect(self) -> None:
        self.disconnects += 1
        if self._connected:
            self.stop()
        self._connected = False

    def get_observation(self) -> RobotObservation:
        """Like the G1, returns telemetry beyond its observation features."""
        return {
            **dict(zip(self.state_joint_names, map(float, self.q), strict=True)),
            **{name: np.zeros(shape, np.uint8) for name, shape in self.camera_shapes.items()},
            "imu.gyro.x": 0.0,
            "wireless_remote": b"\x00",
        }

    def send_action(self, action: RobotAction) -> RobotAction:
        self._publish("direct", dict(action))
        return dict(action)

    # LowLevelControl

    @property
    def control_lock(self) -> threading.RLock:
        return self._lock

    @property
    def passthrough_features(self) -> dict[str, type]:
        return dict.fromkeys(self.direct_joint_names, float)

    def prepare_direct_action(self, action: RobotAction) -> Callable[[], RobotAction]:
        return lambda: self.send_action(action)

    def read_state(self) -> LowLevelState | None:
        return LowLevelState(
            q=self.q.copy(),
            dq=np.zeros(len(self.q), np.float32),
            quat=np.array([1, 0, 0, 0], np.float32),
            ang_vel=np.zeros(3, np.float32),
            gravity=np.array([0, 0, -1], np.float32),
            received_at=self.clock() if self.feedback_at is None else self.feedback_at,
        )

    def write_joint_targets(
        self, targets: dict[str, float], kp: np.ndarray | None = None, kd: np.ndarray | None = None
    ) -> None:
        self._publish("targets", dict(targets))
        if (hook := self.after_targets) is not None:
            self.after_targets = None
            hook()

    def set_gains(self, kp: np.ndarray, kd: np.ndarray) -> None:
        self._publish("gains", kp.copy(), kd.copy())

    def stop(self) -> None:
        self._publish("stop")

    def reset(
        self,
        control_dt: float | None = None,
        default_positions: np.ndarray | None = None,
        *,
        feedback_timeout_s: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._publish("home", None if default_positions is None else default_positions.copy())

    # Test helpers

    def _publish(self, *packet: Any) -> None:
        with self._published:
            self.packets.append(packet)
            self._published.notify_all()

    def kinds(self) -> list[str]:
        return [packet[0] for packet in self.packets]

    def wait_until(self, kind: str) -> None:
        """Block until a packet of `kind` has been published, now or earlier."""
        with self._published:
            assert self._published.wait_for(lambda: kind in self.kinds(), WAIT_S), (
                f"no {kind!r} packet within {WAIT_S} s; published {self.kinds()}"
            )

    def wait_for(self, kind: str, count: int = 1) -> tuple[Any, ...]:
        """Block until `count` more packets of `kind` are published, and return the last one."""
        with self._published:
            target = self.kinds().count(kind) + count
            assert self._published.wait_for(lambda: self.kinds().count(kind) >= target, WAIT_S), (
                f"no {kind!r} packet within {WAIT_S} s; published {self.kinds()}"
            )
            return [packet for packet in self.packets if packet[0] == kind][target - 1]


class StubController(Controller):
    """Records what each step is given.

    While `gate` is clear a step stays inside inference, and `entered` tells when one got there. A
    step raises `failure` once it is set.
    """

    control_dt = 0.001
    state_joint_names = (*LEGS, *ARMS)

    def __init__(self) -> None:
        self.steps: list[tuple[RobotAction, LowLevelState]] = []
        self.resets = 0
        self.gate = threading.Event()
        self.gate.set()
        self.entered = threading.Event()
        self.failure: Exception | None = None
        self._stepped = threading.Condition()

    def reset(self) -> None:
        self.resets += 1

    def run_step(self, action: RobotAction, state: LowLevelState) -> dict[str, float]:
        self.entered.set()
        assert self.gate.wait(WAIT_S), "the test never released the step"
        if self.failure is not None:
            raise self.failure
        with self._stepped:
            self.steps.append((dict(action), state))
            self._stepped.notify_all()
        return self.targets(action, state)

    def targets(self, action: RobotAction, state: LowLevelState) -> dict[str, float]:
        raise NotImplementedError

    def pause(self) -> None:
        """Return once a step is held inside inference, with every earlier one published."""
        self.gate.clear()
        self.entered.clear()
        assert self.entered.wait(WAIT_S), "no step started"

    def wait_steps(self, count: int = 2) -> RobotAction:
        """Block until `count` more steps ran, and return the action of the last one.

        The default of two skips a step that was already under way with an older command.
        """
        with self._stepped:
            target = len(self.steps) + count
            assert self._stepped.wait_for(lambda: len(self.steps) >= target, WAIT_S), "controller stalled"
            return self.steps[target - 1][0]


class JoystickController(StubController):
    """Stand-in for GR00T and Holosoma: drives the legs from a joystick, leaves the arms to the caller."""

    target_joint_names = LEGS
    action_features = {"remote.lx": float, "remote.ly": float}
    allow_passthrough = True

    def targets(self, action: RobotAction, state: LowLevelState) -> dict[str, float]:
        return {"knee.q": float(action.get("remote.lx", 0.0)), "hip.q": float(action.get("remote.ly", 0.0))}


class TokenController(StubController):
    """Stand-in for SONIC: drives every joint from one token it echoes as state, and takes nothing else.

    Without a command it decodes `NEUTRAL`.
    """

    NEUTRAL = 0.01
    target_joint_names = (*LEGS, *ARMS)
    action_features = {f"token.{i}.pos": float for i in range(len(JOINTS))}
    observation_features = dict(action_features)
    requires_complete_action = True
    supports_position_hold = True

    def __init__(self) -> None:
        super().__init__()
        self.token = [self.NEUTRAL] * len(self.action_features)

    def reset(self) -> None:
        super().reset()
        self.token = [self.NEUTRAL] * len(self.action_features)

    def observation_state(self) -> dict[str, float]:
        return dict(zip(self.observation_features, self.token, strict=True))

    def targets(self, action: RobotAction, state: LowLevelState) -> dict[str, float]:
        self.token = [float(action.get(key, self.NEUTRAL)) for key in self.action_features]
        return dict(zip(self.target_joint_names, self.token, strict=True))


TOKEN = {f"token.{i}.pos": 0.1 * (i + 1) for i in range(len(JOINTS))}
