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

"""Tests of ``ControlledRobot`` against a fake driver.

The driver records every command it would put on the wire, in order, so the tests assert on what
reaches the motors rather than on the wrapper's internals. No hardware, SDK or checkpoint is used.
"""

import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lerobot.controllers import ControlledRobot, Controller, LowLevelControl, LowLevelState
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.robots import Robot, RobotConfig

# Driver order. The controllers below read and write them in another order on purpose.
JOINTS = ("hip.q", "knee.q", "elbow.q", "wrist.q")
LEGS = ("knee.q", "hip.q")
ARMS = ("elbow.q", "wrist.q")
WAIT_S = 2.0


@dataclass(kw_only=True)
class FakeDriverConfig(RobotConfig):
    pass


class FakeDriver(Robot):
    """A four-joint robot that records each outgoing command as one packet."""

    config_class = FakeDriverConfig
    name = "fake_driver"

    def __init__(self, config: FakeDriverConfig) -> None:
        super().__init__(config)
        self.config = config
        self.packets: list[tuple[Any, ...]] = []
        self.q = np.arange(len(JOINTS), dtype=np.float32)
        self._connected = False
        self._lock = threading.RLock()
        self._published = threading.Condition()

    # Robot

    @property
    def observation_features(self) -> dict[str, type]:
        return dict.fromkeys(JOINTS, float)

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(JOINTS, float)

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
        self._connected = True

    def disconnect(self) -> None:
        if self._connected:
            self.stop()
        self._connected = False

    def get_observation(self) -> RobotObservation:
        return dict(zip(JOINTS, map(float, self.q), strict=True))

    def send_action(self, action: RobotAction) -> RobotAction:
        self._publish("direct", dict(action))
        return dict(action)

    # LowLevelControl

    state_joint_names = JOINTS
    writable_joint_names = JOINTS

    @property
    def control_lock(self) -> threading.RLock:
        return self._lock

    @property
    def passthrough_features(self) -> dict[str, type]:
        return dict.fromkeys(ARMS, float)

    def read_state(self) -> LowLevelState | None:
        return LowLevelState(
            q=self.q.copy(),
            dq=np.zeros(len(JOINTS), np.float32),
            quat=np.array([1, 0, 0, 0], np.float32),
            ang_vel=np.zeros(3, np.float32),
            gravity=np.array([0, 0, -1], np.float32),
        )

    def write_joint_targets(
        self, targets: dict[str, float], kp: np.ndarray | None = None, kd: np.ndarray | None = None
    ) -> None:
        self._publish("targets", dict(targets))

    def set_gains(self, kp: np.ndarray, kd: np.ndarray) -> None:
        self._publish("gains", kp.copy(), kd.copy())

    def stop(self) -> None:
        self._publish("stop")

    def reset(self, control_dt: float | None = None, default_positions: np.ndarray | None = None) -> None:
        self._publish("home", None if default_positions is None else default_positions.copy())

    # Test helpers

    def _publish(self, *packet: Any) -> None:
        with self._published:
            self.packets.append(packet)
            self._published.notify_all()

    def kinds(self) -> list[str]:
        return [packet[0] for packet in self.packets]

    def wait_for(self, kind: str, count: int = 1) -> tuple[Any, ...]:
        """Block until `count` more packets of `kind` are published, and return the last one."""
        with self._published:
            target = self.kinds().count(kind) + count
            assert self._published.wait_for(lambda: self.kinds().count(kind) >= target, WAIT_S), (
                f"no {kind!r} packet within {WAIT_S} s; published {self.kinds()}"
            )
            return [packet for packet in self.packets if packet[0] == kind][target - 1]


class StubController(Controller):
    """Records what each step is given. `gate` holds a step inside inference while it is clear."""

    control_dt = 0.001
    state_joint_names = (*LEGS, *ARMS)

    def __init__(self) -> None:
        self.steps: list[tuple[RobotAction, LowLevelState]] = []
        self.resets = 0
        self.gate = threading.Event()
        self.gate.set()
        self.entered = threading.Event()
        self._stepped = threading.Condition()

    def reset(self) -> None:
        self.resets += 1

    def run_step(self, action: RobotAction, state: LowLevelState) -> dict[str, float]:
        self.entered.set()
        assert self.gate.wait(WAIT_S), "the test never released the step"
        with self._stepped:
            self.steps.append((dict(action), state))
            self._stepped.notify_all()
        return self.targets(action, state)

    def targets(self, action: RobotAction, state: LowLevelState) -> dict[str, float]:
        raise NotImplementedError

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
    """Stand-in for SONIC: drives every joint from one token, and takes nothing else."""

    target_joint_names = (*LEGS, *ARMS)
    action_features = {f"token.{i}.pos": float for i in range(len(JOINTS))}

    def targets(self, action: RobotAction, state: LowLevelState) -> dict[str, float]:
        token = [float(action.get(key, 0.0)) for key in self.action_features]
        return dict(zip(self.target_joint_names, token, strict=True))


TOKEN = {f"token.{i}.pos": 0.1 * (i + 1) for i in range(len(JOINTS))}


@pytest.fixture
def driver(tmp_path: Path) -> FakeDriver:
    return FakeDriver(FakeDriverConfig(id="fake", calibration_dir=tmp_path))


@pytest.fixture
def connected(driver: FakeDriver) -> Iterator[Any]:
    """Build a connected ControlledRobot around `driver`, and disconnect it after the test."""
    robots: list[ControlledRobot] = []

    def _connected(controller: Controller) -> ControlledRobot:
        robot = ControlledRobot(driver, controller)
        robots.append(robot)
        robot.connect()
        return robot

    yield _connected
    for robot in robots:
        robot.disconnect()


def test_fake_driver_exposes_low_level_control(driver: FakeDriver) -> None:
    assert isinstance(driver, LowLevelControl)


class TestJointOwnership:
    def test_locomotion_action_features_are_its_commands_and_the_direct_joints(
        self, driver: FakeDriver
    ) -> None:
        robot = ControlledRobot(driver, JoystickController())
        assert set(robot.action_features) == {"remote.lx", "remote.ly", *ARMS}

    def test_whole_body_action_features_are_its_commands_only(self, driver: FakeDriver) -> None:
        robot = ControlledRobot(driver, TokenController())
        assert set(robot.action_features) == set(TOKEN)

    def test_a_joint_the_controller_targets_is_never_direct(self, driver: FakeDriver) -> None:
        class ElbowController(JoystickController):
            target_joint_names = (*LEGS, "elbow.q")

        robot = ControlledRobot(driver, ElbowController())
        assert set(robot.action_features) == {"remote.lx", "remote.ly", "wrist.q"}

    def test_commands_reach_the_controller_and_direct_joints_reach_the_driver(self, connected: Any) -> None:
        controller = JoystickController()
        robot = connected(controller)
        driver = robot.robot

        sent = robot.send_action({"remote.lx": 0.5, "elbow.q": 0.3})

        assert sent == {"remote.lx": 0.5, "elbow.q": 0.3}
        assert ("direct", {"elbow.q": 0.3}) in driver.packets
        assert controller.wait_steps() == {"remote.lx": 0.5}
        assert driver.wait_for("targets") == ("targets", {"knee.q": 0.5, "hip.q": 0.0})

    def test_whole_body_controller_rejects_a_direct_joint_target(self, connected: Any) -> None:
        """SONIC's action space is its token: an elbow target must not reach the motors."""
        controller = TokenController()
        robot = connected(controller)
        driver = robot.robot
        robot.send_action(TOKEN)
        controller.wait_steps()

        with pytest.raises(ValueError, match=r"does not accept \['elbow\.q'\]"):
            robot.send_action({"elbow.q": 0.3})

        assert "direct" not in driver.kinds()

    @pytest.mark.parametrize("bad_key", ["hip.q", "token.0.pos", "typo"])
    def test_one_invalid_key_rejects_the_whole_update(self, connected: Any, bad_key: str) -> None:
        """The valid part of a rejected update reaches neither the controller nor the driver."""
        controller = JoystickController()
        robot = connected(controller)
        driver = robot.robot
        robot.send_action({"remote.lx": 0.25, "elbow.q": 0.1})
        controller.wait_steps()
        direct_before = driver.kinds().count("direct")

        with pytest.raises(ValueError, match="does not accept"):
            robot.send_action({"remote.lx": 0.9, "elbow.q": 0.7, bad_key: 1.0})

        assert controller.wait_steps() == {"remote.lx": 0.25}
        assert driver.kinds().count("direct") == direct_before
        assert driver.wait_for("targets")[1]["knee.q"] == 0.25

    def test_joystick_axes_update_independently(self, connected: Any) -> None:
        """A teleoperator may send one axis at a time: the other keeps its last value."""
        controller = JoystickController()
        robot = connected(controller)

        robot.send_action({"remote.lx": 0.5, "remote.ly": -0.5})
        robot.send_action({"remote.lx": 0.25})

        assert controller.wait_steps() == {"remote.lx": 0.25, "remote.ly": -0.5}
        assert robot.robot.wait_for("targets") == ("targets", {"knee.q": 0.25, "hip.q": -0.5})

    def test_none_values_leave_the_last_command_in_place(self, connected: Any) -> None:
        """A teleoperator with no reading for a key sends None: it is not a command."""
        controller = JoystickController()
        robot = connected(controller)

        robot.send_action({"remote.lx": 0.5})
        sent = robot.send_action({"remote.lx": None, "remote.ly": 0.1, "elbow.q": None})

        assert sent == {"remote.ly": 0.1}
        assert controller.wait_steps() == {"remote.lx": 0.5, "remote.ly": 0.1}
        assert "direct" not in robot.robot.kinds()
