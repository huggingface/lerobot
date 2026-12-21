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

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from lerobot.controllers import ControlledRobot, Controller, LowLevelControl
from tests.mocks.mock_low_level_robot import (
    ARMS,
    LEGS,
    TOKEN,
    FakeDriver,
    FakeDriverConfig,
    JoystickController,
    TokenController,
)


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


class TestFreshSession:
    def test_session_starts_without_a_command(self, connected: Any) -> None:
        controller = JoystickController()
        robot = connected(controller)

        assert controller.wait_steps() == {}
        assert robot.robot.wait_for("targets") == ("targets", {"knee.q": 0.0, "hip.q": 0.0})

    def test_every_connect_resets_the_controller(self, connected: Any) -> None:
        """Also for a controller without a home pose, whose history would otherwise survive."""
        controller = JoystickController()
        robot = connected(controller)
        assert controller.resets == 1

        robot.disconnect()
        robot.connect()

        assert controller.resets == 2

    def test_reconnect_does_not_replay_the_walking_command(self, connected: Any) -> None:
        controller = JoystickController()
        robot = connected(controller)
        driver = robot.robot
        robot.send_action({"remote.lx": 0.5})
        assert driver.wait_for("targets")[1]["knee.q"] == 0.5

        robot.disconnect()
        published = len(driver.packets)
        robot.connect()
        controller.wait_steps()

        assert all(
            packet == ("targets", {"knee.q": 0.0, "hip.q": 0.0}) for packet in driver.packets[published:]
        )

    def test_reset_does_not_replay_the_last_command(self, connected: Any) -> None:
        controller = TokenController()
        robot = connected(controller)
        driver = robot.robot
        robot.send_action(TOKEN)
        controller.wait_steps()

        robot.reset()
        controller.wait_steps()

        after_homing = driver.packets[len(driver.packets) - 1 - driver.kinds()[::-1].index("home") :]
        assert after_homing[0][0] == "home"
        neutral = dict.fromkeys(controller.target_joint_names, 0.0)
        assert after_homing[1:] and all(packet == ("targets", neutral) for packet in after_homing[1:])
        assert controller.resets == 2

    def test_partial_whole_command_is_rejected_and_the_last_one_kept(self, connected: Any) -> None:
        controller = TokenController()
        robot = connected(controller)
        robot.send_action(TOKEN)
        partial = dict.fromkeys(list(TOKEN)[:-1], 9.0)

        with pytest.raises(ValueError, match="4 command values together.*holds 3"):
            robot.send_action(partial)

        assert controller.wait_steps() == TOKEN
