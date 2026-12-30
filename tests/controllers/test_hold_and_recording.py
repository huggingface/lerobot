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

"""The hold and recording contracts of ``ControlledRobot``, through the code that relies on them.

Rollout holds a robot through ``ThreadSafeRobot``, and recording builds its frames with the dataset
feature helpers. Both are run here as the scripts run them, over a fake driver.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("datasets", reason="lerobot.rollout and lerobot.datasets require the dataset extra")

from lerobot.common.robot_features import (  # noqa: E402
    aggregate_recording_features,
    controlled_action_layouts,
)
from lerobot.controllers import ControlledRobot, Controller  # noqa: E402
from lerobot.processor import make_default_processors  # noqa: E402
from lerobot.robots import check_control_rate  # noqa: E402
from lerobot.rollout.robot_wrapper import ThreadSafeRobot  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STR  # noqa: E402
from lerobot.utils.feature_utils import build_dataset_frame  # noqa: E402
from tests.mocks.mock_low_level_robot import (  # noqa: E402
    ARMS,
    TOKEN,
    FakeClock,
    FakeDriver,
    FakeDriverConfig,
    JoystickController,
    TokenController,
)

pytestmark = pytest.mark.dataset

CAMERA = {"front": (4, 6, 3)}


class HoldingDriver(FakeDriver):
    """A driver with a hold() of its own, as a robot run without a controller may offer."""

    supports_command_hold = True
    supports_position_hold = True
    record_sent_action = True

    def hold(self) -> None:
        self._publish("driver-hold")


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def connected(tmp_path: Path, clock: FakeClock) -> Iterator[Any]:
    robots: list[ControlledRobot] = []

    def _connected(controller: Controller, driver_cls: type[FakeDriver] = FakeDriver) -> ControlledRobot:
        driver = driver_cls(
            FakeDriverConfig(id="fake", calibration_dir=tmp_path), clock=clock, cameras=CAMERA
        )
        robot = ControlledRobot(driver, controller, clock=clock)
        robots.append(robot)
        robot.connect()
        return robot

    yield _connected
    for robot in robots:
        robot.disconnect()


def recording_features(robot: ControlledRobot) -> dict[str, dict]:
    """The dataset features of a recording of `robot`, built the way lerobot-record builds them."""
    teleop_action_processor, _, robot_observation_processor = make_default_processors()
    return aggregate_recording_features(
        teleop_action_processor,
        robot_observation_processor,
        robot.action_features,
        robot.observation_features,
        action_layouts=controlled_action_layouts(robot),
    )


@pytest.mark.parametrize("controller_type", [TokenController, JoystickController])
def test_control_rate_rejects_interpolating_controller_commands(
    tmp_path: Path, controller_type: type[Controller]
) -> None:
    driver = FakeDriver(FakeDriverConfig(id="fake", calibration_dir=tmp_path))
    robot = ControlledRobot(driver, controller_type())

    check_control_rate(robot, 30)
    check_control_rate(driver, 30, multiplier=2)
    with pytest.raises(ValueError, match="interpolation_multiplier=1"):
        check_control_rate(robot, 30, multiplier=2)
    assert not driver.is_connected


class TestHold:
    def test_hold_sends_the_last_token_again_and_the_next_tick_decodes_it(
        self, connected: Any, clock: FakeClock
    ) -> None:
        controller = TokenController()
        robot = connected(controller)
        rollout = ThreadSafeRobot(robot)
        rollout.configure_hold()
        rollout.send_action(TOKEN)
        clock.advance(0.9)

        rollout.hold()
        clock.advance(0.9)  # Past the deadline of the token as first sent: the hold renewed it.

        assert controller.wait_steps() == TOKEN
        assert robot.robot.wait_for("targets")[1] == dict(
            zip(controller.target_joint_names, TOKEN.values(), strict=True)
        )

    def test_hold_before_any_command_sends_the_token_the_controller_echoes(self, connected: Any) -> None:
        controller = TokenController()
        robot = connected(controller)
        rollout = ThreadSafeRobot(robot)
        rollout.configure_hold()
        rollout.get_observation()

        rollout.hold()

        assert controller.wait_steps() == dict.fromkeys(TOKEN, controller.NEUTRAL)

    def test_hold_stops_once_it_is_no_longer_renewed(self, connected: Any, clock: FakeClock) -> None:
        controller = TokenController()
        robot = connected(controller)
        rollout = ThreadSafeRobot(robot)
        rollout.configure_hold()
        rollout.send_action(TOKEN)
        rollout.hold()

        clock.advance(1.1)

        assert controller.wait_steps() == {}

    def test_joystick_controller_has_no_hold(self, connected: Any) -> None:
        """A held joystick velocity keeps the robot walking: rollout must refuse it up front."""
        robot = connected(JoystickController())

        assert not robot.supports_position_hold and not robot.supports_command_hold
        with pytest.raises(ValueError, match="no supported local position-hold contract"):
            ThreadSafeRobot(robot).configure_hold()
        with pytest.raises(NotImplementedError, match="JoystickController does not support"):
            robot.hold()

    def test_the_drivers_own_hold_is_never_used_under_a_controller(self, connected: Any) -> None:
        """It commands the joints the controller drives, so the flags are not forwarded either."""
        controller = TokenController()
        robot = connected(controller, HoldingDriver)
        rollout = ThreadSafeRobot(robot)

        assert not robot.supports_command_hold and not rollout.supports_command_hold
        rollout.configure_hold()
        rollout.send_action(TOKEN)
        rollout.hold()

        assert "driver-hold" not in robot.robot.kinds()
        assert controller.wait_steps() == TOKEN

    def test_hold_flags_follow_the_controller_not_the_driver(self, connected: Any) -> None:
        robot = connected(JoystickController(), HoldingDriver)
        assert (robot.supports_position_hold, robot.supports_command_hold, robot.record_sent_action) == (
            False,
            False,
            False,
        )


class TestRecording:
    def test_token_controller_returns_exactly_the_observation_it_advertises(self, connected: Any) -> None:
        """The token echo replaces the driver's proprioception instead of being added to it."""
        controller = TokenController()
        robot = connected(controller)
        robot.send_action(TOKEN)
        controller.wait_steps()

        observation = robot.get_observation()

        assert set(observation) == set(robot.observation_features) == {*TOKEN, "front"}
        assert {key: observation[key] for key in TOKEN} == TOKEN
        assert observation["front"].shape == CAMERA["front"]

    def test_locomotion_controller_keeps_the_drivers_observation(self, connected: Any) -> None:
        """Teleoperation still needs what the driver reports, the G1's wireless remote included."""
        robot = connected(JoystickController())
        assert robot.get_observation().keys() == robot.robot.get_observation().keys()
        assert robot.observation_features == robot.robot.observation_features

    def test_token_session_records_the_token_as_state_and_as_action(self, connected: Any) -> None:
        controller = TokenController()
        robot = connected(controller)
        features = recording_features(robot)
        sent = robot.send_action(TOKEN)
        controller.wait_steps()

        observation = build_dataset_frame(features, robot.get_observation(), prefix=OBS_STR)
        action = build_dataset_frame(features, sent, prefix=ACTION)

        assert features["observation.state"]["names"] == features[ACTION]["names"] == list(TOKEN)
        np.testing.assert_allclose(observation["observation.state"], list(TOKEN.values()))
        np.testing.assert_allclose(action[ACTION], list(TOKEN.values()))
        assert observation["observation.images.front"].shape == CAMERA["front"]

    def test_locomotion_session_records_the_requested_joystick_and_arm_targets(self, connected: Any) -> None:
        robot = connected(JoystickController())
        features = recording_features(robot)
        requested = {"elbow.q": 0.3, "wrist.q": -0.2, "remote.lx": 0.5, "remote.ly": -0.5}
        robot.send_action(requested)

        assert not robot.record_sent_action  # Recording keeps the action as requested.
        action = build_dataset_frame(features, requested, prefix=ACTION)
        observation = build_dataset_frame(features, robot.get_observation(), prefix=OBS_STR)

        assert features[ACTION]["names"] == [*ARMS, "remote.lx", "remote.ly"]
        np.testing.assert_allclose(action[ACTION], [0.3, -0.2, 0.5, -0.5])
        np.testing.assert_allclose(observation["observation.state"], robot.robot.q)
