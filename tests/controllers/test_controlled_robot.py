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

import math
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from lerobot.controllers import (
    ControlledRobot,
    Controller,
    LowLevelControl,
    LowLevelState,
    PreparedStep,
    require_controlled,
)
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.utils.errors import DeviceNotConnectedError
from tests.mocks.mock_low_level_robot import (
    ARMS,
    LEGS,
    TOKEN,
    WAIT_S,
    FakeClock,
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


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def clocked(tmp_path: Path, clock: FakeClock) -> Iterator[Any]:
    """Like `connected`, with the driver and the wrapper both reading the fake `clock`."""
    robots: list[ControlledRobot] = []

    def _connected(controller: Controller) -> ControlledRobot:
        driver = FakeDriver(FakeDriverConfig(id="fake", calibration_dir=tmp_path), clock=clock)
        robot = ControlledRobot(driver, controller, clock=clock)
        robots.append(robot)
        robot.connect()
        return robot

    yield _connected
    for robot in robots:
        robot.disconnect()


def wait_for_controller_threads_to_exit() -> None:
    names = {"fake_driver-controller", "fake_driver-watchdog"}
    deadline = time.monotonic() + WAIT_S
    while any(thread.name in names for thread in threading.enumerate()):
        assert time.monotonic() < deadline, "controller or watchdog thread never returned"
        time.sleep(0.001)


NEUTRAL_LEGS = ("targets", {"knee.q": 0.0, "hip.q": 0.0})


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
        neutral = dict.fromkeys(controller.target_joint_names, controller.NEUTRAL)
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

    def test_action_during_homing_is_rejected_immediately(
        self, connected: Callable[[Controller], ControlledRobot], driver: FakeDriver
    ) -> None:
        controller = JoystickController()
        robot = connected(controller)
        action = {"remote.ly": 0.75, "elbow.q": 0.9}

        def home(**kwargs: Any) -> None:
            with pytest.raises(RuntimeError, match="Reset in progress"):
                pool.submit(robot.send_action, action).result(timeout=WAIT_S)
            with pytest.raises(RuntimeError, match="Reset in progress"):
                robot.send_action(action)  # A driver callback can reenter the control lock.

        with ThreadPoolExecutor(max_workers=1) as pool, patch.object(driver, "reset", side_effect=home):
            robot.reset()

        assert "direct" not in driver.kinds()
        assert controller.wait_steps() == {}
        fresh = {"remote.ly": 0.25, "elbow.q": 0.4}
        assert robot.send_action(fresh) == fresh
        assert ("direct", {"elbow.q": 0.4}) in driver.packets
        assert controller.wait_steps() == {"remote.ly": 0.25}

    @pytest.mark.parametrize("event", ["reset", "reconnect", "driver-loss"])
    def test_action_waiting_for_the_lock_cannot_cross_a_restart_or_driver_loss(
        self, connected: Callable[[Controller], ControlledRobot], driver: FakeDriver, event: str
    ) -> None:
        controller = JoystickController()
        robot = connected(controller)
        sender = threading.current_thread()
        lock = driver.control_lock

        def interrupt() -> None:
            if event == "reconnect":
                robot.disconnect()
                robot.connect()
            elif event == "reset":
                robot.reset()
            else:
                with patch.object(driver, "_connected", False):
                    assert not robot.is_connected

        def control_lock(current: FakeDriver) -> threading.RLock:
            # Finish the interruption before this sender acquires the lock.
            if current is driver and threading.current_thread() is sender:
                pool.submit(interrupt).result(timeout=WAIT_S)
            return lock

        with (
            ThreadPoolExecutor(max_workers=1) as pool,
            patch.object(FakeDriver, "control_lock", property(control_lock)),
            pytest.raises(RuntimeError, match="Send a new action"),
        ):
            robot.send_action({"remote.ly": 0.75, "elbow.q": 0.9})

        assert "direct" not in driver.kinds()
        assert controller.wait_steps() == {}


class TestShutdown:
    def test_stop_is_the_last_packet_when_inference_outlives_disconnect(self, driver: FakeDriver) -> None:
        """Inference stalls, an arm command is queued, the robot disconnects, then inference returns."""
        controller = JoystickController()
        robot = ControlledRobot(driver, controller, step_timeout_s=0.05)
        robot.connect()
        robot.send_action({"remote.lx": 0.5})
        driver.wait_for("targets")
        controller.pause()

        robot.send_action({"elbow.q": 0.3})  # Not held off by the stalled step.
        with pytest.raises(TimeoutError, match="did not stop within 0.05 s"):
            robot.disconnect()
        published = list(driver.packets)
        controller.gate.set()
        wait_for_controller_threads_to_exit()

        assert published[-2:] == [("direct", {"elbow.q": 0.3}), ("stop",)]
        assert driver.packets == published, "the stalled step published after the stop"

    def test_stop_is_the_last_packet_when_disconnect_waits_for_inference(self, connected: Any) -> None:
        controller = JoystickController()
        robot = connected(controller)
        driver = robot.robot
        robot.send_action({"remote.lx": 0.5})
        driver.wait_for("targets")
        controller.pause()
        targets_before = driver.kinds().count("targets")

        threading.Timer(0.05, controller.gate.set).start()
        robot.disconnect()

        assert driver.packets[-1] == ("stop",)
        assert driver.kinds().count("targets") == targets_before
        wait_for_controller_threads_to_exit()

    def test_reconnect_is_refused_while_the_old_thread_is_inside_a_step(self, driver: FakeDriver) -> None:
        controller = JoystickController()
        robot = ControlledRobot(driver, controller, step_timeout_s=0.05)
        robot.connect()
        controller.pause()
        with pytest.raises(TimeoutError):
            robot.disconnect()

        with pytest.raises(RuntimeError, match="still inside a step"):
            robot.connect()
        assert driver.packets[-1] == ("stop",)

        controller.gate.set()
        wait_for_controller_threads_to_exit()
        robot.connect()
        assert driver.wait_for("targets") == NEUTRAL_LEGS
        robot.disconnect()

    def test_commands_after_disconnect_are_refused(self, connected: Any) -> None:
        robot = connected(JoystickController())
        driver = robot.robot
        robot.disconnect()
        published = list(driver.packets)

        with pytest.raises(DeviceNotConnectedError):
            robot.send_action({"elbow.q": 0.3})
        with pytest.raises(DeviceNotConnectedError):
            robot.reset()

        assert driver.packets == published

    def test_step_in_flight_is_dropped_by_reset(self, connected: Any) -> None:
        controller = JoystickController()
        robot = connected(controller)
        driver = robot.robot
        robot.send_action({"remote.lx": 0.5})
        driver.wait_for("targets")
        controller.pause()

        threading.Timer(0.05, controller.gate.set).start()
        robot.reset()  # Waits for the step, which must not publish its walking target afterwards.
        controller.wait_steps()

        after_homing = driver.packets[driver.kinds().index("home") :]
        assert after_homing[1:] and all(packet == NEUTRAL_LEGS for packet in after_homing[1:])

    def test_reset_fails_the_session_when_the_step_never_returns(self, driver: FakeDriver) -> None:
        controller = JoystickController()
        robot = ControlledRobot(driver, controller, step_timeout_s=0.05)
        robot.connect()
        controller.pause()

        with pytest.raises(RuntimeError, match="Controller stopped") as err:
            robot.reset()

        assert isinstance(err.value.__cause__, TimeoutError)
        assert driver.packets[-1] == ("stop",)
        assert "home" not in driver.kinds()
        controller.gate.set()
        wait_for_controller_threads_to_exit()
        assert driver.packets[-1] == ("stop",)
        robot.disconnect()


class TestControllerFailure:
    def test_failure_stops_the_robot_and_refuses_every_later_command(self, connected: Any) -> None:
        controller = JoystickController()
        robot = connected(controller)
        driver = robot.robot
        controller.failure = ValueError("inference failed")
        driver.wait_until("stop")
        published = list(driver.packets)

        calls = (
            robot.get_observation,
            robot.reset,
            robot.connect,
            lambda: robot.send_action({"elbow.q": 0.3}),
        )
        for call in calls:
            with pytest.raises(RuntimeError, match="Controller stopped") as err:
                call()
            assert err.value.__cause__ is controller.failure

        assert driver.packets == published
        assert published[-1] == ("stop",)

    @pytest.mark.parametrize("bad", ["short-feedback", "undeclared-target"])
    def test_bad_step_stops_the_robot_before_any_target_is_written(
        self, driver: FakeDriver, connected: Any, bad: str
    ) -> None:
        controller = JoystickController()
        if bad == "short-feedback":
            driver.q = driver.q[:-1]
        else:
            controller.targets = lambda action, state: {"elbow.q": 0.1}  # type: ignore[method-assign]
        robot = connected(controller)
        driver.wait_until("stop")

        with pytest.raises(RuntimeError, match="Controller stopped") as err:
            robot.get_observation()
        assert isinstance(err.value.__cause__, ValueError)
        assert "targets" not in driver.kinds()

    def test_failed_stop_does_not_hide_the_failure(self, connected: Any, monkeypatch: Any) -> None:
        controller = JoystickController()
        robot = connected(controller)
        stop_attempted = threading.Event()

        def failing_stop() -> None:
            stop_attempted.set()
            raise OSError("transport unavailable")

        monkeypatch.setattr(robot.robot, "stop", failing_stop)
        controller.failure = ValueError("inference failed")
        assert stop_attempted.wait(WAIT_S)
        wait_for_controller_threads_to_exit()

        with pytest.raises(RuntimeError, match="Controller stopped") as err:
            robot.send_action({"elbow.q": 0.3})
        assert err.value.__cause__ is controller.failure
        assert "direct" not in robot.robot.kinds()

    def test_failed_direct_write_discards_the_pending_step(
        self, connected: Callable[[Controller], ControlledRobot], driver: FakeDriver
    ) -> None:
        controller = JoystickController()
        controller.gate.clear()
        robot = connected(controller)
        try:
            assert controller.entered.wait(WAIT_S)
            with (
                patch.object(driver, "send_action", side_effect=OSError("write failed")),
                pytest.raises(OSError, match="write failed") as error,
            ):
                robot.send_action({"elbow.q": 0.3})
        finally:
            controller.gate.set()

        wait_for_controller_threads_to_exit()
        assert driver.kinds() == ["stop"]
        with pytest.raises(RuntimeError, match="Controller stopped") as later:
            robot.send_action({"remote.ly": 0.1})
        assert later.value.__cause__ is error.value

    @pytest.mark.parametrize(
        ("component", "failure"),
        [("driver", OSError), ("driver", KeyboardInterrupt), ("controller", ValueError)],
    )
    def test_failed_reset_stops_the_session(
        self,
        connected: Callable[[Controller], ControlledRobot],
        driver: FakeDriver,
        component: str,
        failure: type[BaseException],
    ) -> None:
        controller = JoystickController()
        robot = connected(controller)
        robot.send_action({"remote.ly": 0.75})
        controller.wait_steps()
        target = driver if component == "driver" else controller
        with patch.object(target, "reset", side_effect=failure), pytest.raises(failure) as error:
            robot.reset()

        wait_for_controller_threads_to_exit()
        assert driver.kinds()[-1] == "stop"
        with pytest.raises(RuntimeError, match="Controller stopped") as later:
            robot.get_observation()
        assert later.value.__cause__ is error.value

        robot.disconnect()
        robot.connect()
        robot.send_action({"remote.ly": 0.25})
        assert controller.wait_steps() == {"remote.ly": 0.25}

    def test_session_after_a_failure_starts_clean(self, connected: Any) -> None:
        controller = JoystickController()
        robot = connected(controller)
        driver = robot.robot
        robot.send_action({"remote.lx": 0.5})
        controller.failure = ValueError("inference failed")
        driver.wait_until("stop")

        robot.disconnect()
        controller.failure = None
        published = len(driver.packets)
        robot.connect()
        controller.wait_steps()

        assert all(packet == NEUTRAL_LEGS for packet in driver.packets[published:])

    def test_failure_of_a_step_that_outlived_its_session_changes_nothing(self, driver: FakeDriver) -> None:
        controller = JoystickController()
        robot = ControlledRobot(driver, controller, step_timeout_s=0.05)
        robot.connect()
        controller.pause()
        with pytest.raises(TimeoutError):
            robot.disconnect()
        published = list(driver.packets)

        controller.failure = ValueError("too late to matter")
        controller.gate.set()
        wait_for_controller_threads_to_exit()

        assert driver.packets == published
        controller.failure = None
        robot.connect()  # The late failure is not held against the next session.
        robot.disconnect()


class TestValidation:
    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, "fast", [1.0, 2.0]])
    @pytest.mark.parametrize("key", ["remote.lx", "elbow.q"])
    def test_value_that_is_not_a_finite_number_rejects_the_whole_update(
        self, connected: Any, key: str, bad: Any
    ) -> None:
        controller = JoystickController()
        robot = connected(controller)
        driver = robot.robot
        robot.send_action({"remote.lx": 0.25})
        controller.wait_steps()

        with pytest.raises(ValueError, match="not finite numbers"):
            robot.send_action({"remote.lx": 0.9, "remote.ly": 0.9, "wrist.q": 0.4, key: bad})

        assert controller.wait_steps() == {"remote.lx": 0.25}
        assert "direct" not in driver.kinds()

    def test_rejected_update_leaves_the_command_and_its_deadline_unchanged(
        self, clocked: Any, clock: FakeClock
    ) -> None:
        controller = JoystickController()
        robot = clocked(controller)
        robot.send_action({"remote.lx": 0.5})  # In force until 1.0 s from now.
        clock.advance(0.9)

        for rejected in (
            {"remote.lx": math.nan},
            {"remote.lx": 0.9, "typo": 1.0},
            {"remote.lx": 0.9, "hip.q": 0.0},
        ):
            with pytest.raises(ValueError):
                robot.send_action(rejected)
        assert controller.wait_steps() == {"remote.lx": 0.5}

        clock.advance(0.2)  # Past the original deadline, well within one a rejected update would have set.
        assert controller.wait_steps() == {}

    @pytest.mark.parametrize("bad", [math.nan, math.inf])
    def test_nonfinite_target_stops_the_robot_before_it_is_written(self, connected: Any, bad: float) -> None:
        controller = JoystickController()
        controller.targets = lambda action, state: {"knee.q": bad, "hip.q": 0.0}  # type: ignore[method-assign]
        robot = connected(controller)
        driver = robot.robot
        driver.wait_until("stop")

        with pytest.raises(RuntimeError, match="Controller stopped") as err:
            robot.send_action({"remote.lx": 0.1})
        assert "nonfinite targets for ['knee.q']" in str(err.value.__cause__)
        assert driver.kinds() == ["stop"]

    def test_missing_target_stops_the_robot_before_anything_is_written(self, connected: Any) -> None:
        """A step is published whole: half the legs is not a command."""
        controller = JoystickController()
        controller.targets = lambda action, state: {"knee.q": 0.1}  # type: ignore[method-assign]
        robot = connected(controller)
        driver = robot.robot
        driver.wait_until("stop")

        with pytest.raises(RuntimeError, match="Controller stopped") as err:
            robot.get_observation()
        assert "no target for ['hip.q']" in str(err.value.__cause__)
        assert driver.kinds() == ["stop"]


class TestCommandTimeout:
    def test_command_that_expires_during_preparation_is_discarded(
        self, clocked: Callable[[Controller], ControlledRobot], clock: FakeClock
    ) -> None:
        controller = JoystickController()
        controller.feedback_timeout_s = 5.0
        robot = clocked(controller)
        driver = robot.robot
        prepare = driver.prepare_direct_action

        def slow_prepare(action: dict[str, float]) -> Callable[[], dict[str, float]]:
            clock.advance(controller.command_timeout_s)
            return prepare(action)

        with (
            patch.object(driver, "prepare_direct_action", side_effect=slow_prepare),
            pytest.raises(TimeoutError, match="expired"),
        ):
            robot.send_action({"remote.ly": 0.75, "elbow.q": 0.4})

        assert "direct" not in driver.kinds()
        assert controller.wait_steps() == {}
        assert robot.send_action({"elbow.q": 0.2}) == {"elbow.q": 0.2}

    def test_command_not_sent_again_falls_back_to_neutral(self, clocked: Any, clock: FakeClock) -> None:
        controller = JoystickController()
        robot = clocked(controller)
        driver = robot.robot
        robot.send_action({"remote.lx": 0.5})
        clock.advance(0.9)
        assert controller.wait_steps() == {"remote.lx": 0.5}

        clock.advance(0.2)

        assert controller.wait_steps() == {}
        assert driver.wait_for("targets") == NEUTRAL_LEGS

    def test_sending_the_command_again_keeps_it_in_force(self, clocked: Any, clock: FakeClock) -> None:
        controller = JoystickController()
        robot = clocked(controller)
        robot.send_action({"remote.lx": 0.5})
        clock.advance(0.6)
        robot.send_action({"remote.lx": 0.5})
        clock.advance(0.6)

        assert controller.wait_steps() == {"remote.lx": 0.5}

    def test_arm_update_never_extends_a_walking_command(self, clocked: Any, clock: FakeClock) -> None:
        controller = JoystickController()
        robot = clocked(controller)
        driver = robot.robot
        robot.send_action({"remote.lx": 0.5})
        clock.advance(0.6)
        robot.send_action({"elbow.q": 0.3})
        clock.advance(0.6)

        assert controller.wait_steps() == {}
        assert driver.wait_for("targets") == NEUTRAL_LEGS

    def test_each_axis_ages_on_its_own(self, clocked: Any, clock: FakeClock) -> None:
        """An axis that keeps arriving does not keep a stale one alive."""
        controller = JoystickController()
        robot = clocked(controller)
        robot.send_action({"remote.lx": 0.5})
        clock.advance(0.6)
        robot.send_action({"remote.ly": -0.5})
        clock.advance(0.6)

        assert controller.wait_steps() == {"remote.ly": -0.5}

    @staticmethod
    def _send_after_waiting(
        robot: ControlledRobot, clock: FakeClock, seconds: float, action: dict[str, float]
    ) -> None:
        """Send `action`, with `seconds` passing between the call and its acquiring the control lock."""
        sender = threading.current_thread()
        lock = robot.robot.control_lock

        def control_lock(_: FakeDriver) -> threading.RLock:
            if threading.current_thread() is sender:
                clock.advance(seconds)
            return lock

        with patch.object(FakeDriver, "control_lock", property(control_lock)):
            robot.send_action(action)

    @pytest.mark.parametrize(
        "action",
        [{"remote.lx": 0.9}, {"elbow.q": 0.9}, {"remote.lx": 0.9, "elbow.q": 0.9}],
        ids=["command", "direct", "mixed"],
    )
    def test_expired_action_is_rejected_before_dispatch(
        self, clocked: Callable[[Controller], ControlledRobot], clock: FakeClock, action: dict[str, float]
    ) -> None:
        controller = JoystickController()
        controller.feedback_timeout_s = 5.0  # Only the action ages out here.
        robot = clocked(controller)
        driver = robot.robot

        with pytest.raises(TimeoutError, match="Action expired"):
            self._send_after_waiting(robot, clock, 1.0, action)

        assert "direct" not in driver.kinds()
        assert controller.wait_steps() == {}
        fresh = {"remote.lx": 0.25, "elbow.q": 0.4}
        assert robot.send_action(fresh) == fresh
        assert controller.wait_steps() == {"remote.lx": 0.25}
        assert "stop" not in driver.kinds()

    def test_action_expiring_during_validation_is_rejected(
        self, clocked: Callable[[Controller], ControlledRobot], clock: FakeClock
    ) -> None:
        controller = JoystickController()
        controller.feedback_timeout_s = 5.0
        robot = clocked(controller)

        class SlowScalar(float):
            def __float__(self) -> float:
                clock.advance(controller.command_timeout_s)
                return super().__float__()

        with pytest.raises(TimeoutError, match="Action expired"):
            robot.send_action({"remote.lx": SlowScalar(0.9)})
        assert controller.wait_steps() == {}
        assert robot.send_action({"remote.lx": 0.3}) == {"remote.lx": 0.3}

    def test_lock_wait_does_not_extend_axis_deadlines(
        self, clocked: Callable[[Controller], ControlledRobot], clock: FakeClock
    ) -> None:
        controller = JoystickController()
        controller.feedback_timeout_s = 5.0
        robot = clocked(controller)
        robot.send_action({"remote.lx": 0.5})
        clock.advance(0.5)
        self._send_after_waiting(robot, clock, 0.25, {"remote.ly": -0.5})
        assert controller.wait_steps() == {"remote.lx": 0.5, "remote.ly": -0.5}

        clock.advance(0.25)  # Exactly 1.0 s after the first call.
        assert controller.wait_steps() == {"remote.ly": -0.5}

        clock.advance(0.5)  # Exactly 1.0 s after the second call, 0.75 s after it got the lock.
        assert controller.wait_steps() == {}

    def test_whole_command_ages_as_one(self, clocked: Any, clock: FakeClock) -> None:
        controller = TokenController()
        robot = clocked(controller)
        robot.send_action(TOKEN)
        clock.advance(0.9)
        assert controller.wait_steps() == TOKEN

        clock.advance(0.2)

        assert controller.wait_steps() == {}

    @pytest.mark.parametrize("elapsed_s", [1.0, 1.5], ids=["at-deadline", "past-deadline"])
    def test_step_whose_command_ran_out_while_it_computed_is_not_published(
        self, clocked: Callable[[Controller], ControlledRobot], clock: FakeClock, elapsed_s: float
    ) -> None:
        """Check command expiry while feedback is still fresh."""
        controller = JoystickController()
        controller.feedback_timeout_s = 5.0
        robot = clocked(controller)
        driver = robot.robot
        robot.send_action({"remote.lx": 0.5})
        driver.wait_for("targets")
        controller.pause()
        published = len(driver.packets)

        clock.advance(elapsed_s)
        controller.gate.set()
        controller.wait_steps()

        assert all(packet == NEUTRAL_LEGS for packet in driver.packets[published:])

    def test_timeout_is_the_controllers(self, clocked: Any, clock: FakeClock) -> None:
        controller = JoystickController()
        controller.command_timeout_s = 5.0
        robot = clocked(controller)
        robot.send_action({"remote.lx": 0.5})
        clock.advance(4.0)
        assert controller.wait_steps() == {"remote.lx": 0.5}

        clock.advance(1.5)
        assert controller.wait_steps() == {}

    @pytest.mark.parametrize("field", ["command_timeout_s", "feedback_timeout_s"])
    @pytest.mark.parametrize("value", [0.0, float("inf"), float("nan")])
    def test_timeouts_must_be_positive_and_finite(self, driver: FakeDriver, field: str, value: float) -> None:
        controller = JoystickController()
        setattr(controller, field, value)
        with pytest.raises(ValueError, match="must be positive"):
            ControlledRobot(driver, controller)


class TestFeedbackTimeout:
    @pytest.mark.parametrize("timestamp", [float("nan"), float("inf"), 101.0])
    def test_invalid_motor_timestamp_ends_session(self, clocked: Any, timestamp: float) -> None:
        robot = clocked(JoystickController())
        driver = robot.robot
        with driver.control_lock:
            driver.feedback_at = timestamp
            with pytest.raises(TimeoutError, match="feedback"):
                robot.send_action({"elbow.q": 0.3})
        assert driver.packets[-1] == ("stop",)
        assert "direct" not in driver.kinds()

    def test_lost_feedback_stops_the_robot(self, clocked: Any, clock: FakeClock) -> None:
        controller = JoystickController()
        ages: list[float] = []

        def targets(action: Any, state: Any) -> dict[str, float]:
            ages.append(clock.now - state.received_at)
            return NEUTRAL_LEGS[1]

        controller.targets = targets  # type: ignore[method-assign]
        robot = clocked(controller)
        driver = robot.robot
        driver.wait_for("targets")
        driver.feedback_at = clock.now  # The robot goes silent.

        clock.advance(0.4)
        driver.wait_for("targets", count=2)  # Within the tolerance: still controlling.
        assert "stop" not in driver.kinds()

        # Between two steps, so the next one starts on a state that is already too old.
        driver.after_targets = lambda: clock.advance(0.2)
        driver.wait_until("stop")
        wait_for_controller_threads_to_exit()

        assert driver.packets[-1] == ("stop",)
        assert max(ages) <= controller.feedback_timeout_s, "the controller was stepped on stale feedback"
        with pytest.raises(RuntimeError, match="Controller stopped") as err:
            robot.send_action({"remote.lx": 0.1})
        assert isinstance(err.value.__cause__, TimeoutError)
        assert "0.600 s old" in str(err.value.__cause__)

    @pytest.mark.parametrize("elapsed_s", [0.5, 1.1], ids=["feedback-deadline", "both-expired"])
    def test_step_is_not_published_from_feedback_that_aged_while_it_computed(
        self, clocked: Any, clock: FakeClock, elapsed_s: float
    ) -> None:
        controller = JoystickController()
        robot = clocked(controller)
        driver = robot.robot
        robot.send_action({"remote.lx": 0.5})
        assert controller.wait_steps() == {"remote.lx": 0.5}
        controller.pause()
        published = len(driver.packets)

        clock.advance(elapsed_s)
        controller.gate.set()
        driver.wait_until("stop")
        wait_for_controller_threads_to_exit()

        assert driver.packets[published:] == [("stop",)]

    def test_command_and_feedback_age_separately(self, clocked: Any, clock: FakeClock) -> None:
        """A silent caller costs the command, not the session, while feedback keeps arriving."""
        controller = JoystickController()
        robot = clocked(controller)
        driver = robot.robot
        robot.send_action({"remote.lx": 0.5})

        for _ in range(10):
            clock.advance(0.3)
            controller.wait_steps()

        assert "stop" not in driver.kinds()
        assert driver.wait_for("targets") == NEUTRAL_LEGS


class WatchedClock(FakeClock):
    """A fake clock that tells when the watchdog reads it."""

    def __init__(self) -> None:
        super().__init__()
        self._read = threading.Event()

    def __call__(self) -> float:
        if threading.current_thread().name.endswith("-watchdog"):
            self._read.set()
        return super().__call__()

    def wait_for_watchdog(self) -> None:
        """Return once the watchdog has made a full check at the current time."""
        # A check reads the clock at most twice, and one may already be under way.
        for _ in range(3):
            self._read.clear()
            assert self._read.wait(WAIT_S), "the watchdog stopped checking"


class TestInferenceWatchdog:
    @pytest.fixture
    def clock(self) -> WatchedClock:
        return WatchedClock()

    @pytest.fixture
    def controller(self) -> Iterator[JoystickController]:
        """The timeout is also how often the watchdog wakes in real time while the clock stands still."""
        controller = JoystickController()
        controller.feedback_timeout_s = 0.05
        yield controller
        controller.gate.set()

    def test_blocked_motor_read_expires_before_it_returns(
        self, clocked: Any, clock: WatchedClock, controller: JoystickController
    ) -> None:
        robot = clocked(controller)
        driver = robot.robot
        entered, release = threading.Event(), threading.Event()

        def read() -> None:
            entered.set()
            # Outlast wait_until so only the watchdog can stop the robot in time.
            assert release.wait(2 * WAIT_S)

        with patch.object(driver, "read_state", read):
            try:
                assert entered.wait(WAIT_S)
                clock.advance(0.1)
                driver.wait_until("stop")
            finally:
                release.set()
        wait_for_controller_threads_to_exit()
        assert driver.packets[-1] == ("stop",)

    def test_stuck_step_stops_the_robot_before_it_returns(
        self, clocked: Any, clock: WatchedClock, controller: JoystickController
    ) -> None:
        robot = clocked(controller)
        driver = robot.robot
        controller.pause()
        published = len(driver.packets)

        try:
            clock.advance(0.1)
            driver.wait_until("stop")  # The step is still held.
            with pytest.raises(RuntimeError, match="Controller stopped") as err:
                robot.send_action({"elbow.q": 0.3})
        finally:
            controller.gate.set()
        wait_for_controller_threads_to_exit()

        assert isinstance(err.value.__cause__, TimeoutError)
        assert driver.packets[published:] == [("stop",)], "the late step was published"

    @pytest.mark.parametrize("stage", ["observation", "accept"])
    def test_watchdog_can_stop_during_controller_callbacks(
        self, clocked: Any, clock: WatchedClock, controller: JoystickController, stage: str
    ) -> None:
        robot = clocked(controller)
        driver = robot.robot
        controller.pause()
        published = len(driver.packets)
        entered, release = threading.Event(), threading.Event()

        def wait() -> None:
            entered.set()
            assert release.wait(WAIT_S)

        def observe() -> dict[str, float]:
            wait()
            return {}

        def prepare(action: RobotAction, state: LowLevelState) -> PreparedStep:
            return PreparedStep(controller.run_step(action, state), accept=wait)

        method, callback = (
            ("observation_state", observe) if stage == "observation" else ("prepare_step", prepare)
        )
        with patch.object(controller, method, callback):
            controller.gate.set()
            try:
                assert entered.wait(WAIT_S)
                clock.advance(0.1)
                driver.wait_until("stop")
            finally:
                release.set()
        wait_for_controller_threads_to_exit()
        assert driver.packets[-1] == ("stop",)
        if stage == "observation":
            assert driver.packets[published:] == [("stop",)]

    def test_reconnected_session_starts_clean_and_is_watched(
        self, clocked: Any, clock: WatchedClock, controller: JoystickController
    ) -> None:
        robot = clocked(controller)
        driver = robot.robot
        for _ in range(2):
            controller.pause()
            driver.packets.clear()
            try:
                clock.advance(0.1)
                driver.wait_until("stop")
            finally:
                controller.gate.set()
            robot.disconnect()

            robot.connect()
            robot.send_action({"remote.lx": 0.25})
            assert controller.wait_steps() == {"remote.lx": 0.25}

    def test_direct_input_flows_while_the_pending_step_is_fresh(
        self, clocked: Any, clock: WatchedClock, controller: JoystickController
    ) -> None:
        robot = clocked(controller)
        driver = robot.robot
        controller.pause()

        try:
            clock.advance(0.04)
            clock.wait_for_watchdog()
            assert robot.send_action({"elbow.q": 0.3}) == {"elbow.q": 0.3}
        finally:
            controller.gate.set()

        driver.wait_for("targets")
        assert ("direct", {"elbow.q": 0.3}) in driver.packets
        assert "stop" not in driver.kinds()

    def test_time_between_steps_is_not_a_stuck_step(
        self, clocked: Any, clock: WatchedClock, controller: JoystickController
    ) -> None:
        robot = clocked(controller)
        driver = robot.robot
        tick = robot._tick
        idle, release = threading.Event(), threading.Event()

        def wait_between_ticks(*args: Any) -> bool:
            idle.set()
            assert release.wait(WAIT_S)
            return tick(*args)

        # Pause before the tick. A blocked read inside the tick is a feedback failure.
        with patch.object(robot, "_tick", wait_between_ticks):
            try:
                assert idle.wait(WAIT_S)
                clock.advance(0.1)
                clock.wait_for_watchdog()
            finally:
                release.set()
            controller.wait_steps()

        assert "stop" not in driver.kinds()

    def test_homing_time_does_not_count_against_the_next_step(
        self, clocked: Any, clock: WatchedClock, controller: JoystickController
    ) -> None:
        robot = clocked(controller)
        driver = robot.robot
        with patch.object(driver, "reset", side_effect=lambda **kwargs: clock.advance(3.0)):
            robot.reset()

        controller.pause()
        clock.wait_for_watchdog()
        controller.gate.set()

        controller.wait_steps()
        assert "stop" not in driver.kinds()

    def test_reset_does_not_outwait_the_feedback_of_a_stuck_step(
        self, clocked: Any, clock: WatchedClock, controller: JoystickController
    ) -> None:
        robot = clocked(controller)
        driver = robot.robot
        controller.pause()
        published = len(driver.packets)

        with driver.control_lock:  # The watchdog cannot act before reset() does.
            clock.advance(0.1)
            with pytest.raises(RuntimeError, match="Controller stopped") as err:
                robot.reset()
        controller.gate.set()
        wait_for_controller_threads_to_exit()

        assert "still running after 0.000 s" in str(err.value.__cause__)
        assert driver.packets[published:] == [("stop",)]

    def test_disconnect_stops_the_motors_before_waiting_for_a_stuck_step(
        self, driver: FakeDriver, controller: JoystickController
    ) -> None:
        controller.feedback_timeout_s = 5.0  # Only disconnect() stops the robot here.
        robot = ControlledRobot(driver, controller, step_timeout_s=0.5)
        robot.connect()
        controller.pause()
        disconnect = driver.disconnect

        def disconnect_then_release() -> None:
            disconnect()
            controller.gate.set()

        # The step only returns once the driver is disconnected, so waiting first would time out.
        with patch.object(driver, "disconnect", side_effect=disconnect_then_release):
            robot.disconnect()

        assert driver.packets[-1] == ("stop",)

    def test_watchdog_waiting_for_the_lock_cannot_fail_an_ended_session(
        self, driver: FakeDriver, clock: WatchedClock, controller: JoystickController
    ) -> None:
        driver.clock = clock
        robot = ControlledRobot(driver, controller, step_timeout_s=0.05, clock=clock)
        robot.connect()
        controller.pause()
        published = len(driver.packets)
        lock = driver.control_lock
        waiting, ended = threading.Event(), threading.Event()

        def control_lock(_: FakeDriver) -> threading.RLock:
            # Park the watchdog just before it takes the lock, until the session has ended.
            if threading.current_thread().name.endswith("-watchdog"):
                waiting.set()
                assert ended.wait(WAIT_S)
            return lock

        with patch.object(FakeDriver, "control_lock", property(control_lock)):
            assert waiting.wait(WAIT_S)
            clock.advance(0.1)
            with pytest.raises(TimeoutError, match="did not stop"):
                robot.disconnect()
            ended.set()
            controller.gate.set()
        wait_for_controller_threads_to_exit()

        assert driver.packets[published:] == [("stop",)], "the watchdog stopped an ended session"


class TestDriverLoss:
    def test_driver_loss_rejects_calls_and_discards_buffered_input(
        self, connected: Callable[[Controller], ControlledRobot], driver: FakeDriver
    ) -> None:
        controller = JoystickController()
        robot = connected(controller)
        robot.send_action({"remote.lx": 0.5})
        controller.wait_steps()

        with patch.object(driver, "_connected", False):
            for call in (robot.connect, robot.get_observation, robot.reset):
                with pytest.raises(RuntimeError, match="driver is not ready"):
                    call()
            with pytest.raises(RuntimeError, match="driver is not ready"):
                robot.send_action({"remote.ly": 0.9, "elbow.q": 0.3})

        assert not {"direct", "home"} & set(driver.kinds())
        assert controller.wait_steps() == {}
        fresh = {"remote.ly": 0.25, "elbow.q": 0.4}
        assert robot.send_action(fresh) == fresh
        assert controller.wait_steps() == {"remote.ly": 0.25}

    @pytest.mark.parametrize("observer", ["caller", "worker"])
    def test_brief_loss_during_inference_discards_the_prediction(
        self, connected: Callable[[Controller], ControlledRobot], driver: FakeDriver, observer: str
    ) -> None:
        controller = JoystickController()
        robot = connected(controller)
        robot.send_action({"remote.lx": 0.5})
        controller.wait_steps()
        controller.pause()
        published = len(driver.packets)

        # Only the caller or only the worker sees the loss before the driver recovers.
        ready = iter([False])
        with patch.object(FakeDriver, "is_connected", property(lambda _: next(ready, True))):
            try:
                if observer == "caller":
                    assert not robot.is_connected
            finally:
                controller.gate.set()
            driver.wait_for("targets", count=2)

        assert all(packet == NEUTRAL_LEGS for packet in driver.packets[published:])

    def test_loss_while_reset_waits_for_a_step_keeps_the_session(
        self, connected: Callable[[Controller], ControlledRobot], driver: FakeDriver
    ) -> None:
        controller = JoystickController()
        robot = connected(controller)
        controller.pause()
        answers = iter([True, False])  # Connected when reset() starts, lost once the step returns.

        def is_connected(_: FakeDriver) -> bool:
            controller.gate.set()
            return next(answers, True)

        with (
            patch.object(FakeDriver, "is_connected", property(is_connected)),
            pytest.raises(RuntimeError, match="driver is not ready"),
        ):
            robot.reset()

        robot.send_action({"remote.lx": 0.25})
        assert controller.wait_steps() == {"remote.lx": 0.25}
        assert not {"home", "stop"} & set(driver.kinds())

    @pytest.mark.parametrize("loss", ["driver", "feedback"])
    def test_prolonged_loss_stops_the_session(
        self,
        clocked: Callable[[Controller], ControlledRobot],
        clock: FakeClock,
        loss: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        controller = JoystickController()
        robot = clocked(controller)
        driver = robot.robot
        assert isinstance(driver, FakeDriver)

        def lose_feedback() -> None:
            if loss == "driver":
                driver._connected = False  # The fake still provides fresh samples.
            else:
                monkeypatch.setattr(driver, "read_state", lambda: None)
            clock.advance(controller.feedback_timeout_s + 0.1)

        # Start the outage just after a successful write, with no pending step.
        driver.after_targets = lose_feedback
        driver.wait_until("stop")
        assert driver.kinds()[-2:] == ["targets", "stop"]
        with pytest.raises(RuntimeError, match="Controller stopped") as exc:
            robot.get_observation()
        assert isinstance(exc.value.__cause__, TimeoutError)

    @pytest.mark.parametrize("startup", [True, False], ids=["connect", "reset"])
    def test_stale_feedback_blocks_homing(self, driver: FakeDriver, clock: FakeClock, startup: bool) -> None:
        driver.clock = clock
        controller = JoystickController()
        controller.default_angles = np.zeros(4, np.float32)
        robot = ControlledRobot(driver, controller, clock=clock)
        try:
            if not startup:
                robot.connect()
            homes = driver.kinds().count("home")
            with driver.control_lock:
                driver.feedback_at = clock.now
                clock.advance(controller.feedback_timeout_s + 0.1)
                with pytest.raises(TimeoutError, match="feedback"):
                    if startup:
                        robot.connect()
                    else:
                        robot.reset()
            assert driver.kinds().count("home") == homes
            assert driver.kinds()[-1] == "stop"
        finally:
            robot.disconnect()

    def test_stale_feedback_blocks_a_direct_target_while_inference_stalls(
        self, clocked: Callable[[Controller], ControlledRobot], clock: FakeClock
    ) -> None:
        """The driver still reports connected, on its last cached state."""
        controller = JoystickController()
        robot = clocked(controller)
        driver = robot.robot
        assert isinstance(driver, FakeDriver)
        controller.pause()
        published = len(driver.packets)

        driver.feedback_at = clock.now
        try:
            # Hold the lock so the caller sees the stale feedback before the watchdog does.
            with driver.control_lock:
                clock.advance(0.6)
                with pytest.raises(TimeoutError, match="feedback"):
                    robot.send_action({"elbow.q": 0.3})
        finally:
            controller.gate.set()
        wait_for_controller_threads_to_exit()

        assert driver.packets[published:] == [("stop",)]


class AcceptingController(JoystickController):
    """Records the targets of the steps the wrapper accepts."""

    def __init__(self) -> None:
        super().__init__()
        self.accepted: list[dict[str, float]] = []

    def prepare_step(self, action: RobotAction, state: LowLevelState) -> PreparedStep:
        targets = self.run_step(action, state)
        return PreparedStep(targets, lambda: self.accepted.append(targets))


class TestStepAcceptance:
    """A step enters the controller's history if and only if its targets were published."""

    def test_caller_can_retry_failed_stop(self, connected: Any, driver: FakeDriver) -> None:
        robot = connected(JoystickController())
        with (
            patch.object(driver, "stop", side_effect=OSError("stop failed")),
            pytest.raises(OSError, match="stop failed"),
        ):
            robot.stop()
        with pytest.raises(RuntimeError, match="Controller stopped"):
            robot.send_action({"remote.lx": 0.1})
        robot.stop()
        assert driver.packets[-1] == ("stop",)

    def test_stop_during_startup_cancels_homing(self, driver: FakeDriver) -> None:
        controller = TokenController()
        controller.default_angles = np.zeros(4, np.float32)
        robot = ControlledRobot(driver, controller)
        connect = driver.connect

        def connect_and_stop(calibrate: bool) -> None:
            connect(calibrate)
            robot.stop()

        with patch.object(driver, "connect", connect_and_stop), pytest.raises(RuntimeError, match="stopped"):
            robot.connect()
        assert driver.kinds() == ["stop"]
        assert not driver.is_connected

    def test_accept_must_finish_before_deadline_even_if_watchdog_is_late(
        self, clocked: Any, clock: FakeClock
    ) -> None:
        controller = JoystickController()

        def prepare(action: RobotAction, state: LowLevelState) -> PreparedStep:
            return PreparedStep(controller.run_step(action, state), lambda: clock.advance(1.0))

        with (
            patch.object(controller, "prepare_step", prepare),
            patch.object(ControlledRobot, "_watch_inference", return_value=None),
        ):
            robot = clocked(controller)
            robot.robot.wait_until("stop")
        assert robot.robot.kinds() == ["targets", "stop"]

    def test_stop_revokes_a_pending_step(self, connected: Any, driver: FakeDriver) -> None:
        controller = JoystickController()
        robot = connected(controller)
        controller.pause()
        published = len(driver.packets)
        try:
            robot.stop()
            with pytest.raises(RuntimeError, match="Controller stopped"):
                robot.send_action({"remote.lx": 0.1})
        finally:
            controller.gate.set()
        wait_for_controller_threads_to_exit()
        assert driver.packets[published:] == [("stop",)]

    @staticmethod
    def pause_while_walking(robot: ControlledRobot, controller: AcceptingController) -> int:
        """Hold a walking step inside inference, and return how many were accepted before it."""
        robot.send_action({"remote.lx": 0.5})
        controller.wait_steps()
        controller.pause()
        return len(controller.accepted)

    @pytest.mark.parametrize("event", ["command-age", "driver-loss", "reset"])
    def test_discarded_step_is_not_accepted(
        self, clocked: Callable[[Controller], ControlledRobot], clock: FakeClock, event: str
    ) -> None:
        controller = AcceptingController()
        controller.feedback_timeout_s = 5.0
        robot = clocked(controller)
        driver = robot.robot
        assert isinstance(driver, FakeDriver)
        before = self.pause_while_walking(robot, controller)

        if event == "reset":
            threading.Timer(0.05, controller.gate.set).start()
            robot.reset()
        elif event == "driver-loss":
            with patch.object(driver, "_connected", False):
                assert not robot.is_connected
        else:
            clock.advance(1.0)
        controller.gate.set()
        driver.wait_for("targets")
        robot.disconnect()

        assert controller.accepted == [packet[1] for packet in driver.packets if packet[0] == "targets"]
        resumed = controller.accepted[before:]
        assert resumed and all(targets == NEUTRAL_LEGS[1] for targets in resumed)

    @pytest.mark.parametrize("failure", ["inference", "targets", "feedback-age", "write"])
    def test_failed_step_is_not_accepted(
        self,
        clocked: Callable[[Controller], ControlledRobot],
        clock: FakeClock,
        monkeypatch: pytest.MonkeyPatch,
        failure: str,
    ) -> None:
        controller = AcceptingController()
        robot = clocked(controller)
        driver = robot.robot
        assert isinstance(driver, FakeDriver)
        before = self.pause_while_walking(robot, controller)

        def failing_write(*args: Any, **kwargs: Any) -> None:
            raise OSError("write failed")

        if failure == "inference":
            controller.failure = ValueError("inference failed")
        elif failure == "targets":
            monkeypatch.setattr(controller, "targets", lambda action, state: {"knee.q": math.nan})
        elif failure == "feedback-age":
            clock.advance(0.6)
        else:
            monkeypatch.setattr(driver, "write_joint_targets", failing_write)
        controller.gate.set()
        driver.wait_until("stop")
        wait_for_controller_threads_to_exit()

        assert len(controller.accepted) == before


@pytest.mark.parametrize("send_during_outage", [True, False])
def test_stale_camera_discards_pending_motion_but_keeps_balance(
    connected: Any, driver: FakeDriver, send_during_outage: bool
) -> None:
    controller = JoystickController()
    robot = connected(controller)
    camera = SimpleNamespace(is_connected=True, has_fresh_frame=True)
    with patch.object(driver, "cameras", {"view": camera}, create=True):
        robot.send_action({"remote.lx": 0.7})
        controller.wait_steps()
        controller.pause()
        start = len(driver.packets)
        try:
            camera.has_fresh_frame = False
            if send_during_outage:
                with pytest.raises(RuntimeError, match="camera"):
                    robot.send_action({"remote.lx": 0.6, "elbow.q": 0.1})
                camera.has_fresh_frame = True
        finally:
            controller.gate.set()
        driver.wait_for("targets", 2)
        assert all(packet == NEUTRAL_LEGS for packet in driver.packets[start:])
        camera.has_fresh_frame = True
        assert robot.send_action({"remote.lx": 0.4}) == {"remote.lx": 0.4}


def test_camera_gap_cancels_direct_action_during_preparation(clocked: Any) -> None:
    robot = clocked(JoystickController())
    driver = robot.robot
    camera = SimpleNamespace(is_connected=True, has_fresh_frame=True)
    prepare = driver.prepare_direct_action

    def slow_prepare(action: RobotAction) -> Callable[[], RobotAction]:
        camera.has_fresh_frame = False
        # The first tick may already be in flight. The second must observe the outage.
        assert driver.wait_for("targets", 2) == NEUTRAL_LEGS
        camera.has_fresh_frame = True
        return prepare(action)

    with (
        patch.object(driver, "cameras", {"view": camera}, create=True),
        patch.object(driver, "prepare_direct_action", slow_prepare),
        pytest.raises(RuntimeError, match="Send a new action"),
    ):
        robot.send_action({"elbow.q": 0.3})

    assert "direct" not in driver.kinds()


class TestLifecycle:
    def test_stop_cancels_connection_waiting_for_driver(self, driver: FakeDriver) -> None:
        robot = ControlledRobot(driver, JoystickController())
        waiting = threading.Event()
        lock = driver.control_lock

        def control_lock(_: FakeDriver) -> threading.RLock:
            waiting.set()
            return lock

        try:
            with (
                patch.object(FakeDriver, "control_lock", property(control_lock)),
                ThreadPoolExecutor(1) as pool,
            ):
                with lock:
                    startup = pool.submit(robot.connect)
                    assert waiting.wait(WAIT_S)
                    robot.stop()
                with pytest.raises(RuntimeError, match="stopped"):
                    startup.result(timeout=WAIT_S)
            assert driver.connects == 0
        finally:
            robot.disconnect()

    def test_only_the_wrapper_opening_the_driver_can_authorize_it(self, driver: FakeDriver) -> None:
        driver.config.controller = "joystick"
        invalid = JoystickController()
        invalid.action_features = {"elbow.q": float}
        with pytest.raises(ValueError, match="share keys"):
            ControlledRobot(driver, invalid)
        with pytest.raises(RuntimeError, match="make_robot_from_config"):
            require_controlled(driver)

        robot = ControlledRobot(driver, JoystickController())
        with pytest.raises(RuntimeError, match="make_robot_from_config"):
            require_controlled(driver)
        connect = driver.connect

        def guarded(calibrate: bool) -> None:
            require_controlled(driver)
            connect(calibrate)

        with (
            patch.object(driver, "connect", guarded),
            robot,
            pytest.raises(RuntimeError, match="make_robot_from_config"),
        ):
            require_controlled(driver)
        with pytest.raises(RuntimeError, match="make_robot_from_config"):
            require_controlled(driver)

    def test_one_session_per_driver(self, driver: FakeDriver) -> None:
        robot = ControlledRobot(driver, JoystickController())
        other = ControlledRobot(driver, JoystickController())
        entered, release = threading.Event(), threading.Event()
        connect = driver.connect

        def delayed(calibrate: bool) -> None:
            entered.set()
            assert release.wait(WAIT_S)
            connect(calibrate)

        with patch.object(driver, "connect", delayed), ThreadPoolExecutor(max_workers=1) as pool:
            startup = pool.submit(robot.connect)
            try:
                assert entered.wait(WAIT_S)
                for wrapper in (robot, other):
                    with pytest.raises(RuntimeError, match="already"):
                        wrapper.connect()
            finally:
                release.set()
            startup.result(WAIT_S)
        try:
            other.disconnect()
            assert robot.is_connected
            assert driver.connects == 1
        finally:
            robot.disconnect()
        with other:
            assert driver.connects == 2

    @pytest.mark.parametrize("reconnect", [True, False])
    def test_pending_observation_cannot_cross_sessions(
        self, connected: Any, driver: FakeDriver, reconnect: bool
    ) -> None:
        robot = connected(JoystickController())
        read = driver.get_observation

        def reset_while_reading() -> RobotObservation:
            snapshot = read()
            if reconnect:
                robot.disconnect()
                robot.connect()
            else:
                robot.reset()
            driver.q[2] = 0.75
            return snapshot

        with (
            patch.object(driver, "get_observation", reset_while_reading),
            pytest.raises(RuntimeError, match="fresh observation"),
        ):
            robot.get_observation()
        assert robot.get_observation()["elbow.q"] == 0.75

    def test_is_connected_spans_the_session(self, driver: FakeDriver) -> None:
        robot = ControlledRobot(driver, JoystickController())
        assert not robot.is_connected

        robot.connect()
        assert robot.is_connected

        robot.disconnect()
        assert not robot.is_connected

    def test_connecting_a_running_robot_does_nothing(self, connected: Any) -> None:
        controller = TokenController()
        controller.default_angles = np.zeros(4, np.float32)
        robot = connected(controller)
        driver = robot.robot
        robot.send_action(TOKEN)
        controller.wait_steps()

        robot.connect()
        robot.connect(calibrate=False)

        assert (driver.connects, controller.resets, driver.kinds().count("home")) == (1, 1, 1)
        assert controller.wait_steps() == TOKEN, "the command of the running session was dropped"

    def test_disconnecting_twice_is_safe(self, connected: Any) -> None:
        robot = connected(JoystickController())
        robot.disconnect()
        robot.disconnect()
        assert robot.robot.kinds().count("stop") == 1

    @pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
    def test_failed_startup_leaves_the_robot_disconnected(
        self, driver: FakeDriver, monkeypatch: Any, error: type[BaseException]
    ) -> None:
        controller = TokenController()
        controller.default_angles = np.zeros(4, np.float32)
        robot = ControlledRobot(driver, controller)
        homing = error("homing failed")
        with monkeypatch.context() as patched:
            patched.setattr(driver, "reset", lambda **kwargs: (_ for _ in ()).throw(homing))

            with pytest.raises(error, match="homing failed") as err:
                robot.connect()

        assert err.value is homing
        assert err.value.__notes__ == [f"while connecting {robot}"]
        assert not driver.is_connected and not robot.is_connected
        assert driver.packets == [("stop",)]
        wait_for_controller_threads_to_exit()

        robot.connect()  # Nothing is left over to trip the retry.
        assert driver.wait_for("targets")[0] == "targets"
        robot.disconnect()

    def test_failed_robot_connect_is_rolled_back(self, driver: FakeDriver, monkeypatch: Any) -> None:
        robot = ControlledRobot(driver, JoystickController())
        monkeypatch.setattr(
            driver, "connect", lambda calibrate=True: (_ for _ in ()).throw(OSError("no link"))
        )

        with pytest.raises(OSError, match="no link"):
            robot.connect()

        assert driver.disconnects == 1
        assert not robot.is_connected
        wait_for_controller_threads_to_exit()

    def test_failed_rollback_reports_both_errors(self, driver: FakeDriver, monkeypatch: Any) -> None:
        robot = ControlledRobot(driver, JoystickController())
        monkeypatch.setattr(
            driver, "connect", lambda calibrate=True: (_ for _ in ()).throw(OSError("no link"))
        )
        monkeypatch.setattr(driver, "disconnect", lambda: (_ for _ in ()).throw(OSError("port stuck")))

        with pytest.raises(ExceptionGroup, match="fully roll back") as err:
            robot.connect()

        assert [str(error) for error in err.value.exceptions] == ["no link", "port stuck"]

    def test_failed_worker_stays_visible_until_disconnect(self, connected: Any) -> None:
        """A failed session is neither reported as a healthy connection nor silently restarted."""
        controller = JoystickController()
        robot = connected(controller)
        driver = robot.robot
        controller.failure = ValueError("inference failed")
        driver.wait_until("stop")
        wait_for_controller_threads_to_exit()

        assert robot.is_connected, "the robot still has to be disconnected"
        for _ in range(2):
            with pytest.raises(RuntimeError, match="disconnect before restarting") as err:
                robot.connect()
            assert err.value.__cause__ is controller.failure
        assert driver.connects == 1

        robot.disconnect()
        assert not robot.is_connected
