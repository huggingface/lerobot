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

from unittest.mock import MagicMock

import numpy as np
import pytest

from lerobot.robots.bi_maker_follower import BiMakerFollower, BiMakerFollowerConfig
from lerobot.robots.maker_follower import MakerFollowerConfig, maker_follower as maker_module
from lerobot.robots.maker_follower.config_maker_follower import MOTOR_NAMES
from tests.mocks.mock_maker import (
    make_ready,
    mock_bus,
    mock_hardware as mock_arm_hardware,
    raw_states,
    without_hardware_packages,
)


def arm_config(port="can0", **kwargs):
    return MakerFollowerConfig(port=port, gravity_compensation=False, **kwargs)


@pytest.fixture
def robot(tmp_path, monkeypatch):
    without_hardware_packages(monkeypatch)
    robot = BiMakerFollower(
        BiMakerFollowerConfig(
            id="test",
            calibration_dir=tmp_path,
            left_arm_config=arm_config("can0"),
            right_arm_config=arm_config("can1"),
        )
    )
    yield robot
    for arm in robot.arms.values():  # so the destructor doesn't disconnect during a later test
        arm._connected = False


def mock_hardware(robot, monkeypatch):
    for arm in robot.arms.values():
        mock_arm_hardware(arm, monkeypatch)


def ready(robot):
    for arm in robot.arms.values():
        make_ready(arm)
    return dict.fromkeys(robot.action_features, 0.0)


def test_arms_need_distinct_interfaces():
    with pytest.raises(ValueError, match="distinct CAN interfaces"):
        BiMakerFollowerConfig(left_arm_config=arm_config("can0"), right_arm_config=arm_config("can0"))


def test_actions_and_observations_are_prefixed(robot):
    action = ready(robot)
    assert {key.split("_", 1)[0] for key in action} == {"left", "right"}
    sent = robot.send_action(action)
    assert set(sent) == set(action)
    assert set(robot.get_observation()) == set(robot.observation_features)


def test_top_level_cameras_keep_their_names_with_depth(robot):
    robot._top_level_cam_keys = {"top"}
    robot.left_arm.config.cameras = {"top": MagicMock(height=4, width=6, use_rgb=True, use_depth=True)}
    robot.right_arm.config.cameras = {"wrist": MagicMock(height=4, width=6, use_rgb=True, use_depth=False)}
    assert set(robot._cameras_ft) == {"top", "top_depth", "right_wrist"}
    ready(robot)
    robot.left_arm.get_observation = MagicMock(
        return_value={"shoulder_pan.pos": 0.0, "top": 1, "top_depth": 2}
    )
    robot.right_arm.get_observation = MagicMock(return_value={"wrist": 3})
    assert robot.get_observation() == {
        "left_shoulder_pan.pos": 0.0,
        "top": 1,
        "top_depth": 2,
        "right_wrist": 3,
    }


def test_connect_needs_no_calibration(robot, monkeypatch, tmp_path):
    mock_hardware(robot, monkeypatch)
    robot.connect()
    assert robot.is_calibrated and robot.is_connected
    robot.calibrate()
    for arm in robot.arms.values():
        assert arm.controller.active
        arm.bus.disable_torque.assert_not_called()
    robot.disconnect()
    assert not any(tmp_path.iterdir())


def test_stale_feedback_on_either_arm_stops_both(robot):
    action = ready(robot)
    robot.right_arm.controller._updated_at -= 1
    with pytest.raises(ConnectionError, match="stale"):
        robot.send_action(action)
    with pytest.raises(ConnectionError, match="stopped"):
        robot.left_arm.controller.latest()


def test_a_fault_on_one_arm_leaves_both_holding(robot):
    for arm in robot.arms.values():
        make_ready(arm)
        arm.bus = arm.controller._bus = mock_bus()
        arm.bus.enabled = True
    robot.left_arm.bus.read_states.side_effect = ConnectionError("motor 3 reports fault 0x00000001")
    robot.left_arm.controller._run()
    robot.right_arm.controller._run()  # sees the shared fault at once
    assert robot.left_arm.controller._failure is not None and robot.right_arm.controller._failure is None
    for arm in robot.arms.values():
        hold = arm.bus.send_confirmed.call_args.args[0]
        assert hold["shoulder_lift"].kp == 150 and (hold["gripper"].kp, hold["gripper"].kd) == (0.0, 0.0)
        arm.bus.disable_torque.assert_not_called()


def test_a_fault_on_the_first_arm_refuses_torque_on_the_second(robot, monkeypatch):
    mock_hardware(robot, monkeypatch)
    start_left = robot.left_arm.controller.start

    def start_then_fault():
        start_left()
        robot._fault.set()  # what the left control loop does when it faults

    monkeypatch.setattr(robot.left_arm.controller, "start", start_then_fault)
    with pytest.raises(ConnectionError):
        robot.connect()
    robot.left_arm.bus.enable_torque_at.assert_called_once()
    robot.right_arm.bus.enable_torque_at.assert_not_called()


def test_a_fault_while_the_second_arm_reads_its_state_refuses_its_torque(robot, monkeypatch):
    mock_hardware(robot, monkeypatch)
    read = robot.right_arm.controller.read_state

    def read_then_fault():
        state = read()
        robot._fault.set()
        return state

    monkeypatch.setattr(robot.right_arm.controller, "read_state", read_then_fault)
    with pytest.raises(ConnectionError, match="can't start after a fault"):
        robot.connect()
    robot.left_arm.bus.enable_torque_at.assert_called_once()
    robot.right_arm.bus.enable_torque_at.assert_not_called()


def test_both_arms_share_their_fault_event_with_their_bus(robot):
    for arm in robot.arms.values():
        assert arm.bus.fault_event is arm.controller.fault_event is robot._fault


def test_bad_second_arm_position_never_enables_first(robot, monkeypatch):
    mock_hardware(robot, monkeypatch)
    robot.right_arm.bus.read_states.return_value.position[1] = -1
    with pytest.raises(ValueError, match="initial_position_deg"):
        robot.connect()
    for arm in robot.arms.values():
        arm.bus.enable_torque_at.assert_not_called()
        arm.bus.disconnect.assert_called_once()


def test_failed_second_arm_connection_releases_the_first(robot, monkeypatch):
    mock_hardware(robot, monkeypatch)
    robot.right_arm.bus.connect.side_effect = ConnectionError("Handshake failed")
    with pytest.raises(ConnectionError, match="Handshake"):
        robot.connect()
    robot.left_arm.bus.disconnect.assert_called_once()
    assert not robot.left_arm.is_connected
    robot.right_arm.bus.connect.side_effect = None
    robot.connect()  # reconnects after the failure
    assert robot.is_connected
    robot.disconnect()
    robot.connect()  # and after a disconnect
    robot.disconnect()


class FakeClock:
    """Stands in for `time` in the follower, so that waiting for an arm to settle takes no real time and the
    other arm's mocked controller state doesn't go stale."""

    now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def energized_at_rest(robot, monkeypatch):
    """Both arms ready on mocked buses with torque on, each with new replies that show it at rest."""
    monkeypatch.setattr(maker_module, "time", FakeClock())
    ready(robot)
    for arm in robot.arms.values():
        arm.bus = arm.controller._bus = mock_bus()
        arm.bus.enabled = True
        counts = iter(range(1, 10_000))
        arm.bus.sample.side_effect = lambda counts=counts: (
            raw_states(),
            np.ones(7, dtype=bool),
            dict.fromkeys(MOTOR_NAMES, next(counts)),
        )


def test_both_arms_at_rest_are_released_after_both_control_threads_stopped(robot, monkeypatch):
    energized_at_rest(robot, monkeypatch)
    events = []
    for side, arm in robot.arms.items():
        stop_thread = arm.controller.stop_thread
        arm.controller.stop_thread = lambda *args, side=side, stop_thread=stop_thread, **kwargs: (
            events.append(("stopped", side)),
            stop_thread(*args, **kwargs),
        )
        arm.bus.disconnect.side_effect = lambda release, side=side: events.append(("closed", side, release))
    robot.disconnect()
    assert events[:2] == [("stopped", "left"), ("stopped", "right")]
    assert [event for event in events if event[0] == "closed"] == [
        ("closed", "left", True),
        ("closed", "right", True),
    ]
    assert not robot.is_connected


def test_an_arm_left_holding_does_not_stop_the_other_from_disconnecting(robot, monkeypatch):
    """The left arm can't be released and says so; the right arm still returns, turns torque off and closes."""
    energized_at_rest(robot, monkeypatch)
    robot.left_arm.bus.sample.side_effect = None  # no new replies from the left arm: not verified at rest
    with pytest.raises(RuntimeError, match="test_left MakerFollower is disconnected but still holding"):
        robot.disconnect()
    robot.left_arm.bus.disconnect.assert_called_once_with(release=False)
    robot.right_arm.bus.disconnect.assert_called_once_with(release=True)
    assert not robot.is_connected and not any(arm.is_connected for arm in robot.arms.values())


def test_a_fault_of_the_second_arm_while_its_control_stops_leaves_both_holding(robot, monkeypatch, caplog):
    """Both arms are verified at rest, then the right control loop latches the shared fault in its last cycle.
    The left arm's torque must not have gone off by then."""
    energized_at_rest(robot, monkeypatch)
    stop_thread = robot.right_arm.controller.stop_thread

    def fault_then_stop(*args, **kwargs):
        if not robot._fault.is_set():
            robot.left_arm.bus.disconnect.assert_not_called()
            robot._fault.set()
        stop_thread(*args, **kwargs)

    robot.right_arm.controller.stop_thread = fault_then_stop
    with pytest.raises(RuntimeError, match="test_left MakerFollower is disconnected but still holding"):
        robot.disconnect()
    for side, arm in robot.arms.items():
        assert f"test_{side} MakerFollower got a fault after it was verified" in caplog.text
        arm.bus.read_each.assert_called()  # a stiff hold at the measured pose
        arm.bus.disable_torque.assert_not_called()
        arm.bus.disconnect.assert_called_once_with(release=False)
        assert not arm.is_connected


def test_a_control_thread_that_does_not_stop_leaves_the_other_arm_holding(robot, monkeypatch, caplog):
    """The right control thread may still latch the shared fault, so the left arm isn't released. The right arm
    stays connected, with CAN open for a retry."""
    energized_at_rest(robot, monkeypatch)
    robot.right_arm.controller.stop_thread = MagicMock(side_effect=RuntimeError("controller did not stop"))
    with pytest.raises(RuntimeError, match="test_left MakerFollower is disconnected but still holding"):
        robot.disconnect()
    assert (
        "test_left MakerFollower keeps holding: the control thread of another arm did not stop" in caplog.text
    )
    assert "Failed to disconnect the right Maker Arm" in caplog.text
    robot.left_arm.bus.disconnect.assert_called_once_with(release=False)
    robot.right_arm.bus.disconnect.assert_not_called()
    for arm in robot.arms.values():
        arm.bus.disable_torque.assert_not_called()
    assert not robot.left_arm.is_connected and robot.right_arm.is_connected


def test_each_arm_is_checked_at_rest_right_before_its_own_release(robot, monkeypatch, caplog):
    """Releasing the left arm takes longer than feedback may age, so the right arm's last poll no longer shows
    where it is by the time its own torque would go off."""
    energized_at_rest(robot, monkeypatch)
    slow = 10 * robot.right_arm.config.feedback_timeout_s
    robot.left_arm.bus.disconnect.side_effect = lambda release: maker_module.time.sleep(slow)
    with pytest.raises(RuntimeError, match="test_right MakerFollower is disconnected but still holding"):
        robot.disconnect()
    assert "test_right MakerFollower did not stay verified at its folded zero pose" in caplog.text
    robot.left_arm.bus.disconnect.assert_called_once_with(release=True)
    robot.right_arm.bus.disconnect.assert_called_once_with(release=False)
    robot.right_arm.bus.disable_torque.assert_not_called()


def test_an_arm_at_rest_is_released_before_the_other_arm_asks_the_operator(robot, monkeypatch):
    """The left arm missed its start pose and waits at the RELEASE prompt for minutes; the right arm, listed
    after it, must not be released on a rest check made before that wait."""
    energized_at_rest(robot, monkeypatch)
    robot.left_arm._return_to_start = MagicMock(return_value=False)

    def operator_answers_late():
        robot.right_arm.bus.disconnect.assert_called_once_with(release=True)
        maker_module.time.sleep(600)
        return True

    robot.left_arm._operator_releases = MagicMock(side_effect=operator_answers_late)
    robot.disconnect()
    robot.left_arm._operator_releases.assert_called_once()
    robot.left_arm.bus.disconnect.assert_called_once_with(release=True)
    assert not any(arm.is_connected for arm in robot.arms.values())


def test_a_thread_that_outlives_a_failed_return_leaves_the_other_arm_holding(robot, monkeypatch, caplog):
    """The left arm's return fails, and its control thread doesn't stop when the arm is closed. That thread may
    still latch the shared fault, so the right arm isn't released."""
    energized_at_rest(robot, monkeypatch)
    robot.left_arm._return_to_start = MagicMock(side_effect=ConnectionAbortedError("return failed"))
    robot.left_arm.controller.stop = MagicMock(side_effect=RuntimeError("controller did not stop"))
    with pytest.raises(RuntimeError, match="controller did not stop"):
        robot.disconnect()
    assert robot.left_arm.controller.active
    assert (
        "test_right MakerFollower keeps holding: the control thread of another arm did not stop"
        in caplog.text
    )
    robot.left_arm.bus.disconnect.assert_not_called()
    robot.right_arm.bus.disconnect.assert_called_once_with(release=False)
    for arm in robot.arms.values():
        arm.bus.disable_torque.assert_not_called()
    assert robot.left_arm.is_connected and not robot.right_arm.is_connected


def test_a_control_thread_that_does_not_stop_keeps_the_operator_from_releasing(robot, monkeypatch):
    """The left arm missed its start pose, but the right control thread may still latch the shared fault, so
    the operator isn't offered a torque off."""
    energized_at_rest(robot, monkeypatch)
    robot.left_arm._return_to_start = MagicMock(return_value=False)
    robot.left_arm._operator_releases = MagicMock(return_value=True)
    robot.right_arm.controller.stop_thread = MagicMock(side_effect=RuntimeError("controller did not stop"))
    with pytest.raises(RuntimeError, match="test_left MakerFollower is disconnected but still holding"):
        robot.disconnect()
    robot.left_arm._operator_releases.assert_not_called()
    robot.left_arm.bus.disconnect.assert_called_once_with(release=False)
    robot.left_arm.bus.disable_torque.assert_not_called()


def test_an_interrupted_return_of_the_first_arm_still_disconnects_the_second(robot, monkeypatch):
    energized_at_rest(robot, monkeypatch)
    robot.left_arm.controller.set_target = MagicMock(side_effect=KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        robot.disconnect()
    robot.left_arm.bus.send_confirmed.assert_called()
    robot.left_arm.bus.disconnect.assert_called_once_with(release=False)
    robot.right_arm.bus.disconnect.assert_called_once_with(release=True)
    assert not any(arm.is_connected for arm in robot.arms.values())


def test_both_arms_left_holding_report_the_first(robot, monkeypatch, caplog):
    monkeypatch.setattr(maker_module, "time", FakeClock())
    ready(robot)
    for arm in robot.arms.values():
        arm.bus = arm.controller._bus = mock_bus()
        arm.bus.enabled = True
    with pytest.raises(RuntimeError, match="test_left MakerFollower is disconnected but still holding"):
        robot.disconnect()
    assert "Failed to disconnect the right Maker Arm" in caplog.text
    assert "test_right MakerFollower is disconnected but still holding at its start pose" in caplog.text
    for arm in robot.arms.values():
        arm.bus.disconnect.assert_called_once_with(release=False)
        assert not arm.is_connected


def test_partial_disconnect_can_be_retried(robot):
    ready(robot)
    for arm in robot.arms.values():
        arm.bus = arm.controller._bus = mock_bus()
    stop_left = robot.left_arm.controller.stop
    robot.left_arm.controller.stop = MagicMock(side_effect=RuntimeError("controller did not stop"))
    with pytest.raises(RuntimeError, match="controller did not stop"):
        robot.disconnect()
    assert not robot.is_connected
    assert robot.left_arm.is_connected and not robot.right_arm.is_connected
    robot.left_arm.controller.stop = stop_left
    robot.disconnect()
    robot.left_arm.bus.disconnect.assert_called_once()
    robot.right_arm.bus.disconnect.assert_called_once()
    assert not robot.left_arm.is_connected


def test_installed_optional_dependencies_allow_construction(tmp_path):
    motorbridge = pytest.importorskip("motorbridge")
    pytest.importorskip("placo")
    if not hasattr(motorbridge.Controller, "add_robstride_mit_motor"):
        pytest.skip("the installed MotorBridge has no RobStride MIT support")
    bot = BiMakerFollower(
        BiMakerFollowerConfig(
            id="imports",
            calibration_dir=tmp_path,
            left_arm_config=MakerFollowerConfig(port="can0"),
            right_arm_config=MakerFollowerConfig(port="can1"),
        )
    )
    assert not bot.is_connected and bot.supports_position_hold
