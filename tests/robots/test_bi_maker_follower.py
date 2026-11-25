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

import pytest

from lerobot.robots.bi_maker_follower import BiMakerFollower, BiMakerFollowerConfig
from lerobot.robots.maker_follower import MakerFollowerConfig, maker_follower as maker_module
from tests.mocks.mock_maker import (
    make_ready,
    mock_bus,
    mock_hardware as mock_arm_hardware,
    save_calibration,
)


def arm_config(port="can0", **kwargs):
    return MakerFollowerConfig(port=port, gravity_compensation=False, **kwargs)


@pytest.fixture
def robot(tmp_path, monkeypatch):
    monkeypatch.setattr(maker_module, "require_package", lambda *a, **kw: None)
    robot = BiMakerFollower(
        BiMakerFollowerConfig(
            id="test",
            calibration_dir=tmp_path,
            left_arm_config=arm_config("can0"),
            right_arm_config=arm_config("can1"),
        )
    )
    for arm in robot.arms.values():
        save_calibration(arm)
    yield robot
    for arm in robot.arms.values():  # so the destructor doesn't disconnect during a later test
        arm._connected = False


def mock_hardware(robot, monkeypatch):
    for arm in robot.arms.values():
        mock_arm_hardware(arm, monkeypatch)


def answer_prompts(monkeypatch, answers=()):
    """Answer prompts with `answers`, then with Enter; return the prompts."""
    pending, prompts = list(answers), []

    def prompt(text):
        prompts.append(text)
        return pending.pop(0) if pending else ""

    monkeypatch.setattr("builtins.input", prompt)
    return prompts


def ready(robot):
    for arm in robot.arms.values():
        make_ready(arm)
    return dict.fromkeys(robot.action_features, 0.0)


def test_default_id_gives_each_arm_its_own_calibration_file(tmp_path, monkeypatch):
    monkeypatch.setattr(maker_module, "require_package", lambda *a, **kw: None)
    robot = BiMakerFollower(
        BiMakerFollowerConfig(
            calibration_dir=tmp_path, left_arm_config=arm_config("can0"), right_arm_config=arm_config("can1")
        )
    )
    assert robot.left_arm.calibration_fpath.name == "bi_maker_follower_left.json"
    assert robot.right_arm.calibration_fpath.name == "bi_maker_follower_right.json"


def test_arms_need_distinct_interfaces():
    with pytest.raises(ValueError, match="distinct CAN interfaces"):
        BiMakerFollowerConfig(left_arm_config=arm_config("can0"), right_arm_config=arm_config("can0"))


def test_actions_and_observations_are_prefixed(robot):
    action = ready(robot)
    assert {key.split("_", 1)[0] for key in action} == {"left", "right"}
    sent = robot.send_action(action)
    assert set(sent) == set(action)
    assert set(robot.get_observation()) == set(robot.observation_features)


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


def test_connect_sets_both_zeros_before_enabling_torque(robot, monkeypatch):
    mock_hardware(robot, monkeypatch)
    calibrated_at_enable = []
    for arm in robot.arms.values():
        arm.calibration = {}
        arm.bus.enable_torque_at.side_effect = lambda hold: calibrated_at_enable.append(robot.is_calibrated)
    prompts = answer_prompts(monkeypatch)
    robot.connect()
    assert calibrated_at_enable == [True, True]
    assert "[test_left]" in prompts[0] and "[test_right]" in prompts[1]
    robot.disconnect()


def test_recalibrating_one_arm_keeps_the_other_running(robot, monkeypatch):
    mock_hardware(robot, monkeypatch)
    robot.connect(calibrate=False)  # what lerobot-calibrate does before calibrate()
    prompts = answer_prompts(monkeypatch, answers=["c", "z"])
    robot.calibrate()
    assert "Support the arm" in prompts[2] and "test_left" in prompts[2]
    assert not robot.left_arm.controller.active
    robot.left_arm.bus.set_zero_position.assert_called_once()
    robot.right_arm.controller.latest()  # still running, with torque on
    robot.right_arm.bus.disable_torque.assert_not_called()
    robot.disconnect()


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


def test_partial_disconnect_can_be_retried(robot):
    for arm in robot.arms.values():
        arm._connected = True
    robot.left_arm.disconnect = MagicMock(side_effect=RuntimeError("controller did not stop"))
    robot.right_arm.disconnect = MagicMock(side_effect=lambda: setattr(robot.right_arm, "_connected", False))
    with pytest.raises(RuntimeError, match="controller did not stop"):
        robot.disconnect()
    assert not robot.is_connected
    robot.left_arm.disconnect.side_effect = lambda: setattr(robot.left_arm, "_connected", False)
    robot.disconnect()
    assert robot.left_arm.disconnect.call_count == 2
    robot.right_arm.disconnect.assert_called_once()


def test_installed_optional_dependencies_allow_construction(tmp_path):
    pytest.importorskip("can")
    pytest.importorskip("placo")
    bot = BiMakerFollower(
        BiMakerFollowerConfig(
            id="imports",
            calibration_dir=tmp_path,
            left_arm_config=MakerFollowerConfig(port="can0"),
            right_arm_config=MakerFollowerConfig(port="can1"),
        )
    )
    assert not bot.is_connected and bot.supports_position_hold
