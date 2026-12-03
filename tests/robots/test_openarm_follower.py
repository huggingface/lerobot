#!/usr/bin/env python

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

import math
import os
from contextlib import contextmanager
from unittest.mock import MagicMock, call, patch, sentinel

import pytest

from lerobot.robots.bi_openarm_follower import BiOpenArmFollower, BiOpenArmFollowerConfig
from lerobot.robots.openarm_follower import OpenArmFollower, OpenArmFollowerConfig
from lerobot.robots.openarm_follower.config_openarm_follower import OpenArmFollowerConfigBase

_ADAPTER = "lerobot.motors.damiao.motorbridge_bus"
_FOLLOWER = "lerobot.robots.openarm_follower.openarm_follower"

# joint -> (send_id, recv_id, motorbridge model) from the default motor_config.
_EXPECTED_MOTORS = {
    "joint_1": (0x01, 0x11, "8009"),
    "joint_2": (0x02, 0x12, "8009"),
    "joint_3": (0x03, 0x13, "4340"),
    "joint_4": (0x04, 0x14, "4340"),
    "joint_5": (0x05, 0x15, "4310"),
    "joint_6": (0x06, 0x16, "4310"),
    "joint_7": (0x07, 0x17, "4310"),
    "gripper": (0x08, 0x18, "4310"),
}
_WIDE_LIMITS = dict.fromkeys(_EXPECTED_MOTORS, (-180.0, 180.0))


def _make_controller_mock(positions_deg=None):
    """Controller whose motors report a known position (degrees), in creation order."""
    controller = MagicMock(name="MotorBridgeControllerMock")
    controller._count = 0

    def _add_motor(motor_id, feedback_id, model):
        index = controller._count
        controller._count += 1
        pos_deg = index + 1 if positions_deg is None else positions_deg[index]
        handle = MagicMock(name=f"MotorHandle{index}")
        handle.model = model
        state = MagicMock()
        state.pos = math.radians(pos_deg)
        state.vel = 0.0
        state.torq = 0.0
        state.t_mos = 0.0
        state.t_rotor = 0.0
        handle.get_state.return_value = state
        return handle

    controller.add_damiao_motor.side_effect = _add_motor
    return controller


@contextmanager
def _follower(*, positions_deg=None, use_can_fd=True, **config_kwargs):
    controller = _make_controller_mock(positions_deg)
    config_kwargs.setdefault("joint_limits", _WIDE_LIMITS)
    with (
        patch(f"{_FOLLOWER}.require_package", lambda *a, **kw: None),
        patch(f"{_ADAPTER}.require_package", lambda *a, **kw: None),
        patch(f"{_ADAPTER}.MotorBridgeController") as controller_cls,
        patch(f"{_ADAPTER}.MotorBridgeMode", MIT=sentinel.mit),
    ):
        controller_cls.from_socketcanfd.return_value = controller
        controller_cls.return_value = controller
        config = OpenArmFollowerConfig(port="can0", use_can_fd=use_can_fd, **config_kwargs)
        yield OpenArmFollower(config), controller, controller_cls


@contextmanager
def _connected(**config_kwargs):
    with _follower(**config_kwargs) as (robot, controller, controller_cls):
        robot.connect(calibrate=False)
        try:
            yield robot, controller, controller_cls
        finally:
            if robot.is_connected:
                robot.disconnect()


def test_features_match_joints():
    with _follower() as (robot, _controller, _cls):
        expected = {f"{motor}.pos" for motor in _EXPECTED_MOTORS}
        assert set(robot.action_features) == expected
        assert set(robot.observation_features) == expected


def test_connect_maps_models_and_ids():
    with _connected() as (_robot, controller, _cls):
        # add_damiao_motor is called positionally as (send_id, recv_id, model).
        got = {tuple(c.args) for c in controller.add_damiao_motor.call_args_list}
        assert got == set(_EXPECTED_MOTORS.values())


@pytest.mark.parametrize(
    ("use_can_fd", "uses_fd"),
    [(True, True), (False, False)],
)
def test_connect_selects_transport(use_can_fd, uses_fd):
    with _connected(use_can_fd=use_can_fd) as (_robot, _controller, controller_cls):
        if uses_fd:
            controller_cls.from_socketcanfd.assert_called_once_with("can0")
            controller_cls.assert_not_called()
        else:
            controller_cls.assert_called_once_with(channel="can0")
            controller_cls.from_socketcanfd.assert_not_called()


def test_observation_is_reported_in_degrees():
    positions = [10, 20, 30, 40, 50, 60, 70, -30]
    with _connected(positions_deg=positions) as (robot, _controller, _cls):
        obs = robot.get_observation()
    for (motor, _ids), expected in zip(_EXPECTED_MOTORS.items(), positions, strict=True):
        assert obs[f"{motor}.pos"] == pytest.approx(expected)


def test_send_action_converts_degrees_to_radians_with_gains():
    with _connected() as (robot, _controller, _cls):
        sent = robot.send_action({"joint_1.pos": 30.0})
        handle = robot.bus._handles["joint_1"]
        pos, vel, kp, kd, tau = handle.send_mit.call_args.args
        assert pos == pytest.approx(math.radians(30.0))
        assert vel == pytest.approx(0.0)
        # position_kp[0]=240.0, position_kd[0]=5.0 from the default config.
        assert (kp, kd, tau) == (240.0, 5.0, 0.0)
        assert sent["joint_1.pos"] == pytest.approx(30.0)


def test_send_action_clips_to_joint_limits():
    with _connected(joint_limits={**_WIDE_LIMITS, "joint_1": (-5.0, 5.0)}) as (robot, _controller, _cls):
        sent = robot.send_action({"joint_1.pos": 30.0})
        handle = robot.bus._handles["joint_1"]
        pos = handle.send_mit.call_args.args[0]
        assert pos == pytest.approx(math.radians(5.0))
        assert sent["joint_1.pos"] == pytest.approx(5.0)


def test_disconnect_disables_and_closes():
    with _connected(disable_torque_on_disconnect=True) as (robot, controller, _cls):
        handles = list(robot.bus._handles.values())
        robot.disconnect()
        for handle in handles:
            handle.disable.assert_called_once()
            handle.close.assert_called_once()
        controller.close.assert_called_once()
        assert not robot.is_connected


@pytest.mark.parametrize("failure", [None, "first_mode", "second_mode", "enable"])
def test_connect_enables_only_after_both_modes_are_confirmed(failure):
    with _follower(motor_config={k: _EXPECTED_MOTORS[k] for k in ("joint_1", "joint_2")}) as (robot, ctrl, _):
        events = MagicMock()
        handles = [MagicMock(), MagicMock()]
        ctrl.add_damiao_motor.side_effect = handles
        events.attach_mock(ctrl.disable_all, "disable")
        events.attach_mock(handles[0].ensure_mode, "first_mode")
        events.attach_mock(handles[1].ensure_mode, "second_mode")
        events.attach_mock(ctrl.enable_all, "enable")
        successful = [
            call.disable(),
            call.first_mode(sentinel.mit),
            call.second_mode(sentinel.mit),
            call.enable(),
        ]

        if failure is None:
            robot.connect(calibrate=False)
            try:
                assert events.mock_calls == successful
            finally:
                robot.disconnect()
            return

        error = RuntimeError(f"failed at {failure}")
        getattr(events, failure).side_effect = error
        with pytest.raises(RuntimeError) as caught:
            robot.connect(calibrate=False)
        assert caught.value is error
        stop = {"first_mode": 2, "second_mode": 3, "enable": 4}[failure]
        assert events.mock_calls == [*successful[:stop], call.disable()]
        assert not robot.is_connected
        ctrl.close.assert_called_once()
        for handle in handles:
            handle.close.assert_called_once()


def test_failed_reconfiguration_invalidates_previous_modes_and_preserves_error(caplog):
    with _connected() as (robot, ctrl, _):
        handles = list(robot.bus._handles.values())
        error = TimeoutError("second motor did not confirm MIT")
        handles[1].ensure_mode.side_effect = error
        ctrl.disable_all.side_effect = [None, OSError("bulk disable failed")]
        handles[0].disable.side_effect = OSError("first motor disable failed")

        with pytest.raises(TimeoutError) as caught:
            robot.configure()
        assert caught.value is error
        ctrl.enable_all.assert_called_once()  # only the successful initial connection
        for handle in handles:
            handle.disable.assert_called_once()
        assert "first motor disable failed" in caplog.text
        assert "bulk disable failed" in caplog.text
        with pytest.raises(RuntimeError, match="configure_motors"):
            robot.send_action({"joint_1.pos": 0, "joint_2.pos": 0})
        for handle in handles:
            handle.send_mit.assert_not_called()


def test_native_motorbridge_missing_ack_never_enables(tmp_path):
    """Drive the actual SDK against a silent pseudo-terminal instead of a CAN adapter."""
    motorbridge = pytest.importorskip("motorbridge")
    pty = pytest.importorskip("pty", reason="requires a POSIX pseudo-terminal")
    master, slave = pty.openpty()
    try:
        # Zero leaves the pseudo-terminal's baud rate unchanged (required on macOS).
        with (
            patch.object(
                motorbridge.Controller,
                "from_socketcanfd",
                side_effect=lambda _: motorbridge.Controller.from_dm_serial(os.ttyname(slave), 0),
            ),
            patch.object(motorbridge.Controller, "enable_all", autospec=True) as enable,
        ):
            robot = OpenArmFollower(
                OpenArmFollowerConfig(
                    port="virtual", calibration_dir=tmp_path, motor_config={"joint_1": (1, 17, "dm4310")}
                )
            )
            with pytest.raises(motorbridge.errors.CallError, match="ensure_mode"):
                robot.connect(calibrate=False)
            enable.assert_not_called()
            assert not robot.is_connected
    finally:
        os.close(slave)
        os.close(master)


def test_right_arm_failure_disables_and_closes_both_arms():
    with _follower() as (_, left, controller_cls):
        left_handles = [MagicMock() for _ in _EXPECTED_MOTORS]
        left.add_damiao_motor.side_effect = left_handles
        right = MagicMock()
        error = TimeoutError("right arm mode timed out")
        right.add_damiao_motor.return_value.ensure_mode.side_effect = error
        controller_cls.from_socketcanfd.side_effect = [left, right]
        robot = BiOpenArmFollower(
            BiOpenArmFollowerConfig(
                left_arm_config=OpenArmFollowerConfigBase(port="left", disable_torque_on_disconnect=False),
                right_arm_config=OpenArmFollowerConfigBase(port="right"),
            )
        )
        camera = MagicMock()
        camera.is_connected = False
        camera.connect.side_effect = lambda: setattr(camera, "is_connected", True)
        robot.left_arm.cameras["wrist"] = camera
        with pytest.raises(TimeoutError) as caught:
            robot.connect(calibrate=False)
        assert caught.value is error
        left.enable_all.assert_called_once()
        right.enable_all.assert_not_called()
        # Rollback must disable even if normal disconnect was configured to leave torque on.
        for handle in left_handles:
            handle.disable.assert_called_once()
        camera.disconnect.assert_called_once()
        left.close.assert_called_once()
        right.close.assert_called_once()
        assert not robot.left_arm.bus.is_connected and not robot.right_arm.bus.is_connected
