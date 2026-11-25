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

import logging
import math
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from lerobot.robots.maker_follower import (
    MakerFollower,
    MakerFollowerRobotConfig,
    maker_follower as robot_module,
    mit_bus,
)
from lerobot.robots.maker_follower.config_maker_follower import MAKER_FEATURE_NAMES, MOTOR_NAMES
from lerobot.robots.yam_follower import mit_control
from lerobot.utils import DeviceNotConnectedError
from tests.mocks.mock_maker import (
    attach_bus,
    decode_mit,
    feedback_frame,
    is_command,
    make_ready,
    mark_running,
    mock_bus,
    mock_hardware,
    raw_states,
    save_calibration,
    use_fake_can,
)


def make_robot(tmp_path, *, calibrated=True, **overrides):
    config = {
        "id": "test",
        "calibration_dir": tmp_path,
        "port": "can0",
        "gravity_compensation": False,
        **overrides,
    }
    robot = MakerFollower(MakerFollowerRobotConfig(**config))
    if calibrated:
        save_calibration(robot)
    ROBOTS.append(robot)
    return robot


ROBOTS: list[MakerFollower] = []


@pytest.fixture(autouse=True)
def without_hardware_packages(monkeypatch):
    """Build robots without the maker extra; their hardware is mocked. A robot a test leaves connected is marked
    disconnected afterwards, so its destructor doesn't run a disconnect during a later test."""
    monkeypatch.setattr(robot_module, "require_package", lambda *a, **kw: None)
    yield
    for robot in ROBOTS:
        robot._connected = False
    ROBOTS.clear()


@pytest.fixture
def robot(tmp_path):
    return make_robot(tmp_path)


def ready(robot, position=None):
    make_ready(robot, position)
    return dict.fromkeys(robot.action_features, 0.0)


def test_arm_params_come_from_the_sdk_profile(robot):
    arm = robot_module.maker_arm_params(robot.config)
    np.testing.assert_allclose(arm.kp, [60, 150, 90, 30, 30, 30])
    np.testing.assert_allclose(arm.kd, [4, 4.5, 3, 2, 2, 2])
    # The controller accepts the zero pose, just past these limits, so it holds a freshly zeroed arm there.
    np.testing.assert_allclose(np.degrees(arm.joint_limits[1:3]), [[-175.3, 0], [0, 236.1]])
    assert arm.coulomb_friction.tolist() == [0.0] * 6  # friction compensation is off by default


def test_blocked_gripper_holds_with_the_configured_torque(robot):
    grip = robot_module.maker_gripper_params(robot.config)
    assert (math.degrees(grip.closed), math.degrees(grip.open)) == pytest.approx((0.0, -96.0))
    # The torque the force limiter aims for once the gripper is blocked.
    torque = grip.force_limit_n * grip.finger_stroke_m / abs(grip.stroke) + mit_control._GRIPPER_FRICTION_NM
    assert torque == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"kp": [1.0] * 5}, "six values"),
        ({"max_tracking_error_deg": -1.0}, "max_tracking_error_deg must be positive"),
        ({"gravity_factors": [1.0, -1.0, 1.0, 1.0, 1.0, 1.0]}, "gravity_factors must not be negative"),
        ({"idle_mode": "float", "gravity_compensation": False}, "needs gravity_compensation"),
    ],
)
def test_config_rejects_unsafe_values(overrides, error):
    with pytest.raises(ValueError, match=error):
        MakerFollowerRobotConfig(port="can0", **overrides)


@pytest.mark.parametrize("use_degrees", [True, False])
def test_actions_are_converted_and_clipped_to_the_limits(robot, use_degrees):
    robot.config.use_degrees = use_degrees
    action = ready(robot)
    action["shoulder_pan.pos"] = math.degrees(0.2) if use_degrees else 0.2
    action["wrist_flex.pos"] = 1000.0
    sent = robot.send_action(action)
    lift, elbow, wrist = math.radians(-3.2), math.radians(2.8), math.radians(104.0)  # zero is past two limits
    gripper = 2.5 / 96  # the gripper's closing limit
    np.testing.assert_allclose(robot.controller._target, [0.2, lift, elbow, wrist, 0, 0, gripper])
    assert sent["gripper.pos"] == pytest.approx(gripper * 100 if use_degrees else gripper)
    assert sent["shoulder_lift.pos"] == pytest.approx(-3.2 if use_degrees else lift)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_action_is_refused(robot, value):
    action = ready(robot)
    action["elbow_flex.pos"] = value
    with pytest.raises(ValueError, match="finite"):
        robot.send_action(action)
    assert not robot.controller._has_target


def test_gravity_is_scaled_capped_and_eased_in(tmp_path, monkeypatch):
    robot = make_robot(tmp_path, gravity_compensation=True, gravity_factors=[1.0, 0.5, 1.0, 1.0, 1.0, 1.0])
    robot.gravity_model = MagicMock()
    robot.gravity_model.torques.return_value = np.array([1.0, 20.0, 5.0, -3.0, 0.2, 0.0])
    clock = iter([10.0, 10.05, 10.1, 13.0, 13.05, 13.1, 13.15, 13.2, 13.25, 13.3, 13.35, 13.4, 13.45])
    monkeypatch.setattr(robot_module.time, "monotonic", lambda: next(clock))
    robot._gravity_level, robot._gravity_at = 0.0, None
    levels = [robot._gravity_torque(np.zeros(7))[2] / 5.0 for _ in range(12)]
    # 0.05 s steps of a 0.5 s ease-in; a 2.9 s pause advances it by one step only.
    assert levels == pytest.approx([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.0])
    # Factors, then the maker-arm SDK's per-joint caps.
    np.testing.assert_allclose(robot._gravity_torque(np.zeros(7)), [0.5, 10.0, 5.0, -2.0, 0.2, 0.0])


def test_features_include_depth_cameras(robot, tmp_path):
    assert tuple(robot.action_features) == MAKER_FEATURE_NAMES
    assert robot.observation_features == robot.action_features
    depth = MagicMock(height=480, width=640, use_rgb=True, use_depth=True)
    robot.config.cameras = {"wrist": depth}
    assert robot._cameras_ft == {"wrist": (480, 640, 3), "wrist_depth": (480, 640, 1)}


@pytest.mark.parametrize("use_degrees", [True, False])
def test_observation_uses_public_units(tmp_path, use_degrees):
    robot = make_robot(tmp_path, use_degrees=use_degrees, use_velocity_and_torque=True)
    ready(robot)
    robot.controller.state = mit_control.JointState(
        position=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.5]),
        velocity=np.array([1.0, 0, 0, 0, 0, 0, 0.25]),
        torque=np.array([2.0, 0, 0, 0, 0, 0, 0.3]),
    )
    observation = robot.get_observation()
    scale, gripper_scale = (math.degrees(1), 100.0) if use_degrees else (1.0, 1.0)
    assert observation["shoulder_pan.pos"] == pytest.approx(0.1 * scale)
    assert observation["shoulder_pan.vel"] == pytest.approx(1.0 * scale)
    assert observation["shoulder_pan.torque"] == pytest.approx(2.0)
    assert observation["gripper.pos"] == pytest.approx(0.5 * gripper_scale)


def test_gravity_model_loads_from_the_hub_before_torque(robot, monkeypatch):
    events = []
    download = MagicMock(return_value="/cache/maker/v1/maker_arm.urdf")
    gravity_model = MagicMock(side_effect=lambda *args, **kwargs: events.append("model") or MagicMock())
    monkeypatch.setattr(robot_module, "hf_hub_download", download)
    monkeypatch.setattr(robot_module, "GravityCompensation", gravity_model)
    robot.config.gravity_compensation = True
    mock_hardware(robot, monkeypatch)
    robot.bus.enable_torque_at.side_effect = lambda hold: events.append("enable")
    robot.connect()
    robot.disconnect()
    assert events == ["model", "enable"]
    download.assert_called_once_with("lerobot/robot-urdfs", "maker/v1/maker_arm.urdf", repo_type="dataset")
    gravity_model.assert_called_once_with(
        "/cache/maker/v1/maker_arm.urdf", MOTOR_NAMES[:6], base_frame="base"
    )


def test_local_urdf_overrides_the_hub(tmp_path, monkeypatch):
    robot = make_robot(tmp_path, gravity_compensation=True, urdf_path="/models/maker.urdf")
    download = MagicMock()
    gravity_model = MagicMock()
    monkeypatch.setattr(robot_module, "hf_hub_download", download)
    monkeypatch.setattr(robot_module, "GravityCompensation", gravity_model)
    robot._load_gravity_model()
    download.assert_not_called()
    gravity_model.assert_called_once_with("/models/maker.urdf", MOTOR_NAMES[:6], base_frame="base")
    gravity_model.return_value.torques.return_value = np.ones(6)
    robot._gravity_level = 1.0
    np.testing.assert_allclose(robot._gravity_torque(np.arange(7.0)), [0.5, 1, 1, 1, 0.5, 0.5])
    gravity_model.return_value.torques.assert_called_once()


def test_connect_keeps_torque_off_until_the_zero_is_set(tmp_path, monkeypatch):
    robot = make_robot(tmp_path, calibrated=False)
    mock_hardware(robot, monkeypatch)
    robot.connect(calibrate=False)
    robot.bus.enable_torque_at.assert_not_called()
    assert not robot.controller.active
    robot.disconnect()


def zero_prompts(robot, monkeypatch, answers=()):
    """Answer prompts with `answers`, then with Enter; return the prompts."""
    pending, prompts = list(answers), []

    def prompt(text):
        prompts.append(text)
        return pending.pop(0) if pending else ""

    monkeypatch.setattr("builtins.input", prompt)
    return prompts


def test_connect_keeps_the_motors_zero_by_default(tmp_path, monkeypatch):
    robot = make_robot(tmp_path, calibrated=False)
    mock_hardware(robot, monkeypatch)
    prompts = zero_prompts(robot, monkeypatch)
    robot.connect()
    assert "keep the zero stored in the motors" in prompts[0] and len(prompts) == 1
    robot.bus.set_zero_position.assert_not_called()
    assert robot.is_calibrated and robot.calibration_fpath.is_file()
    assert robot.calibration["gripper"].range_min == -96
    robot.bus.enable_torque_at.assert_called_once()
    robot.disconnect()


def test_connect_sets_the_zero_at_the_zero_pose_then_starts(tmp_path, monkeypatch):
    robot = make_robot(tmp_path, calibrated=False)
    mock_hardware(robot, monkeypatch)
    prompts = zero_prompts(robot, monkeypatch, answers=["z"])
    robot.connect()
    assert "gripper fully closed" in prompts[1] and "Torque is off" in prompts[1]
    robot.bus.confirm_torque_off.assert_called_once()
    robot.bus.set_zero_position.assert_called_once()
    assert robot.is_calibrated
    robot.bus.enable_torque_at.assert_called_once()
    robot.disconnect()


@pytest.mark.parametrize(
    ("setup", "error"),
    [
        (lambda bus: setattr(bus, "legacy_motors", ["elbow_flex"]), "maker-arm zero --all"),
        (lambda bus: setattr(bus.confirm_torque_off, "return_value", False), "reports torque on"),
        (lambda bus: setattr(bus.read_states, "return_value", raw_states(gripper=0.1)), "not saved"),
    ],
    ids=["old firmware", "torque on", "motors don't read zero"],
)
def test_zero_is_set_only_when_safe(tmp_path, monkeypatch, setup, error):
    robot = make_robot(tmp_path, calibrated=False)
    mock_hardware(robot, monkeypatch)
    setup(robot.bus)
    prompts = zero_prompts(robot, monkeypatch, answers=["z"])
    with pytest.raises(RuntimeError, match=error):
        robot.connect()
    assert not robot.calibration_fpath.is_file()
    robot.bus.enable_torque_at.assert_not_called()
    if error != "not saved":
        robot.bus.set_zero_position.assert_not_called()
        assert not any("Torque is off" in prompt for prompt in prompts)


def test_recalibrating_stops_control_first(robot, monkeypatch):
    mock_hardware(robot, monkeypatch)
    robot.connect(calibrate=False)
    assert robot.controller.active
    prompts = zero_prompts(robot, monkeypatch, answers=[""])
    robot.calibrate()
    assert len(prompts) == 1 and robot.controller.active  # kept
    prompts = zero_prompts(robot, monkeypatch, answers=["c", "z"])
    robot.calibrate()
    assert "Support the arm" in prompts[2] and "zero pose" in prompts[3]
    assert not robot.controller.active
    robot.bus.disable_torque.assert_called_once()
    robot.bus.set_zero_position.assert_called_once()
    robot.disconnect()


def test_recalibrating_old_firmware_refuses_before_touching_torque(robot, monkeypatch):
    mock_hardware(robot, monkeypatch)
    robot.connect(calibrate=False)
    robot.bus.legacy_motors = ["elbow_flex"]
    zero_prompts(robot, monkeypatch, answers=["c", "z"])
    with pytest.raises(RuntimeError, match="maker-arm zero --all"):
        robot.calibrate()
    assert robot.controller.active
    robot.bus.disable_torque.assert_not_called()
    robot.bus.set_zero_position.assert_not_called()
    robot.controller.stop(release=False)


def test_initial_position_check_names_the_far_joints(robot, monkeypatch):
    mock_hardware(robot, monkeypatch)
    states = raw_states()
    states.position[1] = math.radians(-360)  # a whole turn off
    robot.bus.read_states.return_value = states
    with pytest.raises(ValueError, match=r"shoulder_lift at -360.0"):
        robot.connect()
    robot.bus.enable_torque_at.assert_not_called()
    robot.bus.disconnect.assert_called_once()


class FakeClock:
    now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def returning_controller(robot, monkeypatch, *, follows=True, velocity=0.0):
    """Make the running controller's measured position jump to each target, or stay put; return the targets.

    The return runs on a fake clock, while the controller's own health check sees no time pass. Every state read
    is a fresh measurement, with joint speed `velocity`.
    """
    targets, reads = [], iter(range(1, 10_000))

    def set_target(target):
        targets.append(target.copy())
        if follows:
            robot.controller.state = state_at(target)

    def sample():
        state = robot.controller.state
        states = mit_control.MotorStates(state.position.copy(), np.full(7, velocity), state.torque.copy())
        return states, np.ones(7, dtype=bool), dict.fromkeys(MOTOR_NAMES, next(reads))

    robot.controller.set_target = set_target
    if isinstance(robot.bus, MagicMock):
        robot.bus.sample.side_effect = sample
    monkeypatch.setattr(robot_module, "time", FakeClock())
    return targets


def state_at(position):
    zeros = np.zeros(7)
    return mit_control.JointState(
        position=np.asarray(position, dtype=float).copy(), velocity=zeros, torque=zeros
    )


def energized(robot, position=None):
    """A ready robot on a mocked bus with torque on."""
    bus = attach_bus(robot, mock_bus())
    bus.enabled = True
    ready(robot, position)
    return bus


REST = [0.03, -0.05, 0.06, 0, 0, 0, 0]  # within 5 degrees of the zero pose


def test_disconnect_returns_to_the_rest_start_before_torque_off(robot, monkeypatch, caplog):
    bus = energized(robot, REST)
    robot.controller.state = state_at([0.5, -1.0, 1.2, 0, 0, 0, 0.7])
    events = returning_controller(robot, monkeypatch)
    bus.disconnect.side_effect = lambda release: events.append(("close", release))
    robot.disconnect()
    assert events[-1] == ("close", True)
    np.testing.assert_array_equal(events[-2], [*REST[:6], 0.7])  # the gripper stays put
    assert "did not" not in caplog.text
    assert not robot.is_connected


def test_return_is_speed_limited(robot, monkeypatch):
    energized(robot)
    robot.controller.state = state_at([0, 0, 1.0, 0, 0, 0, 0])
    sent = returning_controller(robot, monkeypatch)
    robot.disconnect()
    targets = [target[2] for target in sent]
    steps = np.diff([1.0, *targets])
    assert steps[1:-1] == pytest.approx(np.full(len(steps) - 2, -math.radians(30) * 0.02))
    assert targets[-1] == 0.0


def assert_held(robot, bus, caplog, reason):
    assert reason in caplog.text and "still holding" in caplog.text
    bus.read_each.assert_called()  # a stiff hold at the measured pose
    bus.disconnect.assert_called_once_with(release=False)
    bus.disable_torque.assert_not_called()
    assert not robot.is_connected and not robot.controller.active


def test_blocked_return_keeps_holding(robot, monkeypatch, caplog):
    bus = energized(robot)
    robot.controller.state = state_at([0, 0, 1.0, 0, 0, 0, 0])
    returning_controller(robot, monkeypatch, follows=False)
    robot.disconnect()
    assert_held(robot, bus, caplog, "did not reach its start pose")


def test_arm_blocked_6_degrees_from_zero_keeps_holding(robot, monkeypatch, caplog):
    bus = energized(robot)
    robot.controller.state = state_at([0, 0, math.radians(6), 0, 0, 0, 0])
    returning_controller(robot, monkeypatch, follows=False)
    robot.disconnect()
    assert_held(robot, bus, caplog, "did not reach its start pose")


def test_moving_arm_keeps_holding_at_its_start(robot, monkeypatch, caplog):
    bus = energized(robot)
    returning_controller(robot, monkeypatch, velocity=math.radians(30))  # crossing the zero pose
    robot.disconnect()
    assert_held(robot, bus, caplog, "not verified still")
    assert "holding at its start pose" in caplog.text


HOVER = [0, -0.26, 0.41, 0, 0, 0, 0]


@pytest.mark.parametrize(
    ("start", "initial"),
    [(HOVER, [0.0] * 6), ([0, 0, 0.17, 0, 0, 0, 0], [0.0] * 6), (HOVER, [0, -15, 23.5, 0, 0, 0])],
    ids=["hover start", "start 10 degrees from zero", "hover configured as the initial position"],
)
def test_arm_not_started_at_rest_returns_there_and_holds(tmp_path, monkeypatch, caplog, start, initial):
    robot = make_robot(tmp_path, initial_position_deg=initial)
    bus = energized(robot, start)
    robot.controller.state = state_at([0.2, -0.4, 0.6, 0, 0, 0, 0])
    targets = returning_controller(robot, monkeypatch)
    robot.disconnect()
    np.testing.assert_allclose(targets[-1][:6], start[:6])
    assert_held(robot, bus, caplog, "not verified still at its folded zero pose")
    assert "holding at its start pose" in caplog.text


def test_the_arm_is_held_before_the_release_prompt(robot, monkeypatch):
    bus = energized(robot)
    robot.controller.state = state_at([0, 0, 1.0, 0, 0, 0, 0])
    returning_controller(robot, monkeypatch, follows=False)
    monkeypatch.setattr(robot_module.sys.stdin, "isatty", lambda: True, raising=False)
    events = []
    bus.send_confirmed.side_effect = lambda commands: events.append("hold") or []
    monkeypatch.setattr("builtins.input", lambda prompt: events.append("prompt") or "RELEASE")
    robot.disconnect()
    assert events[:2] == ["hold", "prompt"]
    bus.disconnect.assert_called_once_with(release=True)


def test_interrupted_return_holds_and_closes_can(robot, monkeypatch):
    bus = energized(robot)
    robot.controller.state = state_at([0, 0, 1.0, 0, 0, 0, 0])

    def interrupt(target):
        raise KeyboardInterrupt

    robot.controller.set_target = interrupt
    with pytest.raises(KeyboardInterrupt):
        robot.disconnect()
    bus.send_confirmed.assert_called()
    bus.disconnect.assert_called_once_with(release=False)
    assert not robot.is_connected and not robot.controller.active


def test_faulted_controller_keeps_holding(robot, caplog):
    bus = energized(robot)
    robot.controller.fault_event.set()
    robot.disconnect()
    assert "control stopped" in caplog.text
    bus.disconnect.assert_called_once_with(release=False)


def test_unsafe_states_turn_torque_off_when_holding_is_switched_off(robot, monkeypatch):
    monkeypatch.setattr(robot_module, "HOLD_WHEN_UNSAFE", False)
    bus = energized(robot)
    robot.controller.fault_event.set()
    robot.disconnect()
    bus.disconnect.assert_called_once_with(release=True)


def test_arm_without_torque_skips_the_return(robot, monkeypatch):
    bus = attach_bus(robot, mock_bus())
    ready(robot, [0, 0, 1.0, 0, 0, 0, 0])
    targets = returning_controller(robot, monkeypatch)
    robot.disconnect()
    assert targets == []
    bus.disconnect.assert_called_once_with(release=True)


def test_settling_needs_a_new_reply_from_every_motor(robot, monkeypatch, caplog):
    bus = energized(robot)
    returning_controller(robot, monkeypatch)
    state = mit_control.MotorStates(np.zeros(7), np.zeros(7), np.zeros(7))
    bus.sample.side_effect = lambda: (
        state,
        np.ones(7, dtype=bool),
        dict.fromkeys(MOTOR_NAMES, 7),
    )  # cached only
    robot.disconnect()
    assert_held(robot, bus, caplog, "not verified still")


@pytest.mark.parametrize(("measured", "released"), [(REST, True), ([0, 0, 1.0, 0, 0, 0, 0], False)])
def test_without_a_return_torque_goes_off_only_at_rest(tmp_path, monkeypatch, measured, released):
    robot = make_robot(tmp_path, return_speed_deg_s=None)
    bus = energized(robot, REST)
    robot.controller.state = state_at(measured)
    targets = returning_controller(robot, monkeypatch)
    robot.disconnect()
    assert targets == []
    bus.disconnect.assert_called_once_with(release=released)


def test_disconnect_can_retry_after_controller_join_timeout(robot):
    bus = attach_bus(robot, mock_bus())
    robot._connected = True
    mark_running(robot.controller)
    robot.controller.stop = MagicMock(side_effect=RuntimeError("controller did not stop"))
    with pytest.raises(RuntimeError, match="did not stop"):
        robot.disconnect()
    bus.disable_torque.assert_called_once()
    bus.disconnect.assert_not_called()
    assert robot.is_connected
    robot.controller.stop.side_effect = None
    robot.disconnect()
    bus.disconnect.assert_called_once()
    assert not robot.is_connected


def test_disconnect_reports_a_failed_torque_off_after_closing_can(robot):
    bus = attach_bus(robot, mock_bus())
    robot._connected = True
    bus.disable_torque.side_effect = RuntimeError("CAN write failed")
    bus.disconnect.side_effect = RuntimeError("CAN write failed")
    with pytest.raises(RuntimeError, match="CAN write failed"):
        robot.disconnect()
    bus.disconnect.assert_called_once()
    assert not robot.is_connected


def test_calibrate_needs_a_connection(robot):
    with pytest.raises(DeviceNotConnectedError):
        robot.calibrate()


# The motors bus, on a real `RobstrideMotorsBus` over a fake CAN interface.


def new_bus():
    return mit_bus.MakerMotorsBus(
        "can0",
        "socketcan",
        MOTOR_NAMES,
        0.25,
        1.0,
        gripper_closing_direction=1,
        hold_kp=[60, 150, 90, 30, 30, 30, 20],
        hold_kd=[4, 4.5, 3, 2, 2, 2, 0.5],
    )


def connected_bus(monkeypatch, fake=None):
    fake = use_fake_can(monkeypatch, fake)
    bus = new_bus()
    bus.connect()
    return bus, fake


def opcodes(fake, motor_id):
    """Opcode and argument of each command sent to a motor, as `(argument, opcode)`."""
    return [(data[6], data[7]) for data in fake.frames_to(motor_id) if bytes(data[:6]) == b"\xff" * 6]


FAULT_QUERY, STATE_QUERY = (0x00, 0xFB), (0xFF, 0xFB)


def test_bus_opens_classic_can_and_maps_the_motor_models(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    robstride = bus.robstride_bus
    assert (robstride.use_can_fd, robstride.bitrate) == (False, 1_000_000)
    assert [motor.motor_type_str for motor in robstride.motors.values()] == [
        "O0",
        "O1",
        "O1",
        "O0",
        "O0",
        "O0",
        "O0",
    ]
    assert all(bus.has_parameters.values())
    bus.disconnect()
    assert fake.closed


def test_connect_checks_faults_before_clearing_anything(monkeypatch):
    fake = use_fake_can(monkeypatch)
    fake.fault_words[4] = 0x4000
    bus = new_bus()
    with pytest.raises(ConnectionError, match="motor 4 reports fault 0x00004000"):
        bus.connect()
    assert STATE_QUERY not in opcodes(fake, 4)  # the fault was not cleared
    assert fake.closed and bus.robstride_bus is None


@pytest.mark.parametrize(
    ("setup", "error"),
    [
        (lambda fake: fake.silent.add(3), "motor 3 did not answer the fault query"),
        (lambda fake: fake.enabled.update({2: True}), "motor 2 already has torque on"),
        (lambda fake: fake.params[5].update({0x7005: 1}), "motor 5 is in run mode 1"),
    ],
    ids=["missing motor", "torque left on", "not in MIT mode"],
)
def test_connect_refuses_motors_it_cannot_drive_safely(monkeypatch, setup, error):
    fake = use_fake_can(monkeypatch)
    setup(fake)
    bus = new_bus()
    with pytest.raises(ConnectionError, match=error):
        bus.connect()
    assert fake.closed and bus.robstride_bus is None


def test_bus_reads_radians_with_torque_off(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    fake.positions[2], fake.torques[3] = -1.0, 2.0
    states = bus.read_states()
    assert states.position[1] == pytest.approx(-1.0, abs=1e-3)
    assert states.torque[2] == pytest.approx(2.0, abs=0.01)
    assert opcodes(fake, 4)[-2:] == [FAULT_QUERY, STATE_QUERY]


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (b"\x01\x00\x00\x00", "motor 4 reports fault 0x00000001"),  # old firmware's five-byte status
        (b"\x00\x40\x00\x00\x00\x00\x00", "motor 4 reports fault 0x00004000"),  # zero-padded status
    ],
)
def test_a_fault_with_torque_off_raises_and_is_kept(monkeypatch, reply, error):
    bus, fake = connected_bus(monkeypatch)
    fake.faults[4] = reply
    with pytest.raises(ConnectionError, match=error):
        bus.read_states()
    assert opcodes(fake, 4)[-1] == FAULT_QUERY


def test_an_unanswered_fault_query_stops_the_read(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    sent = len(opcodes(fake, 4))
    fake.ignore[0xFB] = {4}  # the state query is ignored too, but must not be sent
    with pytest.raises(ConnectionError, match="motor 4 did not answer the fault query"):
        bus.read_states()
    assert set(opcodes(fake, 4)[sent:]) == {FAULT_QUERY}


def test_the_fault_flag_raises(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    fake.flags[4] = 0x20
    with pytest.raises(ConnectionError, match="motor 4 reports a fault"):
        bus.read_states()


def test_a_status_without_a_fault_is_not_feedback(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    fake.faults[4] = bytes(7)
    bus._feedback_at["wrist_flex"] -= 1
    with pytest.raises(ConnectionError, match=r"motor feedback \(.*4: 1\d{3}"):
        bus.read_states()


def test_bus_raises_on_stale_feedback(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.read_states()
    # Motor 5 answers fault queries but not state queries: its feedback ages.
    original = fake.send

    def send(msg, timeout=None):
        if msg.arbitration_id != 5 or bytes(msg.data) != bytes([0xFF] * 7 + [0xFB]):
            original(msg, timeout)

    monkeypatch.setattr(fake, "send", send)
    bus.read_states()  # its last feedback is still fresh
    bus._feedback_at["wrist_yaw"] -= 1
    with pytest.raises(ConnectionError, match=r"motor feedback \(.*5: 1\d{3}\.\d ms"):
        bus.read_states()


def test_bus_enables_at_the_hold_position_with_the_hold_gains(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    hold = np.array([0.1, -0.2, 0.3, 0, 0, 0, -0.5])
    bus.enable_torque_at(hold)
    assert bus.enabled and all(fake.enabled.values())
    for motor_id, value in zip(range(1, 8), hold, strict=True):
        mit, enable = fake.frames_to(motor_id)[-2:]
        position, kp, kd = decode_mit(mit)
        assert (position, kp, kd) == pytest.approx(
            (value, bus.hold_kp[motor_id - 1], bus.hold_kd[motor_id - 1]), abs=0.15
        )
        assert is_command(enable, 0xFC)
    bus.disable_torque()
    assert not bus.enabled and not any(fake.enabled.values())


def test_enable_needs_every_motor_to_report_torque_on(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    fake.ignore[0xFC] = {5}  # answers nothing to the enable
    with pytest.raises(ConnectionError, match="motor 5 did not confirm torque on"):
        bus.enable_torque_at(np.zeros(7))
    assert bus.enabled  # motors 1 to 4 have torque
    bus.disable_torque()
    assert not bus.enabled and not any(fake.enabled.values())


def test_a_legacy_motor_reporting_its_mode_is_refused(monkeypatch):
    fake = use_fake_can(monkeypatch)
    del fake.params[3]  # no parameter answers, yet it reports its mode
    bus, fake = connected_bus(monkeypatch, fake)
    assert not bus.has_parameters["elbow_flex"]
    with pytest.raises(
        ConnectionError, match="motor 3 reports its mode but did not answer the run mode read"
    ):
        bus.enable_torque_at(np.zeros(7))


def test_run_modes_are_read_at_once(monkeypatch):
    fake = use_fake_can(monkeypatch)
    for motor_id in range(1, 8):
        fake.make_legacy(motor_id)
    started = time.monotonic()
    bus, fake = connected_bus(monkeypatch, fake)
    assert time.monotonic() - started < 0.5  # two 0.12 s rounds for the whole arm
    assert not any(bus.has_parameters.values())


def test_legacy_firmware_is_confirmed_by_feedback(monkeypatch):
    fake = use_fake_can(monkeypatch)
    fake.make_legacy(3)
    bus, fake = connected_bus(monkeypatch, fake)
    assert [name for name, supported in bus.has_parameters.items() if not supported] == ["elbow_flex"]
    bus.enable_torque_at(np.zeros(7))
    bus.disable_torque()
    assert not bus.enabled


@pytest.mark.parametrize(
    ("change", "unconfirmed"),
    [
        (lambda fake: fake.ignore.update({0xFD: {2}}), 2),  # still reports torque on
        (lambda fake: fake.silent.add(6), 6),
        (lambda fake: fake.faults.update({3: b"\x01\x00\x00\x00"}), 3),  # a fault word is not torque off
    ],
    ids=["torque still on", "no answer", "fault status"],
)
def test_disable_needs_feedback_reporting_torque_off(monkeypatch, change, unconfirmed):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    change(fake)
    with pytest.raises(ConnectionError, match=rf"motors \[{unconfirmed}\] did not confirm torque off"):
        bus.disable_torque()
    assert bus.enabled
    with pytest.raises(ConnectionError, match="did not confirm torque off"):
        bus.disconnect()
    assert fake.closed


def test_bus_reads_command_replies_with_torque_on(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    bus.read_states()
    sent = len(fake.sent)
    fake.positions[1] = 0.5
    command = mit_control.MitCommand(position=0.5, velocity=0.0, kp=60.0, kd=4.0, torque=1.0)
    for name in MOTOR_NAMES[:6]:
        bus.send_mit(name, command)
    bus.send_mit("gripper", mit_control.MitCommand(position=0.0, velocity=0.0, kp=20.0, kd=0.5, torque=0.0))
    states = bus.read_states()
    # The seven commands and one fault query (one motor per read): no other query, every command was answered.
    assert len(fake.sent) == sent + 8
    assert bytes(fake.sent[-1][1]) == mit_bus._FAULT_QUERY
    assert states.position[0] == pytest.approx(0.5, abs=1e-3)
    assert decode_mit(fake.frames_to(1)[-1]) == pytest.approx((0.5, 60.0, 4.0), abs=0.15)  # 12-bit gains


def send_all(bus, position=0.0):
    for name in MOTOR_NAMES:
        bus.send_mit(
            name, mit_control.MitCommand(position=position, velocity=0.0, kp=20.0, kd=0.5, torque=0.0)
        )


def test_fault_words_are_polled_with_torque_on(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    for _ in range(7):  # one motor per read, the one polled longest ago
        send_all(bus)
        bus.read_states()
    assert all(FAULT_QUERY in opcodes(fake, motor_id)[-1:] for motor_id in range(1, 8))
    fake.fault_words[6] = 0x80  # latched, with clean motion replies, as on old firmware
    bus._polled_at = {name: (-math.inf if name == MOTOR_NAMES[5] else math.inf) for name in MOTOR_NAMES}
    send_all(bus)
    bus.read_states()  # polls motor 6
    send_all(bus)
    with pytest.raises(ConnectionError, match="motor 6 reports fault 0x00000080"):
        bus.read_states()


def test_frames_are_spaced(monkeypatch):
    """Old firmware garbles back-to-back frames: every send waits for the frame spacing since the last one."""
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    times = []
    send = fake.send

    def timed(msg, timeout=None):
        times.append(time.perf_counter())
        send(msg, timeout)

    fake.send = timed
    send_all(bus)
    gaps = np.diff(times)
    assert len(gaps) == 6 and gaps.min() >= mit_bus._FRAME_SPACING_S


def test_fault_status_deadline_follows_the_poll_rate():
    """At 25 Hz each motor's fault word comes every 7 ticks (0.28 s); one missing round must not count as stale."""
    bus = new_bus()
    slow = mit_bus.MakerMotorsBus(
        "can0",
        "socketcan",
        MOTOR_NAMES,
        0.25,
        1.0,
        gripper_closing_direction=1,
        hold_kp=[1] * 7,
        hold_kd=[1] * 7,
        control_frequency=25.0,
    )
    assert bus._status_timeout_s == pytest.approx(2 * 0.25 + 0.25)
    assert slow._status_timeout_s == pytest.approx(2 * 7 / 25 + 0.25)


def test_error_frames_are_counted_and_named_in_a_stale_feedback_error(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    with fake.lock:
        fake.replies.extend(
            SimpleNamespace(arbitration_id=0x20000004, data=bytearray(8), is_error_frame=True)
            for _ in range(3)
        )
    send_all(bus)
    bus.read_states()
    assert bus.error_frames == 3
    bus._feedback_at = {}
    with pytest.raises(ConnectionError, match="3 CAN error frames since connect"):
        bus.read_states()


def test_missing_fault_status_raises_with_torque_on(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    fake.ignore[0xFB] = {2}
    bus._fault_checked_at["shoulder_lift"] -= 1
    send_all(bus)
    with pytest.raises(ConnectionError, match=r"fault status \(.*2: 1\d{3}"):
        bus.read_states()


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (b"\x02\x00\x00\x00\x10", "motor 2 reports fault 0x10000000"),
        (feedback_frame(2, 0.0, flags=0x20, mode=2), "motor 2 reports a fault"),
    ],
    ids=["fault status", "fault flag"],
)
def test_bus_raises_on_a_fault_with_torque_on(monkeypatch, reply, error):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    fake.replies.append(SimpleNamespace(arbitration_id=0xFD, data=bytearray(reply)))
    with pytest.raises(ConnectionError, match=error):
        bus.read_states()


def test_replies_count_from_when_they_were_requested(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    send_all(bus)
    bus.read_states()
    send_all(bus)  # answered at once, then read after a long pause
    later = time.monotonic() + 0.3
    monkeypatch.setattr(mit_bus.time, "monotonic", lambda: later)
    with pytest.raises(ConnectionError, match="stale motor feedback"):
        bus.read_states()


def test_unsolicited_replies_are_not_fresh_feedback(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    bus._feedback_at["elbow_flex"] -= 0.3
    fake.replies.append(SimpleNamespace(arbitration_id=0xFD, data=bytearray(feedback_frame(3, 0.0, mode=2))))
    with pytest.raises(ConnectionError, match="3: 3"):
        bus.read_states()


def test_parameter_replies_are_not_feedback(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    send_all(bus)
    # A parameter reply whose first byte aliases motor 5.
    fake.replies.append(
        SimpleNamespace(arbitration_id=0x305, data=bytearray(b"\x05\x70\x00\x00\x01\x00\x00\x00"))
    )
    bus.read_states()


def test_non_finite_commands_are_not_sent(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    sent = len(fake.sent)
    with pytest.raises(ValueError, match="finite"):
        bus.send_mit(
            "shoulder_pan",
            mit_control.MitCommand(position=0.0, velocity=0.0, kp=60.0, kd=4.0, torque=float("nan")),
        )
    with pytest.raises(ValueError, match="finite"):
        bus.enable_torque_at(np.array([0, 0, float("inf"), 0, 0, 0, 0]))
    assert len(fake.sent) == sent


def closing_torque(bus, fake, position_now, velocity_now, target, kd=0.5):
    """Send a gripper command from a measured state; return the sent frame and its closing torque."""
    fake.positions[7], fake.velocities[7] = position_now, velocity_now
    bus.read_states()
    bus.send_mit("gripper", mit_control.MitCommand(position=target, velocity=0.0, kp=20.0, kd=kd, torque=0.0))
    position, kp, sent_kd = decode_mit(fake.frames_to(7)[-1])
    measured = bus.robstride_bus._last_known_states["gripper"]
    torque = kp * (position - math.radians(measured["position"])) - sent_kd * math.radians(
        measured["velocity"]
    )
    return position, sent_kd, torque


@pytest.mark.parametrize(
    ("target", "expected", "kd"),
    [
        (-0.2, -0.45, 0.02),  # closing: capped at 1 N·m / kp past the measured position
        (-0.49, -0.49, 0.5),  # closing within the cap
        (-1.5, -1.5, 0.5),  # opening is not capped
    ],
)
def test_bus_caps_the_gripper_closing_torque(monkeypatch, target, expected, kd):
    bus, fake = connected_bus(monkeypatch)
    position, sent_kd, _ = closing_torque(bus, fake, -0.5, 0.0, target)
    assert (position, sent_kd) == pytest.approx((expected, kd), abs=2e-3)


@pytest.mark.parametrize("velocity", [-2.0, -5.0])
def test_the_gripper_cap_includes_damping(monkeypatch, velocity):
    bus, fake = connected_bus(monkeypatch)
    # 0.04 rad short of the target while opening fast: kp * 0.04 + kd * 2 would be 1.8 N·m.
    _, _, torque = closing_torque(bus, fake, -0.5, velocity, -0.46)
    assert torque <= 1.0 + 0.02


def last_mit(fake, motor_id):
    """Position, kp and kd of the last MIT command sent to a motor."""
    mit = [data for data in fake.frames_to(motor_id) if bytes(data[:6]) != b"\xff" * 6]
    return decode_mit(mit[-1]) if mit else None


def wait_for(condition, timeout_s=2.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and not condition():
        time.sleep(0.01)
    return condition()


def test_control_loop_holds_the_zero_pose_until_the_first_action(tmp_path, monkeypatch):
    fake = use_fake_can(monkeypatch)
    robot = make_robot(tmp_path)
    robot.connect()
    try:
        sent = len(fake.sent)
        assert wait_for(lambda: len(fake.sent) > sent + 50)
        # Every command holds the zero pose, past the shoulder_lift, elbow_flex and gripper limits.
        for motor_id in range(1, 8):
            mit = [decode_mit(d) for d in fake.frames_to(motor_id)[-10:] if bytes(d[:6]) != b"\xff" * 6]
            assert mit and all(position == pytest.approx(0.0, abs=1e-3) for position, _, _ in mit)
        action = dict.fromkeys(robot.action_features, 0.0)
        action["wrist_roll.pos"] = 1.0
        robot.send_action(action)
        assert wait_for(lambda: last_mit(fake, 6)[0] >= math.radians(0.5))
        assert last_mit(fake, 6)[0] <= math.radians(1.0) + 1e-3
        assert last_mit(fake, 2)[1:] == pytest.approx((150.0, 4.5), abs=0.1)
        assert robot.get_observation()["wrist_roll.pos"] == pytest.approx(0.0, abs=0.1)
    finally:
        robot.disconnect()
    assert not any(fake.enabled.values()) and fake.closed


def connected_robot(tmp_path, monkeypatch, **overrides):
    fake = use_fake_can(monkeypatch)
    robot = make_robot(tmp_path, **overrides)
    robot.connect()
    sent = len(fake.sent)
    assert wait_for(lambda: len(fake.sent) > sent + 20)
    return robot, fake


def fault_and_wait(robot, fault):
    fault()
    robot.controller._thread.join(timeout=2)
    assert not robot.controller._thread.is_alive()


def test_a_fault_leaves_a_stiff_hold_at_the_measured_pose_and_a_free_gripper(tmp_path, monkeypatch, caplog):
    robot, fake = connected_robot(tmp_path, monkeypatch)
    fake.positions[2] = -0.2
    fault_and_wait(robot, lambda: fake.faults.update({3: b"\x01\x00\x00\x00"}))
    assert robot.controller._failure is not None
    for motor_id, kp in zip((1, 2, 4, 5, 6), (60, 150, 30, 30, 30), strict=True):
        assert last_mit(fake, motor_id)[1] == pytest.approx(kp, abs=0.15)
    assert last_mit(fake, 2)[0] == pytest.approx(-0.2, abs=1e-3)  # the measured pose, not the command
    assert last_mit(fake, 7)[1:] == (0.0, 0.0)
    assert "elbow_flex got no confirmed hold" in caplog.text
    assert all(fake.enabled.values()) and robot.bus.enabled  # no torque off
    with pytest.raises(ConnectionError, match="stopped"):
        robot.send_action(dict.fromkeys(robot.action_features, 0.0))
    # Can't return, and elbow_flex has no confirmed hold: keeps holding, with CAN open for a retry.
    with pytest.raises(RuntimeError, match="elbow_flex have no confirmed hold; support the arm"):
        robot.disconnect()
    assert all(fake.enabled.values()) and not fake.closed and robot.is_connected
    fake.faults.clear()
    robot.disconnect()  # every motor now confirms the hold: closes CAN, still holding
    assert all(fake.enabled.values()) and fake.closed
    assert "still holding" in caplog.text


def test_the_hold_carries_gravity(tmp_path, monkeypatch):
    fake = use_fake_can(monkeypatch)
    robot = make_robot(tmp_path)
    robot.gravity_model = MagicMock()
    robot.gravity_model.torques.return_value = np.array([0.0, 4.0, 2.0, 0.0, 0.0, 0.0])
    robot.connect()
    time.sleep(0.6)  # past the gravity ease-in
    fault_and_wait(robot, lambda: robot.controller.fault_event.set())
    torque = fake.frames_to(2)[-1]
    t = ((torque[6] & 0xF) << 8) | torque[7]
    assert t / 4095 * 34 - 17 == pytest.approx(4.0, abs=0.02)  # RS02 torque range
    robot.disconnect()


def test_stale_joints_get_no_stiff_hold(tmp_path, monkeypatch, caplog):
    robot, fake = connected_robot(tmp_path, monkeypatch)
    fake.silent.add(5)
    fault_and_wait(robot, lambda: None)
    assert robot.controller._failure is not None
    assert "wrist_yaw got no confirmed hold" in caplog.text
    assert last_mit(fake, 4)[1] == pytest.approx(30, abs=0.15)
    with pytest.raises(RuntimeError, match="wrist_yaw have no confirmed hold"):
        robot.disconnect()
    assert not fake.closed


def test_fault_on_the_other_arm_also_leaves_a_hold(tmp_path, monkeypatch, caplog):
    robot, fake = connected_robot(tmp_path, monkeypatch)
    fault_and_wait(robot, lambda: robot.controller.fault_event.set())
    assert robot.controller._failure is None
    assert last_mit(fake, 2)[1] == pytest.approx(150, abs=0.15) and last_mit(fake, 7)[1:] == (0.0, 0.0)
    assert "got no confirmed hold" not in caplog.text
    robot.disconnect()


def test_fault_turns_torque_off_when_holding_is_switched_off(tmp_path, monkeypatch):
    monkeypatch.setattr(robot_module, "HOLD_WHEN_UNSAFE", False)
    robot, fake = connected_robot(tmp_path, monkeypatch)
    fault_and_wait(robot, lambda: fake.flags.update({3: 0x20}))
    assert not any(fake.enabled.values()) and not robot.bus.enabled
    robot.disconnect()


def test_stop_sends_no_hold(tmp_path, monkeypatch):
    robot, fake = connected_robot(tmp_path, monkeypatch)
    robot.disconnect()
    assert all(is_command(fake.frames_to(motor_id)[-1], 0xFD) for motor_id in range(1, 8))


@pytest.mark.parametrize("start", [None, [0, -0.26, 0.41, 0, 0, 0, 0]], ids=["at rest", "at hover"])
def test_a_failed_enable_holds(tmp_path, monkeypatch, start):
    robot = make_robot(tmp_path, initial_position_deg=None)
    mock_hardware(robot, monkeypatch)
    if start is not None:
        robot.bus.read_states.return_value = mit_control.MotorStates(
            position=np.asarray(start, dtype=float), velocity=np.zeros(7), torque=np.zeros(7)
        )
    robot.bus.enabled = True
    robot.bus.enable_torque_at.side_effect = ConnectionError("motor 5 did not confirm torque on")
    with pytest.raises(ConnectionError, match="did not confirm torque on"):
        robot.connect()
    robot.bus.disable_torque.assert_not_called()
    robot.bus.send_confirmed.assert_called()
    robot.bus.disconnect.assert_called_once_with(release=False)


def test_a_fault_holds_even_if_a_stop_was_requested(robot):
    bus = energized(robot)
    bus.read_states.side_effect = ConnectionError("motor 3 reports fault 0x00000001")
    robot.controller._stop.clear()
    robot.controller.fault_event.set()
    robot.controller._stop.set()  # a noninteractive disconnect, racing the worker
    robot.controller._run()
    bus.send_confirmed.assert_called_once()


def test_the_hold_carries_full_gravity_even_during_the_ease_in(robot, caplog):
    bus = energized(robot)
    robot.gravity_model = MagicMock()
    robot.gravity_model.torques.return_value = np.array([0.0, 4.0, 2.0, 0.0, 0.0, 0.0])
    robot._gravity_level = 0.2
    robot.controller.hold_measured_pose()
    hold = bus.send_confirmed.call_args.args[0]
    assert (hold["shoulder_lift"].torque, hold["elbow_flex"].torque) == pytest.approx((4.0, 2.0))
    robot.gravity_model.torques.side_effect = RuntimeError("placo failed")
    robot.controller.hold_measured_pose()
    assert "gravity model failed" in caplog.text


def test_connect_reads_each_motors_fault_word_right_before_its_feedback(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    commands = [
        (motor_id, (data[6], data[7]))
        for motor_id, data in fake.sent
        if motor_id < 0x100 and bytes(data[:6]) == b"\xff" * 6
    ]
    assert commands == [(m, query) for m in range(1, 8) for query in (FAULT_QUERY, STATE_QUERY)]


def test_a_malformed_status_is_not_a_clean_fault_word(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    fake.faults[4] = b""  # a one-byte reply: the motor ID alone
    with pytest.raises(ConnectionError, match="motor 4 did not answer the fault query"):
        bus.read_states()


def test_a_late_tracking_reply_cannot_confirm_torque_off(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    fake.delay[2] = 1  # the reply to the next command arrives after the torque off
    send_all(bus)
    bus.disable_torque()
    assert not bus.enabled and not fake.enabled[2] and bus.torque_unknown == []


def test_legacy_torque_off_is_reported_unknown(monkeypatch, caplog):
    fake = use_fake_can(monkeypatch)
    fake.make_legacy(3)
    bus, fake = connected_bus(monkeypatch, fake)
    bus.enable_torque_at(np.zeros(7))
    fake.delay[3] = 1
    send_all(bus)
    bus.disable_torque()
    assert bus.torque_unknown == ["elbow_flex"]
    assert "elbow_flex, whose firmware can't confirm it" in caplog.text


def test_a_dropped_torque_off_reply_is_retried(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    fake.drop[4] = 1
    bus.disable_torque()
    assert not bus.enabled and not any(fake.enabled.values())


def test_a_failed_send_does_not_skip_the_other_motors(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    fake.send_errors.add(3)
    with pytest.raises(ConnectionError, match=r"motors \[3\] did not confirm torque off"):
        bus.disable_torque()
    assert [motor_id for motor_id, on in fake.enabled.items() if on] == [3]
    hold = {name: mit_control.MitCommand(0.0, 0.0, 20.0, 0.5, 0.0) for name in MOTOR_NAMES}
    fake.enabled.update(dict.fromkeys(range(1, 8), True))
    assert bus.send_confirmed(hold) == ["elbow_flex"]


def test_reordered_replies_are_matched_by_motor(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    fake.positions.update({1: 0.1, 2: -0.2})
    send_all(bus)
    with fake.lock:
        fake.replies.rotate(1)
    states = bus.read_states()
    assert states.position[:2] == pytest.approx([0.1, -0.2], abs=1e-3)


def test_the_hold_reads_each_motor_fresh(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    fake.positions[2] = -0.3
    fake.fault_words[5] = 0x1
    states, fresh = bus.read_each()
    assert states.position[1] == pytest.approx(-0.3, abs=1e-3)
    assert fresh.tolist() == [True, True, True, True, False, True, True]


def test_a_late_reply_to_an_earlier_command_cannot_confirm_a_hold(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    fake.delay[2] = 1  # the tracking reply arrives only after the hold is sent
    send_all(bus)
    bus.read_states()
    fake.drop[2] = 3  # and the hold itself is never answered
    hold = {"shoulder_lift": mit_control.MitCommand(0.0, 0.0, 150.0, 4.5, 0.0)}
    assert bus.send_confirmed(hold) == ["shoulder_lift"]
    fake.drop.clear()
    clock = time.monotonic
    monkeypatch.setattr(
        mit_bus.time, "monotonic", lambda: clock() + 0.3
    )  # the unanswered holds count as lost
    send_all(bus)
    bus.read_states()
    assert bus.send_confirmed(hold) == []


def test_one_failed_read_does_not_abort_the_hold_reads(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    fake.send_errors.add(5)
    _, fresh = bus.read_each()
    assert fresh.tolist() == [True, True, True, True, False, True, True]


def test_an_unconfirmed_hold_is_tried_again(robot, caplog):
    bus = energized(robot)
    bus.send_confirmed.side_effect = [["elbow_flex"], []]
    assert robot.controller.hold_measured_pose() == []
    assert list(bus.send_confirmed.call_args.args[0]) == ["elbow_flex"]  # only the unconfirmed motor again
    assert "no confirmed hold" not in caplog.text


def test_every_clearing_read_follows_a_fault_query(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    sent = len(opcodes(fake, 4))
    original, dropped = fake.send, []

    def send(msg, timeout=None):  # the first state query to motor 4 goes unanswered
        if msg.arbitration_id == 4 and bytes(msg.data) == bytes([0xFF] * 7 + [0xFB]) and not dropped:
            dropped.append(msg)
            fake.sent.append((4, bytes(msg.data)))
            return
        original(msg, timeout)

    monkeypatch.setattr(fake, "send", send)
    bus.read_states()
    assert opcodes(fake, 4)[sent:] == [FAULT_QUERY, STATE_QUERY, FAULT_QUERY, STATE_QUERY]


def test_the_clearing_read_needs_a_fault_word_asked_after_the_drain(monkeypatch):
    """A query sent before the drain is forgotten, so its late reply can't authorize the fault-clearing read."""
    bus, fake = connected_bus(monkeypatch)
    sent = len(opcodes(fake, 4))
    stale = time.monotonic()
    bus._pending_status["wrist_flex"].append(stale)  # a query from before the drain
    bus.read_states()
    assert stale not in bus._pending_status["wrist_flex"]
    assert opcodes(fake, 4)[sent:] == [FAULT_QUERY, STATE_QUERY]


def test_the_return_replaces_the_last_target_even_when_the_pose_reads_as_start(robot):
    """An action sent just before disconnect, with no feedback since, must not survive the return."""
    targets = []
    start = np.zeros(7)
    robot.controller = SimpleNamespace(
        latest=lambda: SimpleNamespace(position=start.copy()), set_target=lambda t: targets.append(t.copy())
    )
    assert robot._move_to(start)
    assert targets and np.allclose(targets[-1][:6], start[:6])


def test_a_silent_gripper_does_not_count_as_an_unconfirmed_hold(tmp_path, monkeypatch, caplog):
    """The gripper is sent a limp command; only the arm joints need a confirmed hold."""
    caplog.set_level(logging.INFO)
    robot, fake = connected_robot(tmp_path, monkeypatch)
    fake.silent.add(7)
    fault_and_wait(robot, lambda: None)
    assert "got no confirmed hold" not in caplog.text
    assert "the gripper didn't confirm its limp command" in caplog.text
    assert last_mit(fake, 2)[1] == pytest.approx(150, abs=0.15)


def test_each_command_waits_for_its_reply_before_the_next_frame(monkeypatch):
    """All motors reply on the host ID: a command's reply is in before the next frame goes out, and a silent motor
    costs at most the reply wait."""
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    fake.positions[3] = 0.4
    command = mit_control.MitCommand(position=0.4, velocity=0.0, kp=20.0, kd=0.5, torque=0.0)
    bus.send_mit("elbow_flex", command)
    assert bus._require_connected()._last_known_states["elbow_flex"]["position"] == pytest.approx(
        math.degrees(0.4), abs=0.1
    )
    fake.silent.add(5)
    started = time.monotonic()
    bus.send_mit("wrist_yaw", command)
    assert time.monotonic() - started < mit_bus._REPLY_WAIT_S + 0.01


def test_a_fault_seen_while_waiting_for_a_reply_is_raised_by_the_next_read(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.enable_torque_at(np.zeros(7))
    fake.flags[4] = mit_bus._FAULT_FLAG
    send_all(bus)
    with pytest.raises(ConnectionError, match="motor 4 reports a fault"):
        bus.read_states()
