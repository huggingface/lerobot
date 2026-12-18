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
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from lerobot.robots import make_robot_from_config
from lerobot.robots.maker_follower import (
    MakerFollower,
    MakerFollowerConfig,
    MakerFollowerRobotConfig,
    maker_follower as robot_module,
    mit_bus,
)
from lerobot.robots.maker_follower.config_maker_follower import MAKER_FEATURE_NAMES, MOTOR_NAMES
from lerobot.robots.yam_follower import mit_control
from tests.mocks.mock_maker import (
    FakeMotorBridge,
    attach_bus,
    make_ready,
    mark_running,
    mock_bus,
    mock_hardware,
    raw_states,
    use_fake_bridge,
    without_hardware_packages,
)


def make_robot(tmp_path, **overrides):
    config = {
        "id": "test",
        "calibration_dir": tmp_path,
        "port": "can0",
        "gravity_compensation": False,
        **overrides,
    }
    robot = MakerFollower(MakerFollowerRobotConfig(**config))
    ROBOTS.append(robot)
    return robot


ROBOTS: list[MakerFollower] = []


@pytest.fixture(autouse=True)
def no_hardware_packages(monkeypatch):
    """Build robots without the maker extra; their hardware is mocked. A robot a test leaves connected is marked
    disconnected afterwards, so its destructor doesn't run a disconnect during a later test."""
    without_hardware_packages(monkeypatch)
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


def test_construction_requires_motorbridge(tmp_path, monkeypatch):
    def require_package(name, extra, **kwargs):
        raise ImportError(f"{name} is missing; install lerobot[{extra}]")

    monkeypatch.setattr(robot_module, "require_package", require_package)
    with pytest.raises(ImportError, match=r"motorbridge is missing; install lerobot\[maker\]"):
        make_robot(tmp_path)


def test_construction_requires_a_motorbridge_with_robstride_mit(tmp_path, monkeypatch):
    monkeypatch.setattr(robot_module, "require_robstride_mit", mit_bus.require_robstride_mit)
    monkeypatch.setattr(mit_bus, "MotorBridgeController", type("OldMotorBridge", (), {}), raising=False)
    with pytest.raises(ImportError, match=r"RobStride MIT motors \(`Controller.add_robstride_mit_motor`\)"):
        make_robot(tmp_path)


def test_factory_builds_the_follower(tmp_path):
    config = MakerFollowerRobotConfig(port="can0", calibration_dir=tmp_path, gravity_compensation=False)
    assert isinstance(make_robot_from_config(config), MakerFollower)


def test_arm_params_come_from_the_sdk_profile(robot):
    arm = robot_module.maker_arm_params(robot.config)
    np.testing.assert_allclose(arm.kp, [60, 150, 90, 30, 30, 30])
    np.testing.assert_allclose(arm.kd, [4, 4.5, 3, 2, 2, 2])
    # The range reaches the zero pose, just past these limits, so a freshly zeroed arm is held there.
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
        ({"kp": [1.0] * 5}, "kp must contain six values"),
        ({"float_kd": [0.1] * 7}, "float_kd must contain six values"),
        ({"gravity_factors": [1.0, -1.0, 1.0, 1.0, 1.0, 1.0]}, "gravity_factors must not be negative"),
        (
            {"gravity_factors": [1.0, float("nan"), 1.0, 1.0, 1.0, 1.0]},
            "gravity_factors must not be negative",
        ),
        ({"idle_mode": "float", "gravity_compensation": False}, "needs gravity_compensation"),
        ({"max_tracking_error_deg": -1.0}, "max_tracking_error_deg must be positive"),
        ({"max_joint_speed_deg_s": 0.0}, "max_joint_speed_deg_s must be positive"),
        ({"max_gripper_speed": -1.0}, "max_gripper_speed must be positive"),
        ({"control_frequency": 0.0}, "control_frequency must be positive"),
        ({"control_frequency": float("inf")}, "control_frequency must be positive"),
        ({"return_speed_deg_s": 0.0}, "return_speed_deg_s must be positive or null"),
        ({"return_speed_deg_s": float("nan")}, "return_speed_deg_s must be positive or null"),
        ({"feedback_timeout_s": 0.0}, "feedback_timeout_s must be positive"),
        ({"feedback_timeout_s": float("nan")}, "feedback_timeout_s must be positive"),
        ({"command_timeout_s": -1.0}, "command_timeout_s must be positive"),
        ({"initial_tolerance_deg": 0.0}, "initial_tolerance_deg must be positive"),
        ({"initial_position_deg": [0.0] * 5}, "initial_position_deg must contain six values"),
        ({"gripper_torque_limit_nm": 0.0}, "gripper_torque_limit_nm must be positive"),
        ({"gripper_hold_torque_nm": 0.2}, "gripper_hold_torque_nm must be at least 0.3"),
        ({"gripper_hold_torque_nm": float("nan")}, "gripper_hold_torque_nm must be at least 0.3"),
        ({"initial_position_deg": [0, 0, float("nan"), 0, 0, 0]}, "initial_position_deg must be finite"),
        ({"initial_position_deg": [0, float("inf"), 0, 0, 0, 0]}, "initial_position_deg must be finite"),
        ({"gripper_kp": 0.0}, "gripper_kp must be positive"),
        ({"gripper_kp": float("nan")}, "gripper_kp must be positive"),
        ({"gripper_kd": -0.1}, "gripper_kd must not be negative"),
        ({"gripper_kd": float("inf")}, "gripper_kd must not be negative"),
        ({"kp": [60, 150, -90, 30, 30, 30]}, "kp must not be negative"),
        ({"kp": [60, 150, float("nan"), 30, 30, 30]}, "kp must not be negative"),
        ({"kd": [4, 4.5, 3, 2, 2, float("inf")]}, "kd must not be negative"),
        ({"float_kd": [0.1, 0.1, 0.1, -0.1, 0.1, 0.1]}, "float_kd must not be negative"),
        (
            {"coulomb_friction": [0.1, float("nan"), 0.1, 0.1, 0.1, 0.1]},
            "coulomb_friction must not be negative",
        ),
        ({"rs02_position_range_rad": 12.0}, "rs02_position_range_rad must be one of"),
    ],
)
def test_config_rejects_unsafe_values(overrides, error):
    with pytest.raises(ValueError, match=error):
        MakerFollowerRobotConfig(port="can0", **overrides)
    with pytest.raises(ValueError, match=error):
        MakerFollowerConfig(port="can0", **overrides)


def test_config_accepts_no_return_and_no_initial_position():
    config = MakerFollowerRobotConfig(
        port="can0", return_speed_deg_s=None, initial_position_deg=None, gripper_hold_torque_nm=0.3
    )
    assert config.return_speed_deg_s is None and config.initial_position_deg is None


@pytest.mark.parametrize("use_degrees", [True, False])
def test_actions_are_converted_and_clipped_to_the_limits(robot, use_degrees):
    robot.config.use_degrees = use_degrees
    action = ready(robot)
    action["shoulder_pan.pos"] = math.degrees(0.2) if use_degrees else 0.2
    action["wrist_flex.pos"] = 1000.0
    sent = robot.send_action(action)
    wrist = math.radians(104.0)
    gripper = 2.5 / 96  # the gripper's closing limit
    # shoulder_lift and elbow_flex keep the zero pose, just past their limits.
    np.testing.assert_allclose(robot.controller._target, [0.2, 0, 0, wrist, 0, 0, gripper])
    assert sent["gripper.pos"] == pytest.approx(gripper * 100 if use_degrees else gripper)
    assert sent["wrist_flex.pos"] == pytest.approx(104.0 if use_degrees else wrist)
    assert (sent["shoulder_lift.pos"], sent["elbow_flex.pos"]) == (0.0, 0.0)


def test_actions_past_the_zero_pose_are_clipped_to_it(robot):
    action = ready(robot)
    action["shoulder_lift.pos"], action["elbow_flex.pos"] = 4.0, -4.0
    sent = robot.send_action(action)
    assert (sent["shoulder_lift.pos"], sent["elbow_flex.pos"]) == (0.0, 0.0)
    action["shoulder_lift.pos"], action["elbow_flex.pos"] = -200.0, 300.0
    sent = robot.send_action(action)
    assert (sent["shoulder_lift.pos"], sent["elbow_flex.pos"]) == pytest.approx((-175.3, 236.1))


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


def test_connect_starts_control_and_calibrate_changes_nothing(robot, monkeypatch, tmp_path):
    mock_hardware(robot, monkeypatch)
    robot.connect()
    assert robot.is_calibrated and robot.controller.active
    robot.calibrate()
    assert robot.controller.active
    robot.bus.disable_torque.assert_not_called()
    robot.disconnect()
    assert not any(tmp_path.iterdir())  # no calibration file


def test_initial_position_check_names_the_far_joints(robot, monkeypatch):
    mock_hardware(robot, monkeypatch)
    states = raw_states()
    states.position[1] = math.radians(-360)  # a whole turn off
    robot.bus.read_states.return_value = states
    with pytest.raises(ValueError, match=r"shoulder_lift at -360.0"):
        robot.connect()
    robot.bus.enable_torque_at.assert_not_called()
    robot.bus.disconnect.assert_called_once()


def test_default_start_tolerance_is_the_release_tolerance(robot, monkeypatch):
    """An arm that connects with the defaults is close enough to its zero pose for disconnect to release it."""
    assert robot.config.initial_tolerance_deg == robot_module.REST_TOLERANCE_DEG == 5.0
    mock_hardware(robot, monkeypatch)
    states = raw_states()
    states.position[2] = math.radians(6.0)
    robot.bus.read_states.return_value = states
    with pytest.raises(ValueError, match=r"elbow_flex at 6.0"):
        robot.connect()
    robot.bus.enable_torque_at.assert_not_called()


@pytest.mark.parametrize(("elbow_deg", "warns"), [(4.0, False), (10.7, True)])
def test_a_start_outside_the_release_tolerance_warns(tmp_path, monkeypatch, caplog, elbow_deg, warns):
    robot = make_robot(tmp_path, initial_tolerance_deg=11.5)
    mock_hardware(robot, monkeypatch)
    states = raw_states()
    states.position[2] = math.radians(elbow_deg)
    robot.bus.read_states.return_value = states
    robot.connect()
    assert (
        "disconnecting turns torque off only if every joint is then measured still" in caplog.text
    ) == warns


class FakeClock:
    now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


# Standard deviation of each arm joint's velocity feedback, in degrees per second, measured on a Maker Arm that
# didn't move; the RS02 joints read up to 12.
VELOCITY_NOISE_DEG_S = (1.98, 4.43, 5.58, 1.84, 2.16, 1.91)
POSITION_NOISE_DEG = 0.02


def returning_controller(robot, monkeypatch, *, follows=True, drift_deg_s=0.0, noisy=False):
    """Make the running controller's measured position jump to each target, or stay put; return the targets.

    The return runs on a fake clock, while the controller's own health check sees no time pass. Every state read
    is a fresh measurement. Once at rest, elbow_flex drifts at `drift_deg_s`; `noisy` adds the feedback noise of a
    real arm that doesn't move.
    """
    targets, reads = [], iter(range(1, 10_000))
    clock, rng = FakeClock(), np.random.default_rng(0)

    def set_target(target):
        targets.append(target.copy())
        if follows:
            robot.controller.state = state_at(target)

    def sample():
        state = robot.controller.state
        position, velocity = state.position.copy(), np.zeros(7)
        position[2] += math.radians(drift_deg_s) * clock.now
        velocity[2] = math.radians(drift_deg_s)
        if noisy:
            position[:6] += np.radians(rng.uniform(-POSITION_NOISE_DEG, POSITION_NOISE_DEG, 6))
            velocity[:6] += np.radians(rng.normal(0.0, VELOCITY_NOISE_DEG_S))
        states = mit_control.MotorStates(position, velocity, state.torque.copy())
        return states, np.ones(7, dtype=bool), dict.fromkeys(MOTOR_NAMES, next(reads))

    robot.controller.set_target = set_target
    if isinstance(robot.bus, MagicMock):
        robot.bus.sample.side_effect = sample
    monkeypatch.setattr(robot_module, "time", clock)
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


def disconnect_held(robot, where=""):
    """Disconnect an arm that can't be released: it reports that it is left holding."""
    with pytest.raises(RuntimeError, match=f"still holding {where}with torque on") as error:
        robot.disconnect()
    assert "cut motor power" in str(error.value)


def assert_held(robot, bus, caplog, reason):
    assert reason in caplog.text
    bus.read_each.assert_called()  # a stiff hold at the measured pose
    bus.disconnect.assert_called_once_with(release=False)
    bus.disable_torque.assert_not_called()
    assert not robot.is_connected and not robot.controller.active


def test_blocked_return_keeps_holding(robot, monkeypatch, caplog):
    bus = energized(robot)
    robot.controller.state = state_at([0, 0, 1.0, 0, 0, 0, 0])
    returning_controller(robot, monkeypatch, follows=False)
    disconnect_held(robot)
    assert_held(robot, bus, caplog, "did not reach its start pose")


def test_arm_blocked_6_degrees_from_zero_keeps_holding(robot, monkeypatch, caplog):
    bus = energized(robot)
    robot.controller.state = state_at([0, 0, math.radians(6), 0, 0, 0, 0])
    returning_controller(robot, monkeypatch, follows=False)
    disconnect_held(robot)
    assert_held(robot, bus, caplog, "did not reach its start pose")


@pytest.mark.parametrize("seed", range(20))
def test_velocity_feedback_noise_on_a_still_arm_does_not_block_torque_off(robot, monkeypatch, caplog, seed):
    bus = energized(robot, REST)
    returning_controller(robot, monkeypatch, noisy=True)
    noise = np.random.default_rng(seed)
    sample = bus.sample.side_effect

    def noisy_sample():
        states, fresh, counts = sample()
        states.velocity[:6] = np.radians(noise.normal(0.0, VELOCITY_NOISE_DEG_S))
        states.velocity[2] = math.radians(noise.choice([-12.0, 12.0]))  # elbow_flex at its 95th percentile
        return states, fresh, counts

    bus.sample.side_effect = noisy_sample
    robot.disconnect()
    bus.disconnect.assert_called_once_with(release=True)
    assert "not verified" not in caplog.text and not robot.is_connected


def test_torque_goes_off_only_after_the_settle_window(robot, monkeypatch):
    bus = energized(robot)
    returning_controller(robot, monkeypatch)
    clock = robot_module.time
    bus.disconnect.side_effect = lambda release: setattr(clock, "released_at", clock.now)
    robot.disconnect()
    assert bus.sample.call_count >= robot_module._SETTLED_SAMPLES
    # The return is done after one period; the arm is then watched for the whole window.
    assert clock.released_at >= robot_module._SETTLED_WINDOW_S
    assert clock.released_at < robot_module._SETTLE_TIMEOUT_S


@pytest.mark.parametrize("drift_deg_s", [1.5, -1.5, 5.0, 30.0, -30.0])
@pytest.mark.parametrize("noisy", [False, True])
def test_moving_arm_keeps_holding_at_its_start(robot, monkeypatch, caplog, drift_deg_s, noisy):
    """A joint that moves near the zero pose, even slower than the velocity feedback can show, isn't released."""
    bus = energized(robot)
    returning_controller(robot, monkeypatch, drift_deg_s=drift_deg_s, noisy=noisy)
    disconnect_held(robot, "at its start pose ")
    assert_held(robot, bus, caplog, "not verified still")


def test_an_arm_that_comes_to_rest_is_released(robot, monkeypatch):
    bus = energized(robot)
    returning_controller(robot, monkeypatch)
    clock, sample = robot_module.time, bus.sample.side_effect
    stops_at = 0.8

    def settling_sample():
        states, fresh, counts = sample()
        states.position[2] = math.radians(3.0 * max(0.0, 1 - clock.now / stops_at))
        return states, fresh, counts

    bus.sample.side_effect = settling_sample
    bus.disconnect.side_effect = lambda release: setattr(clock, "released_at", clock.now)
    robot.disconnect()
    bus.disconnect.assert_called_once_with(release=True)
    assert clock.released_at >= stops_at + robot_module._SETTLED_WINDOW_S - 0.1


def test_a_gap_in_the_replies_restarts_the_settle_window(robot, monkeypatch, caplog):
    """Samples from before a gap longer than the feedback timeout don't count: the arm may have moved since."""
    bus = energized(robot)
    returning_controller(robot, monkeypatch)
    clock, sample = robot_module.time, bus.sample.side_effect
    last = {}

    def gappy_sample():
        # Replies arrive for 0.2 s, stop for 0.4 s, and so on: never for a whole window.
        if clock.now % 0.6 < 0.2 or not last:
            last["sample"] = sample()
        return last["sample"]

    bus.sample.side_effect = gappy_sample
    disconnect_held(robot, "at its start pose ")
    assert_held(robot, bus, caplog, "not verified still")


@pytest.mark.parametrize("flaw", ["stale", "nan"])
def test_a_joint_without_a_usable_reading_is_not_released(robot, monkeypatch, caplog, flaw):
    bus = energized(robot)
    returning_controller(robot, monkeypatch)
    sample = bus.sample.side_effect

    def flawed_sample():
        states, fresh, counts = sample()
        if flaw == "stale":
            fresh[3] = False  # too old, faulted or without torque
        else:
            states.position[3] = float("nan")
        return states, fresh, counts

    bus.sample.side_effect = flawed_sample
    disconnect_held(robot, "at its start pose ")
    assert_held(robot, bus, caplog, "not verified still")


def test_an_arm_held_outside_the_rest_tolerance_is_not_released(robot, monkeypatch, caplog):
    """Still, and within the return tolerance of its start pose, but further than 5 degrees from zero."""
    bus = energized(robot, REST)
    robot.controller.state = state_at([0, 0, math.radians(5.5), 0, 0, 0, 0])
    returning_controller(robot, monkeypatch, follows=False)
    robot.config.return_speed_deg_s = None
    disconnect_held(robot, "at its start pose ")
    assert_held(robot, bus, caplog, "not verified still")


def test_an_arm_started_outside_the_rest_tolerance_is_released_once_it_rests_within_it(tmp_path, monkeypatch):
    """The start check is widened: the arm starts 6 degrees from zero and comes to rest at 4, within the return
    tolerance of its start pose."""
    robot = make_robot(tmp_path, initial_tolerance_deg=11.5)
    bus = energized(robot, [0, 0, math.radians(6), 0, 0, 0, 0])
    robot.controller.state = state_at([0, 0, math.radians(4), 0, 0, 0, 0])
    returning_controller(robot, monkeypatch, follows=False)
    robot.disconnect()
    bus.disconnect.assert_called_once_with(release=True)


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
    disconnect_held(robot, "at its start pose ")
    np.testing.assert_allclose(targets[-1][:6], start[:6])
    assert_held(robot, bus, caplog, "not verified still at its folded zero pose")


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
    disconnect_held(robot)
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
    disconnect_held(robot, "at its start pose ")
    assert_held(robot, bus, caplog, "not verified still")


@pytest.mark.parametrize("flaw", ["moved", "stale", "nan"])
def test_a_flaw_while_another_joint_has_not_replied_restarts_the_settle_window(robot, monkeypatch, flaw):
    """shoulder_pan skips a few replies, for less than the feedback timeout. Meanwhile elbow_flex moves a degree
    and returns, or has no usable reading: the polls from before don't count toward the release."""
    bus = energized(robot)
    returning_controller(robot, monkeypatch)
    clock, sample = robot_module.time, bus.sample.side_effect
    paused_from, paused_until = 0.2, 0.26
    assert paused_until - paused_from < robot.config.feedback_timeout_s
    last = {}

    def lagging_sample():
        states, fresh, counts = sample()
        if not paused_from <= clock.now < paused_until:
            last["shoulder_pan"] = counts["shoulder_pan"]
            return states, fresh, counts
        counts["shoulder_pan"] = last["shoulder_pan"]
        if flaw == "moved":
            states.position[2] = math.radians(1.0)
        elif flaw == "stale":
            fresh[2] = False
        else:
            states.position[2] = float("nan")
        return states, fresh, counts

    bus.sample.side_effect = lagging_sample
    bus.disconnect.side_effect = lambda release: setattr(clock, "released_at", clock.now)
    robot.disconnect()
    bus.disconnect.assert_called_once_with(release=True)
    assert clock.released_at >= paused_until + robot_module._SETTLED_WINDOW_S - 0.03


def test_a_fault_on_the_last_settle_sample_keeps_holding(robot, monkeypatch, caplog):
    """The other arm of a bimanual robot faults while this arm's own readings stay good."""
    bus = energized(robot)
    returning_controller(robot, monkeypatch)
    clock, sample = robot_module.time, bus.sample.side_effect
    first = {}

    def sample_with_a_late_fault():
        result = sample()
        if clock.now - first.setdefault("at", clock.now) >= robot_module._SETTLED_WINDOW_S:
            robot.controller.fault_event.set()
        return result

    bus.sample.side_effect = sample_with_a_late_fault
    disconnect_held(robot, "at its start pose ")
    assert_held(robot, bus, caplog, "got a fault while it was verified")


def test_a_fault_while_the_controller_stops_keeps_holding(robot, monkeypatch, caplog):
    bus = energized(robot)
    returning_controller(robot, monkeypatch)
    stop_thread = robot.controller.stop_thread

    def fault_then_stop(*args, **kwargs):
        robot.controller.fault_event.set()
        stop_thread(*args, **kwargs)

    robot.controller.stop_thread = fault_then_stop
    disconnect_held(robot, "at its start pose ")
    assert_held(robot, bus, caplog, "got a fault after it was verified")


@pytest.mark.parametrize("flaw", ["left rest", "moved", "stale", "nan", "late"])
def test_a_flaw_while_the_controller_stops_keeps_holding(robot, monkeypatch, caplog, flaw):
    """The control thread's last cycle runs after the last settle poll: the feedback it leaves shows the arm
    outside the rest tolerance or moved within it, isn't usable, or the thread took too long to stop."""
    bus = energized(robot)
    returning_controller(robot, monkeypatch)
    clock, sample = robot_module.time, bus.sample.side_effect
    stop_thread = robot.controller.stop_thread

    def flawed_sample():
        states, fresh, counts = sample()
        if flaw == "left rest":
            states.position[2] = math.radians(robot_module.REST_TOLERANCE_DEG + 1.0)
        elif flaw == "moved":
            states.position[2] = math.radians(0.4)
        elif flaw == "stale":
            fresh[2] = False
        elif flaw == "nan":
            states.position[2] = float("nan")
        return states, fresh, counts

    def stop_after_a_last_cycle(*args, **kwargs):
        stop_thread(*args, **kwargs)
        bus.sample.side_effect = flawed_sample
        if flaw == "late":
            clock.now += robot.config.feedback_timeout_s + 0.01

    robot.controller.stop_thread = stop_after_a_last_cycle
    disconnect_held(robot, "at its start pose ")
    assert_held(robot, bus, caplog, "did not stay verified at its folded zero pose while its control stopped")


def test_travel_within_the_allowance_while_the_controller_stops_is_released(robot, monkeypatch):
    bus = energized(robot)
    returning_controller(robot, monkeypatch)
    sample, stop_thread = bus.sample.side_effect, robot.controller.stop_thread

    def nudged_sample():
        states, fresh, counts = sample()
        states.position[2] = math.radians(0.2)
        return states, fresh, counts

    def stop_after_a_last_cycle(*args, **kwargs):
        stop_thread(*args, **kwargs)
        bus.sample.side_effect = nudged_sample

    robot.controller.stop_thread = stop_after_a_last_cycle
    robot.disconnect()
    bus.disconnect.assert_called_once_with(release=True)


@pytest.mark.parametrize(("measured", "released"), [(REST, True), ([0, 0, 1.0, 0, 0, 0, 0], False)])
def test_without_a_return_torque_goes_off_only_at_rest(tmp_path, monkeypatch, measured, released):
    robot = make_robot(tmp_path, return_speed_deg_s=None)
    bus = energized(robot, REST)
    robot.controller.state = state_at(measured)
    targets = returning_controller(robot, monkeypatch)
    if released:
        robot.disconnect()
    else:
        disconnect_held(robot)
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


# The motors bus, on a fake MotorBridge.


def new_bus(**overrides):
    config = {
        "port": "can0",
        "feedback_timeout_s": 0.25,
        "gripper_torque_limit_nm": 1.0,
        "gripper_closing_direction": 1,
        "hold_kp": [60, 150, 90, 30, 30, 30, 20],
        "hold_kd": [4, 4.5, 3, 2, 2, 2, 0.5],
    }
    return mit_bus.MakerMotorsBus(**{**config, **overrides})


def connected_bus(monkeypatch, fake=None):
    fake = use_fake_bridge(monkeypatch, fake)
    bus = new_bus()
    bus.connect()
    return bus, fake


def enabled_bus(monkeypatch, fake=None):
    bus, fake = connected_bus(monkeypatch, fake)
    bus.enable_torque_at(np.zeros(7))
    return bus, fake


def send_all(bus, position=0.0):
    for name in MOTOR_NAMES:
        bus.send_mit(
            name, mit_control.MitCommand(position=position, velocity=0.0, kp=20.0, kd=0.5, torque=0.0)
        )


HOLD = {name: mit_control.MitCommand(0.0, 0.0, 20.0, 0.5, 0.0) for name in MOTOR_NAMES}


def test_bus_opens_motorbridge_and_maps_the_motor_models(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    assert fake.channel == "can0"
    models = ["rs-00", "rs-02", "rs-02", "rs-00", "rs-00", "rs-00", "rs-00"]
    assert fake.added == [
        (motor_id, 0xFD, model) for motor_id, model in zip(range(1, 8), models, strict=True)
    ]
    assert all(bus.has_parameters.values()) and bus.legacy_motors == []
    handles = list(fake.handles.values())
    bus.disconnect()
    assert fake.closed and all(handle.closed for handle in handles)
    assert not fake.frames(kind="disable")  # torque was never on


def test_commands_need_a_connection():
    with pytest.raises(RuntimeError, match="can0 bus is not connected"):
        new_bus().enable_torque_at(np.zeros(7))


def test_reconnecting_closes_the_earlier_devices(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    earlier = list(fake.handles.values())
    bus.connect()
    assert all(handle.closed for handle in earlier)
    assert not any(handle.closed for handle in fake.handles.values())


def test_connect_reads_each_motors_fault_word_right_before_its_feedback(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    frames = [frame[:2] for frame in fake.sent if frame[0] != "run_mode"]
    assert frames == [(kind, name) for name in MOTOR_NAMES for kind in ("fault_query", "clear")]


def test_connect_checks_faults_before_clearing_anything(monkeypatch):
    fake = use_fake_bridge(monkeypatch)
    fake.fault_words["wrist_flex"] = 0x4000
    bus = new_bus()
    with pytest.raises(ConnectionError, match="motor 4 reports fault 0x00004000"):
        bus.connect()
    assert "clear" not in fake.kinds("wrist_flex")  # the fault was not cleared
    assert fake.closed and bus.motorbridge_controller is None


@pytest.mark.parametrize(
    ("setup", "error"),
    [
        (lambda fake: fake.silent.add("elbow_flex"), "motor 3 did not answer the fault query"),
        (lambda fake: fake.motors["shoulder_lift"].update(enabled=True), "motor 2 already has torque on"),
        (lambda fake: fake.run_modes.update(wrist_yaw=1), "motor 5 is in run mode 1"),
    ],
    ids=["missing motor", "torque left on", "not in MIT mode"],
)
def test_connect_refuses_motors_it_cannot_drive_safely(monkeypatch, setup, error):
    fake = use_fake_bridge(monkeypatch)
    setup(fake)
    bus = new_bus()
    with pytest.raises(ConnectionError, match=error):
        bus.connect()
    assert fake.closed and bus.motorbridge_controller is None
    assert not fake.frames(kind="enable") and not fake.frames(kind="mit")


def test_bus_reads_radians_with_torque_off(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    fake.motors["shoulder_lift"]["position"], fake.motors["elbow_flex"]["torque"] = -1.0, 2.0
    states = bus.read_states()
    assert states.position[1] == -1.0 and states.torque[2] == 2.0
    assert fake.kinds("wrist_flex")[-2:] == ["fault_query", "clear"]


def test_a_fault_with_torque_off_raises_and_is_kept(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    fake.fault_words["wrist_flex"] = 0x1
    with pytest.raises(ConnectionError, match="motor 4 reports fault 0x00000001"):
        bus.read_states()
    assert fake.kinds("wrist_flex")[-1] == "fault_query"


def test_an_unanswered_fault_query_stops_the_read(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    sent = len(fake.kinds("wrist_flex"))
    fake.ignore["fault_query"] = {"wrist_flex"}
    with pytest.raises(ConnectionError, match="motor 4 did not answer the fault query"):
        bus.read_states()
    assert set(fake.kinds("wrist_flex")[sent:]) == {"fault_query"}


def test_a_fault_word_from_before_the_drain_does_not_allow_the_clearing_read(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    sent = len(fake.kinds("wrist_flex"))
    fake.queue.append(("wrist_flex", "fault", (0, False)))  # the late answer to an earlier query
    fake.ignore["fault_query"] = {"wrist_flex"}
    with pytest.raises(ConnectionError, match="motor 4 did not answer the fault query"):
        bus.read_states()
    assert "clear" not in fake.kinds("wrist_flex")[sent:]


def test_every_clearing_read_follows_a_fault_query(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    sent = len(fake.kinds("wrist_flex"))
    original, dropped = fake.send, []

    def send(kind, name, *values):  # the first feedback request to motor 4 goes unanswered
        if (kind, name) == ("clear", "wrist_flex") and not dropped:
            dropped.append(kind)
            fake.sent.append((kind, name))
            return
        original(kind, name, *values)

    monkeypatch.setattr(fake, "send", send)
    bus.read_states()
    assert fake.kinds("wrist_flex")[sent:] == ["fault_query", "clear", "fault_query", "clear"]


def test_the_fault_flag_raises(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    fake.motors["wrist_flex"]["fault_flag"] = True
    with pytest.raises(ConnectionError, match="motor 4 reports a fault"):
        bus.read_states()


def test_bus_raises_on_stale_feedback(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    fake.ignore["clear"] = {"wrist_yaw"}  # answers fault queries only: its feedback ages
    bus.read_states()  # its last feedback is still fresh
    fake.age("wrist_yaw", 1.0)
    with pytest.raises(ConnectionError, match=r"stale motor feedback \(.*5: 1\d{3}\.\d ms"):
        bus.read_states()


def test_a_bus_that_never_goes_quiet_fails_the_read(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    poll = fake.poll_feedback_once

    def poll_with_another_sender():
        fake.queue.append(("shoulder_pan", "state", fake.state("shoulder_pan")))
        poll()

    monkeypatch.setattr(fake, "poll_feedback_once", poll_with_another_sender)
    with pytest.raises(ConnectionError, match="didn't go quiet"):
        bus.read_states()


def test_bus_enables_at_the_hold_position_with_the_hold_gains(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    hold = np.array([0.1, -0.2, 0.3, 0, 0, 0, -0.5])
    bus.enable_torque_at(hold)
    assert bus.enabled and all(fake.enabled())
    for i, name in enumerate(MOTOR_NAMES):
        assert fake.kinds(name)[-2:] == ["mit", "enable"]
        assert fake.frames(name, "mit")[-1][2:] == (hold[i], 0.0, bus.hold_kp[i], bus.hold_kd[i], 0.0)
    bus.disable_torque()
    assert not bus.enabled and not any(fake.enabled()) and bus.torque_unknown == []
    bus.disable_torque()  # nothing more to send
    assert all(fake.kinds(name).count("disable") == 1 for name in MOTOR_NAMES)


def test_enable_needs_every_motor_to_report_torque_on(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    fake.ignore["enable"] = {"wrist_yaw"}
    with pytest.raises(ConnectionError, match="motor 5 did not confirm torque on"):
        bus.enable_torque_at(np.zeros(7))
    assert bus.enabled  # motors 1 to 4 have torque
    assert len(fake.frames("wrist_yaw", "enable")) == mit_bus._ATTEMPTS
    bus.disable_torque()
    assert not bus.enabled and not any(fake.enabled())


def test_enable_needs_the_preload_answered(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    fake.ignore["mit"] = {"elbow_flex"}
    with pytest.raises(ConnectionError, match="motor 3 did not answer"):
        bus.enable_torque_at(np.zeros(7))
    assert not fake.frames("elbow_flex", "enable")


def test_a_fault_at_enable_is_refused(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    fake.motors["wrist_flex"]["fault_flag"] = True
    with pytest.raises(ConnectionError, match="motor 4 reports a fault"):
        bus.enable_torque_at(np.zeros(7))


@pytest.mark.parametrize(
    "setup",
    [
        lambda fake: None,
        lambda fake: fake.motors["wrist_flex"].update(enabled=True),
        lambda fake: (
            fake.legacy_fault_format.add("wrist_flex"),
            fake.motors["wrist_flex"].update(enabled=True),
        ),
    ],
    ids=["torque off", "torque on", "five-byte fault word but a status"],
)
def test_a_current_motor_whose_run_mode_replies_are_lost_is_not_taken_for_legacy(monkeypatch, setup):
    """Without its run mode a motor's torque state goes unchecked, so it must answer like legacy firmware."""
    fake = use_fake_bridge(monkeypatch)
    del fake.run_modes["wrist_flex"]  # both parameter reads go unanswered; the fault query is answered
    setup(fake)
    bus = new_bus()
    with pytest.raises(
        ConnectionError, match="motor 4 did not answer the run mode read, but its other replies"
    ):
        bus.connect()
    assert fake.kinds("wrist_flex").count("run_mode") == 2
    assert not fake.frames(kind="mit") and not fake.frames(kind="enable")
    assert fake.closed and bus.motorbridge_controller is None


def test_legacy_firmware_is_confirmed_by_feedback_and_its_torque_off_is_unknown(monkeypatch, caplog):
    fake = use_fake_bridge(monkeypatch)
    fake.make_legacy("wrist_flex")
    bus, fake = enabled_bus(monkeypatch, fake)
    assert bus.legacy_motors == ["wrist_flex"]
    assert fake.kinds("wrist_flex").count("run_mode") == 2  # asked again before it counts as legacy
    send_all(bus)
    bus.read_states()
    assert bus.send_confirmed(HOLD) == []
    bus.disable_torque()
    assert not bus.enabled and bus.torque_unknown == ["wrist_flex"]
    assert "wrist_flex, whose firmware can't confirm it" in caplog.text


def test_a_legacy_motor_that_reports_its_mode_once_enabled_is_refused(monkeypatch):
    fake = use_fake_bridge(monkeypatch)
    fake.make_legacy("wrist_flex")
    bus, fake = connected_bus(monkeypatch, fake)
    fake.reports_status.add("wrist_flex")
    with pytest.raises(
        ConnectionError, match="motor 4 reports its mode but did not answer the run mode read"
    ):
        bus.enable_torque_at(np.zeros(7))


def test_rs02_position_range_must_be_a_known_one():
    with pytest.raises(ValueError, match="rs02_position_range_rad must be one of"):
        new_bus(rs02_position_range_rad=12.0)


@pytest.mark.parametrize(("position_range", "model"), [(12.57, "rs-02"), (12.5, "rs-02-p12.5")])
def test_legacy_rs02_firmware_is_opened_with_the_model_of_its_position_range(
    monkeypatch, position_range, model
):
    """The other RS02, on current firmware, keeps ±12.57 rad whatever the option says."""
    fake = use_fake_bridge(monkeypatch)
    fake.make_legacy("elbow_flex")
    bus = new_bus(rs02_position_range_rad=position_range)
    bus.connect()
    assert fake.added[-7:] == [
        (1, 0xFD, "rs-00"),
        (2, 0xFD, "rs-02"),
        (3, 0xFD, model),
        *((motor_id, 0xFD, "rs-00") for motor_id in range(4, 8)),
    ]
    assert bus.legacy_motors == ["elbow_flex"]
    assert not fake.frames(kind="mit") and not fake.frames(kind="enable")
    bus.enable_torque_at(np.zeros(7))
    assert all(fake.enabled())


def test_a_legacy_arm_waits_for_each_run_mode_once(monkeypatch):
    """The bus reopens with the ±12.5 rad model; the motors that didn't report their run mode aren't asked again,
    and are still checked for the replies of firmware that can't."""
    fake = FakeMotorBridge()
    for name in MOTOR_NAMES:
        fake.make_legacy(name)
    use_fake_bridge(monkeypatch, fake)
    bus = new_bus(rs02_position_range_rad=12.5)
    bus.connect()
    assert len(fake.added) == 14
    assert [len(fake.frames(name, "run_mode")) for name in MOTOR_NAMES] == [2] * 7
    assert [len(fake.frames(name, "fault_query")) for name in MOTOR_NAMES] == [2] * 7
    assert bus.legacy_motors == list(MOTOR_NAMES)
    fake.sent.clear()
    bus.connect()  # a new connection asks again
    assert [len(fake.frames(name, "run_mode")) for name in MOTOR_NAMES] == [2] * 7


def test_a_motor_that_stops_answering_like_legacy_firmware_is_refused_after_the_reopen(monkeypatch):
    fake = use_fake_bridge(monkeypatch)
    fake.make_legacy("elbow_flex")
    bus = new_bus(rs02_position_range_rad=12.5)
    opens = []
    check = bus._check_motors

    def check_motors():
        opens.append(len(fake.added))
        if len(opens) == 2:
            fake.legacy_fault_format.discard("elbow_flex")
        check()

    monkeypatch.setattr(bus, "_check_motors", check_motors)
    with pytest.raises(
        ConnectionError, match="motor 3 did not answer the run mode read, but its other replies"
    ):
        bus.connect()
    assert fake.closed and not fake.frames(kind="enable")


def test_legacy_rs02_firmware_needs_its_position_range(monkeypatch):
    """RS02 firmware up to 0.2.2.11 maps ±12.5 rad, later firmware ±12.57, and neither reports its version."""
    fake = use_fake_bridge(monkeypatch)
    fake.make_legacy("elbow_flex")
    bus = new_bus()
    with pytest.raises(ConnectionError, match="motor 3 is an RS02 on firmware older than 0.2.3.32"):
        bus.connect()
    assert not fake.frames(kind="mit") and not fake.frames(kind="enable") and fake.closed


def test_current_rs02_firmware_ignores_the_position_range(monkeypatch):
    fake = use_fake_bridge(monkeypatch)
    new_bus(rs02_position_range_rad=12.5).connect()
    assert [model for _, _, model in fake.added] == [
        "rs-00",
        "rs-02",
        "rs-02",
        "rs-00",
        "rs-00",
        "rs-00",
        "rs-00",
    ]


@pytest.mark.parametrize(
    ("state", "error"),
    [
        ({"warning": True}, r"motor 7 \(gripper\) reports a warning"),
        ({"temperature": 55.0}, r"motor 7 \(gripper\) is at 55.0 °C; it must be below 55 °C"),
    ],
    ids=["warning", "overtemperature"],
)
def test_a_gripper_warning_or_overtemperature_stops_control(monkeypatch, state, error):
    bus, fake = enabled_bus(monkeypatch)
    fake.motors["gripper"]["temperature"] = 54.9  # above the enable limit, below the stop limit
    send_all(bus)
    bus.read_states()
    fake.motors["gripper"].update(state)
    send_all(bus)
    with pytest.raises(ConnectionError, match=error):
        bus.read_states()


@pytest.mark.parametrize(
    ("state", "error"),
    [
        ({"warning": True}, r"motor 7 \(gripper\) reports a warning"),
        ({"temperature": 45.0}, r"motor 7 \(gripper\) is at 45.0 °C; it must be below 45 °C"),
    ],
    ids=["warning", "too hot to enable"],
)
def test_a_gripper_warning_or_a_hot_gripper_refuses_the_enable(monkeypatch, state, error):
    bus, fake = connected_bus(monkeypatch)
    fake.motors["gripper"].update(state)
    bus.read_states()
    with pytest.raises(ConnectionError, match=error):
        bus.enable_torque_at(np.zeros(7))
    assert not fake.frames(kind="enable") and not any(fake.enabled())
    bus.disable_torque()
    fake.motors["gripper"].update(warning=False, temperature=44.9)
    bus.read_states()
    bus.enable_torque_at(np.zeros(7))
    assert all(fake.enabled())


@pytest.mark.parametrize(
    ("state", "error"),
    [
        ({"temperature": 50.0}, r"motor 7 \(gripper\) is at 50.0 °C; it must be below 45 °C"),
        ({"warning": True}, r"motor 7 \(gripper\) reports a warning"),
        ({"fault_flag": True}, "motor 7 reports a fault"),
    ],
    ids=["too hot to enable", "warning", "fault flag"],
)
def test_the_gripper_is_not_enabled_when_its_hold_reply_is_unfit(monkeypatch, state, error):
    """The cached sample is fine; the reply to the hold command, right before the enable, is not."""
    bus, fake = connected_bus(monkeypatch)
    bus.read_states()
    assert fake.handles["gripper"].state.t_rotor == 30.0
    fake.motors["gripper"].update(state)
    with pytest.raises(ConnectionError, match=error):
        bus.enable_torque_at(np.zeros(7))
    assert fake.kinds("gripper")[-1] == "mit"
    assert not fake.frames(kind="enable") and not any(fake.enabled())  # no motor, not only the gripper


def test_an_arm_motor_is_not_enabled_when_its_hold_reply_flags_a_fault(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    bus.read_states()
    fake.motors["elbow_flex"]["fault_flag"] = True
    with pytest.raises(ConnectionError, match="motor 3 reports a fault"):
        bus.enable_torque_at(np.zeros(7))
    assert not fake.frames("elbow_flex", "enable")


def test_a_warning_or_heat_on_an_arm_joint_is_not_a_fault(monkeypatch):
    """Only the gripper has these limits in the maker-arm SDK's profile."""
    bus, fake = enabled_bus(monkeypatch)
    fake.motors["elbow_flex"].update(warning=True, temperature=70.0)
    send_all(bus)
    bus.read_states()
    assert bus.send_confirmed(HOLD) == []


@pytest.mark.parametrize(
    ("change", "unconfirmed"),
    [
        (lambda fake: fake.stuck.add("shoulder_lift"), 2),  # still reports torque on
        (lambda fake: fake.silent.add("wrist_roll"), 6),
        (lambda fake: fake.send_errors.add("elbow_flex"), 3),
    ],
    ids=["torque still on", "no answer", "send fails"],
)
def test_disable_needs_feedback_reporting_torque_off(monkeypatch, change, unconfirmed):
    bus, fake = enabled_bus(monkeypatch)
    change(fake)
    with pytest.raises(ConnectionError, match=rf"motors \[{unconfirmed}\] did not confirm torque off"):
        bus.disable_torque()
    assert bus.enabled
    # The other motors were still sent their torque off.
    assert fake.enabled().count(True) == 1
    with pytest.raises(ConnectionError, match="did not confirm torque off"):
        bus.disconnect()
    assert fake.closed


def test_a_late_tracking_reply_cannot_confirm_torque_off(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    fake.delay["shoulder_lift"] = 1  # the reply to the next command arrives after the torque off
    send_all(bus)
    fake.drop["shoulder_lift"] = 1  # whose own reply is lost
    bus.disable_torque()
    assert len(fake.frames("shoulder_lift", "disable")) == 2
    assert not bus.enabled and not any(fake.enabled()) and bus.torque_unknown == []


def test_a_dropped_torque_off_reply_is_retried(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    fake.drop["wrist_flex"] = 1
    bus.disable_torque()
    assert not bus.enabled and not any(fake.enabled())


def test_disconnect_without_release_closes_can_with_torque_on(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    bus.disconnect(release=False)
    assert fake.closed and all(fake.enabled()) and not fake.frames(kind="disable")


def test_bus_reads_command_replies_with_torque_on(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    bus.read_states()
    sent = len(fake.sent)
    fake.motors["shoulder_pan"]["position"] = 0.5
    command = mit_control.MitCommand(position=0.5, velocity=0.0, kp=60.0, kd=4.0, torque=1.0)
    for name in MOTOR_NAMES[:6]:
        bus.send_mit(name, command)
    bus.send_mit("gripper", mit_control.MitCommand(position=0.0, velocity=0.0, kp=20.0, kd=0.5, torque=0.0))
    states = bus.read_states()
    # The seven commands and one fault query (one motor per read): no other query, every command was answered.
    assert len(fake.sent) == sent + 8 and fake.sent[-1][0] == "fault_query"
    assert states.position[0] == 0.5
    assert fake.frames("shoulder_pan", "mit")[-1][2:] == (0.5, 0.0, 60.0, 4.0, 1.0)


def test_each_command_waits_for_its_reply_before_the_next_frame(monkeypatch):
    """All motors reply on the host ID: a command's reply is in before the next frame goes out, and a silent motor
    costs at most the reply wait."""
    bus, fake = enabled_bus(monkeypatch)
    fake.motors["elbow_flex"]["position"] = 0.4
    command = mit_control.MitCommand(position=0.4, velocity=0.0, kp=20.0, kd=0.5, torque=0.0)
    bus.send_mit("elbow_flex", command)
    assert fake.handles["elbow_flex"].state.pos == 0.4 and not fake.queue
    fake.silent.add("wrist_yaw")
    started = time.monotonic()
    bus.send_mit("wrist_yaw", command)
    assert time.monotonic() - started < mit_bus._REPLY_WAIT_S + 0.01


def test_fault_words_are_polled_with_torque_on(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    asked = {name: len(fake.frames(name, "fault_query")) for name in MOTOR_NAMES}
    for _ in range(7):  # one motor per read, the one polled longest ago
        send_all(bus)
        bus.read_states()
    assert all(len(fake.frames(name, "fault_query")) == asked[name] + 1 for name in MOTOR_NAMES)
    send_all(bus)
    bus.read_states()
    assert (
        sum(len(fake.frames(name, "fault_query")) - asked[name] for name in MOTOR_NAMES) == 7
    )  # none due yet
    fake.fault_words["wrist_roll"] = 0x80  # latched, with clean motion replies, as on old firmware
    bus._polled_at = {name: (-math.inf if name == "wrist_roll" else math.inf) for name in MOTOR_NAMES}
    send_all(bus)
    with pytest.raises(ConnectionError, match="motor 6 reports fault 0x00000080"):
        bus.read_states()


def test_fault_status_deadline_follows_the_poll_rate():
    """At 25 Hz each motor's fault word comes every 7 ticks (0.28 s); one missing round must not count as stale."""
    assert new_bus()._fault_timeout_s == pytest.approx(2 * 0.25 + 0.25)
    assert new_bus(control_frequency=25.0)._fault_timeout_s == pytest.approx(2 * 7 / 25 + 0.25)


def test_missing_fault_status_raises_with_torque_on(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    fake.ignore["fault_query"] = {"shoulder_lift"}
    fake.age("shoulder_lift", 1.0, "fault")
    send_all(bus)
    with pytest.raises(ConnectionError, match=r"stale fault status \(.*2: 1\d{3}"):
        bus.read_states()


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        (
            lambda fake: fake.queue.append(("shoulder_lift", "fault", (0x10000000, False))),
            "motor 2 reports fault 0x10000000",
        ),
        (lambda fake: fake.motors["shoulder_lift"].update(fault_flag=True), "motor 2 reports a fault"),
        (
            lambda fake: fake.motors["shoulder_lift"].update(enabled=False),
            "motor 2 unexpectedly has torque off",
        ),
    ],
    ids=["fault word", "fault flag", "torque lost"],
)
def test_bus_raises_on_a_fault_with_torque_on(monkeypatch, fault, error):
    bus, fake = enabled_bus(monkeypatch)
    fault(fake)
    send_all(bus)
    with pytest.raises(ConnectionError, match=error):
        bus.read_states()


def test_old_feedback_fails_with_torque_on(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    send_all(bus)
    bus.read_states()
    fake.silent.add("elbow_flex")
    fake.age("elbow_flex", 0.3)
    with pytest.raises(ConnectionError, match=r"stale motor feedback \(.*3: 3\d{2}\.\d ms"):
        bus.read_states()
    _, fresh, _ = bus.sample()
    assert fresh.tolist() == [True, True, False, True, True, True, True]


# Every frame that makes a motor produce torque follows feedback that passes `_require_fit`.


def intercept(monkeypatch, fake, kind, name, action, times=1):
    """Run `action(fake)` instead of the usual handling for the first `times` `kind` frames sent to `name`;
    the frames are still listed in `fake.sent`. `action` returns whether the motor answers with its state."""
    original, left = fake.send, [times]

    def send(sent_kind, sent_name, *values):
        if (sent_kind, sent_name) != (kind, name) or not left[0]:
            return original(sent_kind, sent_name, *values)
        left[0] -= 1
        fake.sent.append((sent_kind, sent_name, *values))
        if action(fake):
            fake.queue.append((sent_name, "state", fake.state(sent_name)))

    monkeypatch.setattr(fake, "send", send)


@pytest.mark.parametrize(
    ("name", "state", "error"),
    [
        ("gripper", {"temperature": 50.0}, r"motor 7 \(gripper\) is at 50.0 °C; it must be below 45 °C"),
        ("gripper", {"warning": True}, r"motor 7 \(gripper\) reports a warning"),
        ("gripper", {"fault_flag": True}, "motor 7 reports a fault"),
        ("elbow_flex", {"fault_flag": True}, "motor 3 reports a fault"),
    ],
    ids=["hot gripper", "gripper warning", "gripper fault", "arm fault"],
)
def test_an_enable_is_not_retried_after_an_unfit_reply(monkeypatch, name, state, error):
    """The hold reply is fine; the reply to the first enable reports torque still off, and the unfit state."""
    bus, fake = connected_bus(monkeypatch)
    intercept(monkeypatch, fake, "enable", name, lambda fake: fake.motors[name].update(state) or True)
    with pytest.raises(ConnectionError, match=error):
        bus.enable_torque_at(np.zeros(7))
    assert len(fake.frames(name, "enable")) == 1 and not fake.motors[name]["enabled"]


def test_an_enable_is_retried_after_a_fit_reply_that_reports_torque_off(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    intercept(monkeypatch, fake, "enable", "gripper", lambda fake: True)
    bus.enable_torque_at(np.zeros(7))
    assert fake.kinds("gripper")[-3:] == ["mit", "enable", "enable"] and all(fake.enabled())


@pytest.mark.parametrize(
    ("after_timeout", "enables", "error"),
    [
        (lambda fake: None, 2, None),
        (lambda fake: fake.motors["gripper"].update(temperature=50.0), 1, "it must be below 45 °C"),
        (lambda fake: fake.motors["gripper"].update(warning=True), 1, "reports a warning"),
        (lambda fake: fake.motors["gripper"].update(fault_flag=True), 1, "motor 7 reports a fault"),
        (lambda fake: fake.silent.add("gripper"), 1, "motor 7 did not confirm torque on"),
    ],
    ids=["fit", "hot", "warning", "fault", "silent"],
)
def test_an_enable_without_a_reply_is_retried_only_after_new_fit_feedback(
    monkeypatch, after_timeout, enables, error
):
    """After an unanswered enable the hold command is sent again, and its reply decides."""
    bus, fake = connected_bus(monkeypatch)
    intercept(monkeypatch, fake, "enable", "gripper", lambda fake: after_timeout(fake) and False)
    if error is None:
        bus.enable_torque_at(np.zeros(7))
        assert fake.kinds("gripper")[-4:] == ["mit", "enable", "mit", "enable"]
        assert fake.motors["gripper"]["enabled"]
    else:
        with pytest.raises(ConnectionError, match=error):
            bus.enable_torque_at(np.zeros(7))
        assert not fake.motors["gripper"]["enabled"]
    assert len(fake.frames("gripper", "enable")) == enables


def test_an_enable_whose_reply_was_lost_is_confirmed_by_the_next_feedback(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    intercept(
        monkeypatch, fake, "enable", "gripper", lambda fake: fake.motors["gripper"].update(enabled=True)
    )
    bus.enable_torque_at(np.zeros(7))
    assert len(fake.frames("gripper", "enable")) == 1 and fake.kinds("gripper")[-1] == "mit"


def test_a_legacy_motor_is_not_confirmed_by_the_reply_to_a_hold_command(monkeypatch):
    """Its feedback has no torque state, so only a reply to the enable itself counts."""
    fake = use_fake_bridge(monkeypatch)
    fake.make_legacy("wrist_flex")
    bus, fake = connected_bus(monkeypatch, fake)
    fake.ignore["enable"] = {"wrist_flex"}
    with pytest.raises(ConnectionError, match="motor 4 did not confirm torque on"):
        bus.enable_torque_at(np.zeros(7))
    assert fake.kinds("wrist_flex")[-6:] == ["enable", "mit"] * mit_bus._ATTEMPTS


def test_no_motor_is_enabled_unless_every_hold_reply_is_fit(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    fake.motors["wrist_roll"]["fault_flag"] = True
    with pytest.raises(ConnectionError, match="motor 6 reports a fault"):
        bus.enable_torque_at(np.zeros(7))
    assert not fake.frames(kind="enable") and not any(fake.enabled())
    assert not fake.frames("gripper", "mit")  # stopped at the first unfit reply


@pytest.mark.parametrize(
    ("name", "change", "error"),
    [
        (
            "elbow_flex",
            lambda fake: fake.age("elbow_flex", 0.3),
            r"motor 3 last sent feedback 3\d{2}\.\d ms ago",
        ),
        (
            "elbow_flex",
            lambda fake: fake.handles["elbow_flex"].state.__setattr__("fault_code", 1),
            "motor 3 reports",
        ),
        (
            "gripper",
            lambda fake: fake.handles["gripper"].state.__setattr__("fault_code", 2),
            "reports a warning",
        ),
        (
            "gripper",
            lambda fake: fake.handles["gripper"].state.__setattr__("t_rotor", 55.0),
            "must be below 55 °C",
        ),
    ],
    ids=["stale", "fault flag", "gripper warning", "gripper overtemperature"],
)
def test_a_command_is_not_sent_with_torque_on_to_a_motor_whose_feedback_is_unfit(
    monkeypatch, name, change, error
):
    bus, fake = enabled_bus(monkeypatch)
    send_all(bus)
    sent = len(fake.sent)
    change(fake)
    with pytest.raises(ConnectionError, match=error):
        bus.send_mit(name, HOLD[name])
    assert len(fake.sent) == sent


def test_a_hold_is_not_sent_again_once_a_reply_flags_a_fault(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    sent = len(fake.frames("elbow_flex", "mit"))
    fake.motors["elbow_flex"]["fault_flag"] = True  # the cached feedback is still clean
    assert bus.send_confirmed({"elbow_flex": HOLD["elbow_flex"]}) == ["elbow_flex"]
    assert len(fake.frames("elbow_flex", "mit")) == sent + 1


def test_a_hot_gripper_still_gets_the_command_that_frees_it(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    fake.motors["gripper"].update(warning=True, temperature=60.0)
    send_all(bus)
    limp = {"gripper": mit_control.MitCommand(0.0, 0.0, 0.0, 0.0, 0.0)}
    assert bus.send_confirmed(limp) == []
    assert fake.frames("gripper", "mit")[-1][2:] == (0.0, 0.0, 0.0, 0.0, 0.0)


def test_reconnecting_an_arm_that_holds_sends_nothing_that_produces_torque(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    sent = len(fake.sent)
    with pytest.raises(ConnectionError, match="motor 1 already has torque on"):
        bus.connect()
    assert {frame[0] for frame in fake.sent[sent:]} <= {"run_mode", "fault_query", "clear"}
    assert not bus.enabled
    with pytest.raises(RuntimeError, match="not connected"):
        bus.enable_torque_at(np.zeros(7))


def test_torque_off_is_sent_whatever_the_feedback(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    for name in MOTOR_NAMES:
        fake.motors[name].update(fault_flag=True, warning=True, temperature=90.0)
        fake.age(name, 1.0)
    bus.disable_torque()
    assert not any(fake.enabled()) and not bus.enabled


@pytest.mark.parametrize(
    "answers", [True, False], ids=["enable reply", "hold reply after a lost enable reply"]
)
@pytest.mark.parametrize(
    ("state", "error"),
    [
        ({"temperature": 50.0}, r"motor 7 \(gripper\) is at 50.0 °C; it must be below 45 °C"),
        ({"warning": True}, r"motor 7 \(gripper\) reports a warning"),
    ],
    ids=["hot", "warning"],
)
def test_feedback_that_reports_torque_on_does_not_confirm_an_unfit_gripper(
    monkeypatch, answers, state, error
):
    bus, fake = connected_bus(monkeypatch)

    def enable(fake):
        fake.motors["gripper"].update(state, enabled=True)
        return answers

    intercept(monkeypatch, fake, "enable", "gripper", enable)
    with pytest.raises(ConnectionError, match=error):
        bus.enable_torque_at(np.zeros(7))
    assert len(fake.frames("gripper", "enable")) == 1
    assert len(fake.frames("gripper", "mit")) == (1 if answers else 2)
    bus.disable_torque()
    assert not any(fake.enabled())


@pytest.mark.parametrize(
    ("state", "error"),
    [
        ({"temperature": 50.0}, r"motor 7 \(gripper\) is at 50.0 °C; it must be below 45 °C"),
        ({"warning": True}, r"motor 7 \(gripper\) reports a warning"),
    ],
    ids=["hot", "warning"],
)
def test_a_legacy_gripper_known_to_be_unfit_gets_no_hold_command(monkeypatch, state, error):
    """Its firmware can't tell that another session left it on, and it would act on the hold command."""
    fake = use_fake_bridge(monkeypatch)
    fake.make_legacy("gripper")
    bus, fake = connected_bus(monkeypatch, fake)
    fake.motors["gripper"].update(state, enabled=True)
    bus.read_states()
    with pytest.raises(ConnectionError, match=error):
        bus.enable_torque_at(np.zeros(7))
    assert not fake.frames("gripper", "mit") and not fake.frames(kind="enable")


def test_a_hold_is_not_sent_again_to_a_motor_whose_feedback_went_stale(monkeypatch):
    bus, fake = connected_bus(monkeypatch)
    intercept(monkeypatch, fake, "mit", "gripper", lambda fake: fake.age("gripper", 1.0))
    with pytest.raises(ConnectionError, match="motor 7 last sent feedback"):
        bus.enable_torque_at(np.zeros(7))
    assert len(fake.frames("gripper", "mit")) == 1 and not fake.frames(kind="enable")


@pytest.mark.parametrize(
    "command",
    [
        mit_control.MitCommand(0.0, 0.0, 5.0, 0.0, 0.0),
        mit_control.MitCommand(0.0, 0.0, 0.0, 0.2, 0.0),
        mit_control.MitCommand(0.0, 0.0, 0.0, 0.0, 0.1),
    ],
    ids=["stiffness", "damping", "torque"],
)
@pytest.mark.parametrize("state", [{"temperature": 60.0}, {"warning": True}], ids=["hot", "warning"])
def test_a_hot_gripper_gets_no_confirmed_command_that_produces_torque(monkeypatch, command, state):
    bus, fake = enabled_bus(monkeypatch)
    fake.motors["gripper"].update(state)
    send_all(bus)
    sent = len(fake.frames("gripper", "mit"))
    assert bus.send_confirmed({"gripper": command}) == ["gripper"]
    assert len(fake.frames("gripper", "mit")) == sent


def test_torque_off_goes_to_every_motor_when_feedback_can_not_be_read(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)

    def no_snapshot():
        raise OSError("CAN receive failed")

    monkeypatch.setattr(bus.motors["shoulder_pan"], "get_state_snapshot", no_snapshot)
    with pytest.raises(ConnectionError, match=r"motors \[1\] did not confirm torque off"):
        bus.disable_torque()
    assert [len(fake.frames(name, "disable")) for name in MOTOR_NAMES] == [
        mit_bus._ATTEMPTS,
        1,
        1,
        1,
        1,
        1,
        1,
    ]
    assert not any(fake.enabled()) and bus.enabled


@pytest.mark.parametrize(
    ("kind", "holds", "enables"),
    [("mit", 3, 0), ("enable", 7, 3)],
    ids=["between two hold commands", "between two enables"],
)
def test_a_fault_signalled_while_torque_turns_on_stops_the_frames_left(monkeypatch, kind, holds, enables):
    """The third motor's frame is answered as usual; the other arm of a bimanual robot faults right then."""
    bus, fake = connected_bus(monkeypatch)

    def answer_then_fault(fake):
        fake.motors["elbow_flex"]["enabled"] = kind == "enable"
        bus.fault_event.set()
        return True

    intercept(monkeypatch, fake, kind, "elbow_flex", answer_then_fault)
    with pytest.raises(ConnectionError, match="a fault was signalled while turning torque on"):
        bus.enable_torque_at(np.zeros(7))
    assert [frame[1] for frame in fake.frames(kind="mit")] == list(MOTOR_NAMES[:holds])
    assert [frame[1] for frame in fake.frames(kind="enable")] == list(MOTOR_NAMES[:enables])


@pytest.mark.parametrize("answers", [True, False], ids=["torque off reply", "no reply"])
def test_a_fault_signalled_after_an_enable_stops_its_retry(monkeypatch, answers):
    bus, fake = connected_bus(monkeypatch)
    intercept(monkeypatch, fake, "enable", "gripper", lambda fake: bus.fault_event.set() or answers)
    with pytest.raises(ConnectionError, match="a fault was signalled while turning torque on"):
        bus.enable_torque_at(np.zeros(7))
    assert len(fake.frames("gripper", "enable")) == 1 and len(fake.frames("gripper", "mit")) == 1


def test_a_signalled_fault_leaves_the_hold_and_torque_off_available(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    bus.fault_event.set()
    assert bus.send_confirmed(HOLD) == []
    bus.disable_torque()
    assert not any(fake.enabled()) and not bus.enabled


def test_the_controller_does_not_enable_after_a_fault(tmp_path, monkeypatch):
    """Not on this arm, nor on the other arm of a bimanual robot, which shares the fault event."""
    fake = use_fake_bridge(monkeypatch)
    robot = make_robot(tmp_path)
    robot.connect_bus()
    robot.controller.fault_event.set()
    with pytest.raises(ConnectionError, match="can't start after a fault; reconnect first"):
        robot.controller.start()
    assert not fake.frames(kind="mit") and not fake.frames(kind="enable")


def test_sample_counts_feedback_without_asking(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    sent = len(fake.sent)
    _, fresh, before = bus.sample()
    assert fresh.all() and len(fake.sent) == sent
    bus.send_mit("elbow_flex", HOLD["elbow_flex"])
    _, _, after = bus.sample()
    assert {name for name in MOTOR_NAMES if after[name] > before[name]} == {"elbow_flex"}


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
    assert len(fake.sent) == sent and not bus.enabled


def closing_torque(bus, fake, position_now, velocity_now, target, kd=0.5):
    """Send a gripper command from a measured state; return its position, damping and closing torque."""
    fake.motors["gripper"].update(position=position_now, velocity=velocity_now)
    bus.read_states()
    bus.send_mit("gripper", mit_control.MitCommand(position=target, velocity=0.0, kp=20.0, kd=kd, torque=0.0))
    sent = fake.last_mit("gripper")
    torque = sent.kp * (sent.position - position_now) - sent.kd * velocity_now
    return sent.position, sent.kd, torque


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
    assert (position, sent_kd) == pytest.approx((expected, kd))


@pytest.mark.parametrize("velocity", [-2.0, -5.0])
def test_the_gripper_cap_includes_damping(monkeypatch, velocity):
    bus, fake = connected_bus(monkeypatch)
    # 0.04 rad short of the target while opening fast: kp * 0.04 + kd * 2 would be 1.8 N·m.
    _, _, torque = closing_torque(bus, fake, -0.5, velocity, -0.46)
    assert torque <= 1.0 + 1e-9


def test_the_hold_reads_each_motor_fresh(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    fake.motors["shoulder_lift"]["position"] = -0.3
    fake.fault_words["wrist_yaw"] = 0x1
    fake.send_errors.add("wrist_roll")
    states, fresh = bus.read_each()
    assert states.position[1] == -0.3
    assert fresh.tolist() == [True, True, True, True, False, False, True]


def test_a_failed_send_does_not_skip_the_other_motors(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    fake.send_errors.add("elbow_flex")
    assert bus.send_confirmed(HOLD) == ["elbow_flex"]
    assert all(fake.frames(name, "mit")[-1][2:] == (0.0, 0.0, 20.0, 0.5, 0.0) for name in MOTOR_NAMES[3:])


def test_a_hold_is_confirmed_by_two_replies_in_a_row(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    sent = len(fake.frames("shoulder_lift", "mit"))
    hold = {"shoulder_lift": mit_control.MitCommand(0.0, 0.0, 150.0, 4.5, 0.0)}
    assert bus.send_confirmed(hold) == []
    assert len(fake.frames("shoulder_lift", "mit")) == sent + mit_bus._CONFIRMATIONS


def test_a_late_reply_to_an_earlier_command_cannot_confirm_a_hold(monkeypatch):
    bus, fake = enabled_bus(monkeypatch)
    hold = {"shoulder_lift": mit_control.MitCommand(0.0, 0.0, 150.0, 4.5, 0.0)}
    fake.delay["shoulder_lift"] = 1  # the tracking reply arrives only after the hold is sent
    send_all(bus)
    fake.drop["shoulder_lift"] = 4  # and the hold itself is answered once at most
    assert bus.send_confirmed(hold) == ["shoulder_lift"]
    assert bus.send_confirmed(hold) == []


@pytest.mark.parametrize(
    "change",
    [
        lambda fake: fake.age("shoulder_lift", 0.3),
        lambda fake: fake.motors["shoulder_lift"].update(fault_flag=True),
        lambda fake: fake.motors["shoulder_lift"].update(enabled=False),
    ],
    ids=["stale feedback", "fault flag", "torque off"],
)
def test_a_hold_needs_fresh_feedback_without_a_fault_and_torque_on(monkeypatch, change):
    bus, fake = enabled_bus(monkeypatch)
    change(fake)
    assert bus.send_confirmed({"shoulder_lift": HOLD["shoulder_lift"]}) == ["shoulder_lift"]


# The control loop, on a fake MotorBridge.


def wait_for(condition, timeout_s=2.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and not condition():
        time.sleep(0.01)
    return condition()


def connected_robot(tmp_path, monkeypatch, fake=None, **overrides):
    fake = use_fake_bridge(monkeypatch, fake)
    robot = make_robot(tmp_path, **overrides)
    robot.connect()
    sent = len(fake.sent)
    assert wait_for(lambda: len(fake.sent) > sent + 20)
    return robot, fake


def fault_and_wait(robot, fault):
    fault()
    robot.controller._thread.join(timeout=2)
    assert not robot.controller._thread.is_alive()


def test_control_loop_holds_the_zero_pose_until_the_first_action(tmp_path, monkeypatch):
    robot, fake = connected_robot(tmp_path, monkeypatch)
    try:
        # Every command holds the zero pose, past the shoulder_lift, elbow_flex and gripper limits.
        assert all(frame[2] == 0.0 for frame in fake.frames(kind="mit"))
        action = dict.fromkeys(robot.action_features, 0.0)
        action["wrist_roll.pos"] = 1.0
        robot.send_action(action)
        assert wait_for(lambda: fake.last_mit("wrist_roll").position >= math.radians(0.5))
        assert fake.last_mit("wrist_roll").position <= math.radians(1.0) + 1e-9
        shoulder_lift = fake.last_mit("shoulder_lift")
        assert (shoulder_lift.kp, shoulder_lift.kd) == (150.0, 4.5)
        assert robot.get_observation()["wrist_roll.pos"] == 0.0
    finally:
        robot.disconnect()
    assert not any(fake.enabled()) and fake.closed


def test_a_fault_leaves_a_stiff_hold_at_the_measured_pose_and_a_free_gripper(tmp_path, monkeypatch, caplog):
    robot, fake = connected_robot(tmp_path, monkeypatch)
    fake.motors["shoulder_lift"]["position"] = -0.2
    fault_and_wait(robot, lambda: fake.fault_words.update(elbow_flex=0x1))
    assert robot.controller._failure is not None
    for name, kp in zip(
        ("shoulder_pan", "shoulder_lift", "wrist_flex", "wrist_yaw", "wrist_roll"),
        (60, 150, 30, 30, 30),
        strict=True,
    ):
        assert fake.last_mit(name).kp == kp
    assert fake.last_mit("shoulder_lift").position == -0.2  # the measured pose, not the command
    gripper = fake.last_mit("gripper")
    assert (gripper.kp, gripper.kd) == (0.0, 0.0)
    assert "elbow_flex got no confirmed hold" in caplog.text
    assert all(fake.enabled()) and robot.bus.enabled  # no torque off
    with pytest.raises(ConnectionError, match="stopped"):
        robot.send_action(dict.fromkeys(robot.action_features, 0.0))
    # Can't return, and elbow_flex has no confirmed hold: keeps holding, with CAN open for a retry.
    with pytest.raises(RuntimeError, match="elbow_flex have no confirmed hold; support the arm"):
        robot.disconnect()
    assert all(fake.enabled()) and not fake.closed and robot.is_connected
    fake.fault_words.clear()
    disconnect_held(robot)  # every motor now confirms the hold: closes CAN, still holding
    assert all(fake.enabled()) and fake.closed and not robot.is_connected


def test_the_hold_carries_gravity(tmp_path, monkeypatch):
    fake = use_fake_bridge(monkeypatch)
    robot = make_robot(tmp_path)
    robot.gravity_model = MagicMock()
    robot.gravity_model.torques.return_value = np.array([0.0, 4.0, 2.0, 0.0, 0.0, 0.0])
    robot.connect()
    time.sleep(0.6)  # past the gravity ease-in
    fault_and_wait(robot, lambda: robot.controller.fault_event.set())
    assert fake.last_mit("shoulder_lift").torque == pytest.approx(4.0)
    disconnect_held(robot)


def test_stale_joints_get_no_stiff_hold(tmp_path, monkeypatch, caplog):
    robot, fake = connected_robot(tmp_path, monkeypatch)
    fake.silent.add("wrist_yaw")
    fault_and_wait(robot, lambda: None)
    assert robot.controller._failure is not None
    assert "wrist_yaw got no confirmed hold" in caplog.text
    assert fake.last_mit("wrist_flex").kp == 30
    with pytest.raises(RuntimeError, match="wrist_yaw have no confirmed hold"):
        robot.disconnect()
    assert not fake.closed


def test_fault_on_the_other_arm_also_leaves_a_hold(tmp_path, monkeypatch, caplog):
    robot, fake = connected_robot(tmp_path, monkeypatch)
    fault_and_wait(robot, lambda: robot.controller.fault_event.set())
    assert robot.controller._failure is None
    gripper = fake.last_mit("gripper")
    assert fake.last_mit("shoulder_lift").kp == 150 and (gripper.kp, gripper.kd) == (0.0, 0.0)
    assert "got no confirmed hold" not in caplog.text
    disconnect_held(robot)


def test_fault_turns_torque_off_when_holding_is_switched_off(tmp_path, monkeypatch):
    monkeypatch.setattr(robot_module, "HOLD_WHEN_UNSAFE", False)
    robot, fake = connected_robot(tmp_path, monkeypatch)
    fault_and_wait(robot, lambda: fake.motors["elbow_flex"].update(fault_flag=True))
    assert not any(fake.enabled()) and not robot.bus.enabled
    robot.disconnect()


def test_stop_sends_no_hold(tmp_path, monkeypatch):
    robot, fake = connected_robot(tmp_path, monkeypatch)
    robot.disconnect()
    assert all(fake.kinds(name)[-1] == "disable" for name in MOTOR_NAMES)


def test_a_silent_gripper_does_not_count_as_an_unconfirmed_hold(tmp_path, monkeypatch, caplog):
    """The gripper is sent a limp command; only the arm joints need a confirmed hold."""
    caplog.set_level(logging.INFO)
    robot, fake = connected_robot(tmp_path, monkeypatch)
    fake.silent.add("gripper")
    fault_and_wait(robot, lambda: None)
    assert "got no confirmed hold" not in caplog.text
    assert "the gripper didn't confirm its limp command" in caplog.text
    assert fake.last_mit("shoulder_lift").kp == 150


def test_a_gripper_warning_stops_the_arm_and_frees_the_gripper(tmp_path, monkeypatch, caplog):
    robot, fake = connected_robot(tmp_path, monkeypatch)
    fault_and_wait(robot, lambda: fake.motors["gripper"].update(warning=True))
    assert "reports a warning" in str(robot.controller._failure)
    gripper = fake.last_mit("gripper")
    assert (gripper.kp, gripper.kd) == (0.0, 0.0)
    assert fake.last_mit("shoulder_lift").kp == 150 and all(fake.enabled())
    assert "got no confirmed hold" not in caplog.text
    disconnect_held(robot)


def test_a_legacy_arm_connects_and_reports_unconfirmed_torque_off(tmp_path, monkeypatch, caplog):
    fake = FakeMotorBridge()
    for name in MOTOR_NAMES:
        fake.make_legacy(name)
    robot, fake = connected_robot(tmp_path, monkeypatch, fake, rs02_position_range_rad=12.5)
    assert robot.bus.legacy_motors == list(MOTOR_NAMES)
    assert [model for _, _, model in fake.added[-6:-4]] == ["rs-02-p12.5"] * 2
    robot.disconnect()
    assert not any(fake.enabled()) and fake.closed
    assert "whose firmware can't confirm it" in caplog.text


def test_a_still_arm_with_noisy_velocity_feedback_is_released(tmp_path, monkeypatch, caplog):
    """On the control loop: the motors of an arm that doesn't move report up to 12 degrees per second."""
    robot, fake = connected_robot(tmp_path, monkeypatch)
    for name, speed in zip(MOTOR_NAMES[:6], (3.9, -8.9, 11.7, -3.2, 4.2, 4.2), strict=True):
        fake.motors[name]["velocity"] = math.radians(speed)
    robot.disconnect()
    assert not any(fake.enabled()) and fake.closed
    assert "not verified" not in caplog.text


def test_a_fault_the_control_loop_sees_while_it_stops_leaves_its_hold(tmp_path, monkeypatch, caplog):
    """The arm is verified at rest, then the other arm faults before this arm's control thread has stopped."""
    robot, fake = connected_robot(tmp_path, monkeypatch)
    stop_thread = robot.controller.stop_thread

    def fault_then_stop(*args, **kwargs):
        robot.controller.fault_event.set()
        stop_thread(*args, **kwargs)

    robot.controller.stop_thread = fault_then_stop
    disconnect_held(robot, "at its start pose ")
    assert all(fake.enabled()[:6]) and fake.closed and not robot.is_connected
    assert fake.last_mit("shoulder_lift").kp == 150
    assert "got a fault after it was verified" in caplog.text


def test_an_arm_moved_while_the_control_loop_stops_is_left_holding(tmp_path, monkeypatch, caplog):
    """The arm is verified at rest, then moves a degree, which the control loop's last cycles read."""
    robot, fake = connected_robot(tmp_path, monkeypatch)
    stop_thread = robot.controller.stop_thread

    def move_then_stop(*args, **kwargs):
        if robot.controller.active:
            fake.motors["elbow_flex"]["position"] = math.radians(1.0)
            sent = len(fake.sent)
            assert wait_for(lambda: len(fake.sent) > sent + 20)
        stop_thread(*args, **kwargs)

    robot.controller.stop_thread = move_then_stop
    disconnect_held(robot, "at its start pose ")
    assert all(fake.enabled()[:6]) and fake.closed and not robot.is_connected
    assert "did not stay verified at its folded zero pose while its control stopped" in caplog.text


def test_an_arm_that_drifts_on_the_control_loop_is_left_holding(tmp_path, monkeypatch, caplog):
    robot, fake = connected_robot(tmp_path, monkeypatch)
    stop = threading.Event()

    def drift():
        while not stop.wait(0.005):
            fake.motors["wrist_flex"]["position"] += math.radians(0.02)  # 4 degrees per second

    thread = threading.Thread(target=drift)
    thread.start()
    try:
        fake.motors["wrist_flex"]["position"] = math.radians(-4.5)
        disconnect_held(robot, "at its start pose ")
    finally:
        stop.set()
        thread.join()
    assert all(fake.enabled()[:6]) and fake.closed and not robot.is_connected
    assert "not verified still" in caplog.text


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


def test_an_unconfirmed_hold_is_tried_again(robot, caplog):
    bus = energized(robot)
    bus.send_confirmed.side_effect = [["elbow_flex"], []]
    assert robot.controller.hold_measured_pose() == []
    assert list(bus.send_confirmed.call_args.args[0]) == ["elbow_flex"]  # only the unconfirmed motor again
    assert "no confirmed hold" not in caplog.text


def test_the_return_replaces_the_last_target_even_when_the_pose_reads_as_start(robot):
    """An action sent just before disconnect, with no feedback since, must not survive the return."""
    targets = []
    start = np.zeros(7)
    robot.controller = SimpleNamespace(
        latest=lambda: SimpleNamespace(position=start.copy()), set_target=lambda t: targets.append(t.copy())
    )
    assert robot._move_to(start)
    assert targets and np.allclose(targets[-1][:6], start[:6])
