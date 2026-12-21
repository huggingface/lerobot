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

"""Tests for the UnitreeG1 robot class.

Hardware dependencies are mocked, so these run without hardware. The serialization
regression additionally uses real SDK messages and skips when the SDK is unavailable.
Pure helper/config tests live in ``test_unitree_g1_utils.py``.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from lerobot.controllers import Controller, LowLevelState
from lerobot.lerobot_types import RobotAction
from lerobot.robots.unitree_g1.config_unitree_g1 import UnitreeG1Config
from lerobot.robots.unitree_g1.g1_utils import (
    G1_LOCOMOTION_JOINTS,
    G1_OPTIONAL_WAIST_JOINTS,
    G1_POLICY_JOINTS,
    NUM_MOTORS,
    REMOTE_KEYS,
    G1_29_JointArmIndex,
    G1_29_JointIndex,
    get_gravity_orientation,
)

TOKEN_DIM = 64

# ---------------------------------------------------------------------------
# Controller stubs
# ---------------------------------------------------------------------------


class TokenController(Controller):
    """Stand-in for SonicWholeBodyController: declares its own action and proprio spaces."""

    control_dt = 0.02
    state_joint_names = target_joint_names = G1_POLICY_JOINTS
    supports_position_hold = True

    def __init__(self, dim: int = TOKEN_DIM) -> None:
        self.action_features = {f"motion_token.{i}.pos": float for i in range(dim)}
        self.observation_features = {f"motion_token.{i}.pos": float for i in range(dim)}
        self.kp = np.full(NUM_MOTORS, 100.0, np.float32)
        self.kd = np.full(NUM_MOTORS, 2.0, np.float32)
        self.default_angles = np.zeros(NUM_MOTORS, np.float32)
        self.reset_calls = 0

    def run_step(self, action: RobotAction, state: LowLevelState) -> dict[str, float]:
        return {}

    def reset(self) -> None:
        self.reset_calls += 1

    def observation_state(self) -> dict[str, float]:
        return dict.fromkeys(self.observation_features, 0.0)


class LocomotionOnlyController(Controller):
    """Stand-in for GR00T/Holosoma: takes the joystick, leaves the arms to the caller."""

    control_dt = 0.02
    state_joint_names = G1_POLICY_JOINTS
    target_joint_names = G1_LOCOMOTION_JOINTS
    optional_target_joint_names = G1_OPTIONAL_WAIST_JOINTS
    action_features = dict.fromkeys(REMOTE_KEYS, float)
    allow_passthrough = True

    def run_step(self, action: RobotAction, state: LowLevelState) -> dict[str, float]:
        return {}

    def reset(self) -> None:
        pass


def make_camera_config(width: int = 640, height: int = 480, use_depth: bool = False):
    """Duck-typed camera config.

    ``_cameras_ft`` reads the resolution/rgb/depth attributes, and ``RobotConfig`` validates
    that width, height and fps are all set.
    """
    return SimpleNamespace(width=width, height=height, fps=30, use_rgb=True, use_depth=use_depth)


# ---------------------------------------------------------------------------
# SDK mocks
# ---------------------------------------------------------------------------


def _make_lowstate_msg_mock():
    """Create a mock that mimics the SDK LowState_ message."""
    msg = MagicMock()
    msg.motor_state.__getitem__ = lambda self, idx, _motors={}: _motors.setdefault(
        idx, MagicMock(q=idx * 0.1, dq=idx * 0.01, tau_est=idx * 0.001, temperature=30.0 + idx)
    )
    msg.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
    msg.imu_state.gyroscope = [0.1, 0.2, 0.3]
    msg.imu_state.accelerometer = [0.0, 0.0, 9.81]
    msg.imu_state.rpy = [0.0, 0.0, 0.0]
    msg.imu_state.temperature = 25.0
    msg.wireless_remote = b"\x00" * 40
    msg.mode_machine = 0
    return msg


def _make_sdk_mocks():
    """Create mocks for the Unitree SDK modules used by UnitreeG1."""
    lowcmd_default = MagicMock()
    lowcmd_default.mode_pr = 0
    lowcmd_default.motor_cmd = [MagicMock() for _ in range(35)]

    crc_mock = MagicMock()
    crc_mock.Crc.return_value = 0

    lowstate_msg = _make_lowstate_msg_mock()

    subscriber_mock = MagicMock()
    subscriber_mock.Read.return_value = lowstate_msg

    return {
        "lowcmd_default": lowcmd_default,
        "crc_mock": crc_mock,
        "subscriber_mock": subscriber_mock,
        "publisher_mock": MagicMock(),
        "lowstate_msg": lowstate_msg,
    }


@pytest.fixture
def make_robot():
    """Factory for a UnitreeG1 with every hardware dependency mocked out.

    Controllers are injected directly rather than resolved by name, so no controller
    checkpoint is ever downloaded.
    """
    mocks = _make_sdk_mocks()
    module = "lerobot.robots.unitree_g1.unitree_g1"

    with ExitStack() as stack:
        # require_package would refuse to build the robot without the Unitree SDK installed.
        stack.enter_context(patch(f"{module}.require_package", MagicMock()))
        stack.enter_context(
            patch(
                f"{module}.make_cameras_from_configs",
                lambda cfgs: {name: MagicMock(is_connected=True) for name in cfgs},
            )
        )
        stack.enter_context(patch(f"{module}.G1_29_ArmIK", MagicMock()))
        stack.enter_context(patch(f"{module}._SDKChannelFactoryInitialize", MagicMock()))
        stack.enter_context(
            patch(f"{module}._SDKChannelPublisher", MagicMock(return_value=mocks["publisher_mock"]))
        )
        stack.enter_context(
            patch(f"{module}._SDKChannelSubscriber", MagicMock(return_value=mocks["subscriber_mock"]))
        )
        stack.enter_context(
            patch(f"{module}.unitree_hg_msg_dds__LowCmd_", MagicMock(return_value=mocks["lowcmd_default"]))
        )
        stack.enter_context(patch(f"{module}.hg_LowCmd", MagicMock))
        stack.enter_context(patch(f"{module}.hg_LowState", MagicMock))
        stack.enter_context(patch(f"{module}.CRC", MagicMock(return_value=mocks["crc_mock"])))

        from lerobot.controllers import ControlledRobot
        from lerobot.robots.unitree_g1.unitree_g1 import UnitreeG1

        built = []

        def _factory(controller=None, cameras=None, **config_kwargs):
            cfg = UnitreeG1Config(
                is_simulation=True,
                gravity_compensation=False,
                cameras=cameras or {},
                **config_kwargs,
            )
            # What make_robot_from_config builds for `--robot.controller=...`, with the stub in place
            # of the named controller.
            robot = UnitreeG1(cfg)
            if controller is not None:
                robot = ControlledRobot(robot, controller)
            built.append(robot)
            return robot

        yield _factory, mocks

        for robot in built:
            if robot.is_connected:
                robot.disconnect()


def g1(robot):
    """The UnitreeG1 itself, under a ControlledRobot when a controller runs it."""
    return getattr(robot, "robot", robot)


def decoded_lowstate(q: float = 0.0, dq: float = 0.0):
    """A lowstate whose every field decodes, for tests that run the controller loop."""
    from lerobot.robots.unitree_g1.unitree_g1 import G1LowState

    lowstate = G1LowState()
    for motor in lowstate.motor_state:
        motor.q, motor.dq = q, dq
    lowstate.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
    lowstate.imu_state.gyroscope = [0.0, 0.0, 0.0]
    return lowstate


def arm_for_publish(robot, mocks, kp_value: float = 50.0, kd_value: float = 1.0):
    """Attach the state that ``connect()`` would normally set up, for publish-only tests."""
    inner = g1(robot)
    inner.msg = mocks["lowcmd_default"]
    inner.crc = mocks["crc_mock"]
    inner.lowcmd_publisher = mocks["publisher_mock"]
    inner.kp = np.full(NUM_MOTORS, kp_value, np.float32)
    inner.kd = np.full(NUM_MOTORS, kd_value, np.float32)
    for cmd in inner.msg.motor_cmd:
        cmd.q = -1.0  # sentinel: untouched joints keep this value
    return robot


def published_targets(robot):
    return {motor.name: robot.msg.motor_cmd[motor.value].q for motor in G1_29_JointIndex}


def hardware_mode(robot):
    """Switch to the real-robot branch after construction.

    Building with ``is_simulation=False`` would make ``__init__`` import the ZMQ bridge, and
    pyzmq is not installed in the test environment, so the flag is flipped once the robot exists.
    """
    g1(robot).config.is_simulation = False
    return robot


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestInitialState:
    def test_starts_disconnected(self, make_robot):
        factory, _ = make_robot
        robot = factory()
        assert not robot.is_connected

    def test_observation_empty_before_connect(self, make_robot):
        factory, _ = make_robot
        assert factory().get_observation() == {}

    def test_disconnect_is_safe_before_connect(self, make_robot):
        factory, _ = make_robot
        factory().disconnect()

    def test_name_and_config_class(self, make_robot):
        factory, _ = make_robot
        robot = factory()
        assert robot.name == "unitree_g1"
        assert robot.config_class is UnitreeG1Config

    def test_stubs_are_controllers(self):
        """The stubs lean on the Controller base defaults (passthrough, gains, hold)."""
        from lerobot.controllers import Controller

        assert isinstance(TokenController(), Controller)
        assert isinstance(LocomotionOnlyController(), Controller)

    def test_g1_exposes_low_level_control(self, make_robot):
        from lerobot.controllers import LowLevelControl

        factory, _ = make_robot
        assert isinstance(factory(), LowLevelControl)

    def test_controller_wraps_the_robot(self, make_robot):
        """Name, config and calibration stay the G1's, so scripts keyed on them still match."""
        factory, _ = make_robot
        robot = factory(controller=TokenController())
        assert robot.name == "unitree_g1"
        assert robot.config is g1(robot).config
        assert robot.calibration_fpath == g1(robot).calibration_fpath
        # The wrapper holds no calibration of its own: calibrating the robot is visible through it.
        assert robot.calibration is g1(robot).calibration
        g1(robot).calibration = {"kLeftKnee": object()}
        assert robot.calibration is g1(robot).calibration


class TestMakeController:
    def test_builtin_controllers_are_registered(self):
        from lerobot.controllers import CONTROLLERS, ControllerConfig

        registered = set(ControllerConfig.get_known_choices())
        assert set(CONTROLLERS) <= registered
        assert "sonic_whole_body" in registered

    def test_builtin_config_resolves_its_class(self, monkeypatch):
        """The factory imports the module named for the config type and passes it the config."""
        import lerobot.controllers.factory as factory_module
        from lerobot.controllers import GrootLocomotionConfig, make_controller

        config = GrootLocomotionConfig()
        built = MagicMock()
        module = SimpleNamespace(GrootLocomotionController=MagicMock(return_value=built))
        imported = []
        monkeypatch.setattr(
            factory_module.importlib, "import_module", lambda path: imported.append(path) or module
        )

        assert make_controller(config) is built
        assert imported == ["lerobot.controllers.unitree_g1.gr00t_locomotion"]
        module.GrootLocomotionController.assert_called_once_with(config)

    def test_config_controller_builds_a_controlled_robot(self, make_robot):
        from lerobot.controllers import ControlledRobot, GrootLocomotionConfig
        from lerobot.robots.utils import make_robot_from_config

        factory, _ = make_robot
        config = factory().config
        config.controller = GrootLocomotionConfig()
        controller = LocomotionOnlyController()
        with patch("lerobot.controllers.make_controller", return_value=controller) as make:
            robot = make_robot_from_config(config)
        make.assert_called_once_with(config.controller)
        assert isinstance(robot, ControlledRobot)
        assert robot.controller is controller


# ---------------------------------------------------------------------------
# Feature schemas
# ---------------------------------------------------------------------------


class TestObservationFeatures:
    def test_no_controller_joint_positions(self, make_robot):
        factory, _ = make_robot
        features = factory().observation_features
        assert len(features) == NUM_MOTORS
        assert set(features) == {f"{joint.name}.q" for joint in G1_29_JointIndex}

    def test_whole_body_replaces_state(self, make_robot):
        """Regression: merging the 29 joint keys with the 64-D token gave a 93-D state and
        broke inference against a checkpoint trained on the token echo alone."""
        factory, _ = make_robot
        controller = TokenController()
        features = factory(controller=controller).observation_features

        assert len(features) == TOKEN_DIM
        assert set(features) == set(controller.observation_features)
        assert not [key for key in features if key.endswith(".q")]

    def test_locomotion_keeps_joint_state(self, make_robot):
        """Controllers that declare no proprio features must not lose the joint keys."""
        factory, _ = make_robot
        features = factory(controller=LocomotionOnlyController()).observation_features
        assert set(features) == {f"{joint.name}.q" for joint in G1_29_JointIndex}

    def test_cameras_are_added_alongside_state(self, make_robot):
        factory, _ = make_robot
        robot = factory(controller=TokenController(), cameras={"ego_view": make_camera_config()})
        features = robot.observation_features

        assert len(features) == TOKEN_DIM + 1
        assert features["ego_view"] == (480, 640, 3)

    def test_depth_camera_adds_a_second_entry(self, make_robot):
        factory, _ = make_robot
        robot = factory(cameras={"ego_view": make_camera_config(use_depth=True)})
        features = robot.observation_features

        assert features["ego_view"] == (480, 640, 3)
        assert features["ego_view_depth"] == (480, 640, 1)


class TestActionFeatures:
    def test_no_controller_is_full_joint_teleop(self, make_robot):
        factory, _ = make_robot
        features = factory().action_features
        assert set(features) == {f"{joint.name}.q" for joint in G1_29_JointIndex}

    def test_whole_body_owns_action_space(self, make_robot):
        factory, _ = make_robot
        controller = TokenController()
        features = factory(controller=controller).action_features

        assert len(features) == TOKEN_DIM
        assert set(features) == set(controller.action_features)

    def test_locomotion_gets_arms_joystick(self, make_robot):
        factory, _ = make_robot
        features = factory(controller=LocomotionOnlyController()).action_features

        expected = {f"{joint.name}.q" for joint in G1_29_JointArmIndex} | set(REMOTE_KEYS)
        assert set(features) == expected
        assert len(features) == len(G1_29_JointArmIndex) + len(REMOTE_KEYS)

    def test_token_spaces_match(self, make_robot):
        """A token policy consumes its own previous action as state; both must be 64-D."""
        factory, _ = make_robot
        robot = factory(controller=TokenController())
        assert len(robot.action_features) == len(robot.observation_features) == TOKEN_DIM


# ---------------------------------------------------------------------------
# Rollout hold contract
# ---------------------------------------------------------------------------


def thread_safe(robot):
    """Wrap in rollout's robot wrapper, whose hold contract gates remote admission."""
    pytest.importorskip("datasets", reason="lerobot.rollout requires datasets")
    from lerobot.rollout.robot_wrapper import ThreadSafeRobot

    return ThreadSafeRobot(robot)


class TestPositionHold:
    @pytest.mark.dataset
    def test_token_controller_is_holdable(self, make_robot):
        """Re-sending the last token keeps the SONIC decoder balancing, so it can be retained."""
        factory, _ = make_robot
        robot = factory(controller=TokenController())

        assert robot.supports_position_hold
        thread_safe(robot).configure_hold()

    @pytest.mark.dataset
    def test_locomotion_controller_is_not_holdable(self, make_robot):
        """Joystick velocities cannot be retained as a target."""
        factory, _ = make_robot
        robot = factory(controller=LocomotionOnlyController())

        assert not robot.supports_position_hold
        with pytest.raises(ValueError, match="position-hold"):
            thread_safe(robot).configure_hold()

    @pytest.mark.dataset
    def test_raw_joint_control_is_not_holdable(self, make_robot):
        factory, _ = make_robot
        robot = factory()

        assert not robot.supports_position_hold
        with pytest.raises(ValueError, match="position-hold"):
            thread_safe(robot).configure_hold()

    @pytest.mark.dataset
    def test_hold_before_first_command_replays_the_echoed_token(self, make_robot):
        """Until a policy action arrives, the hold replays the token the controller echoes as
        state, so the echo must use the action keys (SONIC seeds it with the neutral token)."""
        from lerobot.robots.unitree_g1.unitree_g1 import G1_29_LowState

        factory, _ = make_robot
        controller = TokenController()
        echo = {key: 0.01 * i for i, key in enumerate(controller.observation_features)}
        controller.observation_state = lambda: dict(echo)
        robot = factory(controller=controller)
        g1(robot)._lowstate = G1_29_LowState()  # get_observation() is empty until a state arrives
        wrapper = thread_safe(robot)
        wrapper.configure_hold()

        wrapper.get_observation()
        wrapper.hold()

        assert {key: robot.command[key] for key in echo} == echo


# ---------------------------------------------------------------------------
# Low-level state decoding
# ---------------------------------------------------------------------------


class TestJointLayout:
    def test_permutation_applies_to_feedback_gains_and_home_in_opposite_directions(self, make_robot):
        order = np.roll(np.arange(NUM_MOTORS), -1)
        seen = []

        class PermutedController(TokenController):
            state_joint_names = tuple(G1_POLICY_JOINTS[i] for i in order)

            def run_step(self, action, state):
                seen.append(state)
                return {"kLeftKnee.q": float(state.q[0])}

        factory, mocks = make_robot
        ctrl = PermutedController()
        ctrl.kp = order.astype(np.float32) + 10
        ctrl.kd = ctrl.kp + 100
        ctrl.default_angles = ctrl.kp / 100
        robot = arm_for_publish(factory(controller=ctrl), mocks)
        inner = g1(robot)
        inner._lowstate = decoded_lowstate()
        for i, motor in enumerate(inner._lowstate.motor_state):
            motor.q, motor.dq = float(i), -float(i)

        with (
            patch.object(inner, "connect"),
            patch.object(inner, "reset") as home,
            patch.object(inner, "set_gains") as set_gains,
            patch.object(
                inner, "write_joint_targets", side_effect=lambda *a, **kw: robot._stop.set()
            ) as write,
        ):
            robot.connect()
            robot._thread.join(timeout=2)
            assert not robot._thread.is_alive()
            expected_kp = np.arange(NUM_MOTORS) + 10
            np.testing.assert_array_equal(set_gains.call_args.args[0], expected_kp)
            np.testing.assert_array_equal(set_gains.call_args.args[1], expected_kp + 100)
            np.testing.assert_allclose(home.call_args.kwargs["default_positions"], expected_kp / 100)
            np.testing.assert_array_equal(seen[0].q, order)
            np.testing.assert_array_equal(seen[0].dq, -order)
            assert write.call_args.args[0] == {"kLeftKnee.q": float(order[0])}
            np.testing.assert_array_equal(write.call_args.kwargs["kp"], expected_kp)
            np.testing.assert_array_equal(write.call_args.kwargs["kd"], expected_kp + 100)
            robot.reset()
            np.testing.assert_allclose(home.call_args.kwargs["default_positions"], expected_kp / 100)
            robot.reset(default_positions=expected_kp)  # Explicit caller pose is already in robot order.
            np.testing.assert_array_equal(home.call_args.kwargs["default_positions"], expected_kp)

    @pytest.mark.parametrize(
        "field,value,error",
        [
            (
                "state_joint_names",
                (*G1_POLICY_JOINTS[:-1], "typo.q"),
                "missing controller state joints.*typo",
            ),
            ("state_joint_names", (*G1_POLICY_JOINTS[:-1], G1_POLICY_JOINTS[0]), "Duplicate joint names"),
            ("target_joint_names", ("not_a_motor.q",), "cannot drive required.*not_a_motor"),
            ("optional_target_joint_names", frozenset({"other.q"}), "not declared.*other"),
            ("kp", np.zeros(NUM_MOTORS - 1), "kp must supply one value"),
        ],
    )
    def test_bad_layout_fails_before_connect(self, make_robot, field, value, error):
        from lerobot.controllers import ControlledRobot

        factory, mocks = make_robot
        inner = factory()
        ctrl = TokenController()
        setattr(ctrl, field, value)
        with (
            patch.object(inner, "connect") as connect,
            patch.object(inner, "set_gains") as gains,
            patch.object(inner, "reset") as home,
            pytest.raises(ValueError, match=error),
        ):
            ControlledRobot(inner, ctrl).connect()
        connect.assert_not_called()
        gains.assert_not_called()
        home.assert_not_called()
        mocks["publisher_mock"].Write.assert_not_called()

    @pytest.mark.parametrize("bad_output", [False, True], ids=["short-feedback", "undeclared-arm-target"])
    def test_bad_tick_is_stopped_before_any_target_write(self, make_robot, bad_output):
        factory, mocks = make_robot
        ctrl = LocomotionOnlyController()
        robot = arm_for_publish(factory(controller=ctrl), mocks)
        inner = g1(robot)
        inner._lowstate = decoded_lowstate()
        state = inner.read_state()
        if not bad_output:
            state = replace(state, q=state.q[:-1])
        with (
            patch.object(inner, "read_state", return_value=state),
            patch.object(ctrl, "run_step", return_value={"kLeftElbow.q": 0.1}) as step,
            patch.object(
                inner, "write_joint_targets", side_effect=lambda *a, **kw: robot._stop.set()
            ) as write,
            patch.object(inner, "stop") as stop,
        ):
            robot._loop()
            write.assert_not_called()
            stop.assert_called_once()
            assert step.called == bad_output
        with pytest.raises(RuntimeError, match="Controller stopped") as err:
            robot.get_observation()
        assert isinstance(err.value.__cause__, ValueError)

    @pytest.mark.parametrize("model", ["gr00t", "holosoma", "sonic"])
    @pytest.mark.parametrize("embodiment", ["g1_23", "g1_29"])
    def test_builtin_controller_outputs_match_physical_joints(self, make_robot, model, embodiment):
        pytest.importorskip("onnxruntime")
        from lerobot.controllers.unitree_g1 import gr00t_locomotion, holosoma_locomotion, sonic_whole_body

        session = MagicMock()
        width = 15 if model == "gr00t" else NUM_MOTORS
        session.run.return_value = [np.zeros((1, width), dtype=np.float32)]
        vector = np.ones(NUM_MOTORS, dtype=np.float32)
        if model == "gr00t":
            with patch.object(gr00t_locomotion, "load_groot_policies", return_value=(session, session)):
                ctrl = gr00t_locomotion.GrootLocomotionController()
        elif model == "holosoma":
            with patch.object(holosoma_locomotion, "load_policy", return_value=(session, vector, vector)):
                ctrl = holosoma_locomotion.HolosomaLocomotionController()
        else:
            constants = (session, vector, vector, vector, vector, np.zeros(64, dtype=np.float32))
            with patch.object(sonic_whole_body, "load_policy", return_value=constants):
                ctrl = sonic_whole_body.SonicWholeBodyController()

        factory, _ = make_robot
        if model == "sonic" and embodiment == "g1_23":
            with pytest.raises(ValueError, match="cannot drive required.*kWaistPitch"):
                factory(controller=ctrl, embodiment=embodiment)
            return
        robot = factory(controller=ctrl, embodiment=embodiment)
        inner = g1(robot)
        inner._lowstate = decoded_lowstate()
        with patch.object(
            inner, "write_joint_targets", side_effect=lambda *a, **kw: robot._stop.set()
        ) as write:
            robot._loop()
        write.assert_called_once()
        expected = set(inner.writable_joint_names)
        if model != "sonic":
            expected -= inner.passthrough_features.keys()
        assert write.call_args.args[0].keys() == expected


class TestReadState:
    def test_none_before_the_first_lowstate(self, make_robot):
        factory, _ = make_robot
        assert factory().read_state() is None

    def test_decodes_the_full_transport_state_in_dds_slot_order(self, make_robot):
        """Controllers read decoded arrays, so the robot owns the lowstate parsing."""
        factory, _ = make_robot
        robot = factory()
        lowstate = decoded_lowstate()
        for i, motor in enumerate(lowstate.motor_state):
            motor.q, motor.dq = 0.1 * i, 0.01 * i
        quat = [0.9, 0.1, 0.2, 0.3]
        lowstate.imu_state.quaternion = quat
        lowstate.imu_state.gyroscope = [1.0, 2.0, 3.0]
        robot._lowstate = lowstate

        state = robot.read_state()

        np.testing.assert_allclose(state.q, 0.1 * np.arange(NUM_MOTORS), rtol=1e-6)
        np.testing.assert_allclose(state.dq, 0.01 * np.arange(NUM_MOTORS), rtol=1e-6)
        assert state.q.dtype == state.dq.dtype == state.ang_vel.dtype == np.float32
        np.testing.assert_array_equal(state.ang_vel, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(state.quat, quat, rtol=1e-6)
        np.testing.assert_array_equal(state.gravity, get_gravity_orientation(quat))


# ---------------------------------------------------------------------------
# Command publishing
# ---------------------------------------------------------------------------


class TestPublishLowcmd:
    def test_writes_only_present_joints(self, make_robot):
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks)

        robot.publish_lowcmd({f"{G1_29_JointIndex.kLeftKnee.name}.q": 0.42})

        assert robot.msg.motor_cmd[G1_29_JointIndex.kLeftKnee.value].q == pytest.approx(0.42)
        assert robot.msg.motor_cmd[G1_29_JointIndex.kRightKnee.value].q == pytest.approx(-1.0)

    def test_applies_configured_gains(self, make_robot):
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks, kp_value=77.0, kd_value=3.0)

        robot.publish_lowcmd({f"{G1_29_JointIndex.kWaistYaw.name}.q": 0.0})

        cmd = robot.msg.motor_cmd[G1_29_JointIndex.kWaistYaw.value]
        assert cmd.kp == pytest.approx(77.0)
        assert cmd.kd == pytest.approx(3.0)

    def test_gain_overrides_win(self, make_robot):
        """The controller thread passes its own gains (SONIC reads them from the ONNX)."""
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks, kp_value=77.0)

        override_kp = np.full(NUM_MOTORS, 10.0, np.float32)
        override_kd = np.full(NUM_MOTORS, 0.5, np.float32)
        robot.publish_lowcmd({f"{G1_29_JointIndex.kWaistYaw.name}.q": 0.0}, kp=override_kp, kd=override_kd)

        cmd = robot.msg.motor_cmd[G1_29_JointIndex.kWaistYaw.value]
        assert cmd.kp == pytest.approx(10.0)
        assert cmd.kd == pytest.approx(0.5)

    def test_concurrent_publishes_dont_tear(self, make_robot):
        """Publishes from two threads must never emit a half-updated command.

        The controller thread, ``send_action()``, ``reset()`` and the shutdown path share one
        lowcmd message, and the CRC covers whatever it holds at that moment, so an interleaved
        update goes out as a valid-CRC mix of two commands. One publisher is parked after
        writing its first joint and the other is let through, which forces that interleaving
        instead of relying on timing.
        """
        first_joint_written = threading.Event()
        other_publish_done = threading.Event()

        class ParkedAction(dict):
            """Blocks once the first joint has been written, inviting an interleaved publish."""

            reads = 0

            def __getitem__(self, key):
                self.reads += 1
                if self.reads == 2:
                    first_joint_written.set()
                    other_publish_done.wait(timeout=0.5)
                return super().__getitem__(key)

        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks)
        knees = (G1_29_JointIndex.kLeftKnee, G1_29_JointIndex.kRightKnee)

        published = []
        robot.lowcmd_publisher.Write = lambda msg: published.append(
            tuple(msg.motor_cmd[knee.value].q for knee in knees)
        )

        def publish_parked():
            robot.publish_lowcmd(ParkedAction({f"{knee.name}.q": 1.0 for knee in knees}))

        def publish_other():
            first_joint_written.wait(timeout=1.0)
            robot.publish_lowcmd({f"{knee.name}.q": 2.0 for knee in knees})
            other_publish_done.set()

        threads = [threading.Thread(target=publish_parked), threading.Thread(target=publish_other)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert len(published) == 2
        for left, right in published:
            assert left == right, f"published a mix of both commands: {left} and {right}"

    def test_zero_gains_make_joints_passive(self, make_robot):
        """Shutdown path: zero kp/kd/tau must reach the message."""
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks)

        zeros = np.zeros(NUM_MOTORS, np.float32)
        action = {f"{joint.name}.q": 0.0 for joint in G1_29_JointIndex}
        robot.publish_lowcmd(action, kp=zeros, kd=zeros, tau=zeros)

        for joint in G1_29_JointIndex:
            cmd = robot.msg.motor_cmd[joint.value]
            assert cmd.kp == pytest.approx(0.0)
            assert cmd.kd == pytest.approx(0.0)
            assert cmd.tau == pytest.approx(0.0)

    def test_tau_defaults_to_zero(self, make_robot):
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks)

        robot.publish_lowcmd({f"{G1_29_JointIndex.kLeftElbow.name}.q": 0.1})

        assert robot.msg.motor_cmd[G1_29_JointIndex.kLeftElbow.value].tau == pytest.approx(0.0)

    def test_stamps_crc_and_writes_once(self, make_robot):
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks)
        mocks["publisher_mock"].Write.reset_mock()
        mocks["crc_mock"].Crc.reset_mock()

        robot.publish_lowcmd({f"{G1_29_JointIndex.kLeftKnee.name}.q": 0.0})

        mocks["crc_mock"].Crc.assert_called_once_with(robot.msg)
        mocks["publisher_mock"].Write.assert_called_once_with(robot.msg)

    def test_ignores_unknown_keys(self, make_robot):
        """Token and joystick keys share the action dict with joint targets."""
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks)

        robot.publish_lowcmd({"motion_token.0.pos": 1.0, "remote.lx": 0.5})

        for joint in G1_29_JointIndex:
            assert robot.msg.motor_cmd[joint.value].q == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# Action dispatch
# ---------------------------------------------------------------------------


class TestSendAction:
    def test_token_only_action_stays_off_the_wire(self, make_robot):
        """With a controller loaded, a token-only action has nothing for send_action to publish.

        Writing anyway just repeats the controller thread's last command with a fresh CRC, so
        the robot sees commands at the policy rate on top of the controller rate.
        """
        factory, mocks = make_robot
        robot = arm_for_publish(factory(controller=TokenController()), mocks)
        mocks["publisher_mock"].Write.reset_mock()

        robot.send_action({f"motion_token.{i}.pos": 0.5 for i in range(TOKEN_DIM)})

        mocks["publisher_mock"].Write.assert_not_called()

    def test_tokens_still_reach_the_controller(self, make_robot):
        """Skipping the publish must not skip handing the action to the controller thread."""
        factory, mocks = make_robot
        robot = arm_for_publish(factory(controller=TokenController()), mocks)

        robot.send_action({"motion_token.0.pos": 1.5, "remote.lx": 0.25})

        assert robot.command["motion_token.0.pos"] == 1.5
        assert robot.command["remote.lx"] == 0.25

    def test_arm_targets_are_published(self, make_robot):
        factory, mocks = make_robot
        robot = arm_for_publish(factory(controller=TokenController()), mocks)
        shoulder = G1_29_JointArmIndex.kLeftShoulderPitch
        mocks["publisher_mock"].Write.reset_mock()

        robot.send_action({f"{shoulder.name}.q": 0.3, "motion_token.0.pos": 0.5})

        mocks["publisher_mock"].Write.assert_called_once_with(robot.msg)
        assert robot.msg.motor_cmd[shoulder.value].q == pytest.approx(0.3)

    def test_joint_action_is_published_without_ctrl(self, make_robot):
        """Without a controller the caller owns every joint, so nothing is filtered out."""
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks)
        mocks["publisher_mock"].Write.reset_mock()

        robot.send_action({f"{motor.name}.q": 0.2 for motor in G1_29_JointIndex})

        mocks["publisher_mock"].Write.assert_called_once_with(robot.msg)
        assert all(q == pytest.approx(0.2) for q in published_targets(robot).values())


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------


def sim_ready(robot):
    """Point the robot at a stub sim env so reset() takes its single-publish branch."""
    g1(robot).sim_env = MagicMock()
    return robot


class TestReset:
    def test_homes_to_controller_pose(self, make_robot):
        """The controller's home pose is what its policy expects, so it wins over the config."""
        factory, mocks = make_robot
        controller = TokenController()
        controller.default_angles = np.full(NUM_MOTORS, 0.25, np.float32)
        robot = sim_ready(arm_for_publish(factory(controller=controller), mocks))

        robot.reset()

        assert all(q == pytest.approx(0.25) for q in published_targets(robot).values())

    def test_homes_to_config_without_ctrl(self, make_robot):
        factory, mocks = make_robot
        robot = sim_ready(arm_for_publish(factory(default_positions=[0.7] * NUM_MOTORS), mocks))

        robot.reset()

        assert all(q == pytest.approx(0.7) for q in published_targets(robot).values())

    def test_explicit_pose_still_wins(self, make_robot):
        factory, mocks = make_robot
        controller = TokenController()
        controller.default_angles = np.full(NUM_MOTORS, 0.25, np.float32)
        robot = sim_ready(arm_for_publish(factory(controller=controller), mocks))

        robot.reset(default_positions=np.full(NUM_MOTORS, -0.1, np.float32))

        assert all(q == pytest.approx(-0.1) for q in published_targets(robot).values())

    def test_clears_controller_state(self, make_robot):
        factory, mocks = make_robot
        controller = TokenController()
        robot = sim_ready(arm_for_publish(factory(controller=controller), mocks))

        robot.reset()

        assert controller.reset_calls == 1

    def test_eases_into_first_targets(self, make_robot):
        factory, mocks = make_robot
        controller = TokenController()
        controller.default_angles = np.full(NUM_MOTORS, 0.25, np.float32)
        robot = sim_ready(arm_for_publish(factory(controller=controller, ease_in_s=2.0), mocks))
        shoulder = G1_29_JointArmIndex.kLeftShoulderPitch
        target = {f"{shoulder.name}.q": 1.25}
        clock = MagicMock(return_value=100.0)

        robot.reset()
        with patch("lerobot.robots.unitree_g1.unitree_g1.time.monotonic", clock):
            sent = [robot.send_action(target)[f"{shoulder.name}.q"]]
            for now in (101.0, 102.0, 103.0):
                clock.return_value = now
                sent.append(robot.send_action(target)[f"{shoulder.name}.q"])

        assert sent == pytest.approx([0.25, 0.75, 1.25, 1.25])
        assert robot.msg.motor_cmd[shoulder.value].q == pytest.approx(1.25)

    def test_zero_ease_in_publishes_targets_directly(self, make_robot):
        factory, mocks = make_robot
        controller = TokenController()
        controller.default_angles = np.full(NUM_MOTORS, 0.25, np.float32)
        robot = sim_ready(arm_for_publish(factory(controller=controller, ease_in_s=0.0), mocks))
        shoulder = G1_29_JointArmIndex.kLeftShoulderPitch

        robot.reset()
        robot.send_action({f"{shoulder.name}.q": 1.25})

        assert robot.msg.motor_cmd[shoulder.value].q == pytest.approx(1.25)

    def test_holds_control_authority(self, make_robot):
        """A controller tick starting mid-reset must wait instead of fighting the sweep.

        The tick is launched from inside reset's own publish, so it is guaranteed to land while
        the homing sweep is in progress rather than depending on thread scheduling.
        """
        factory, mocks = make_robot
        controller = TokenController()
        robot = sim_ready(arm_for_publish(factory(controller=controller), mocks))

        ticks: list[threading.Thread] = []
        blocked: list[bool] = []

        def controller_tick():
            with robot._control_lock:  # what the controller loop holds around a tick
                pass

        def on_write(msg):
            tick = threading.Thread(target=controller_tick)
            tick.start()
            tick.join(timeout=0.2)
            blocked.append(tick.is_alive())
            ticks.append(tick)

        robot.lowcmd_publisher.Write = on_write
        robot.reset()
        for tick in ticks:
            tick.join(timeout=1.0)

        assert blocked == [True], "a controller tick got through while reset was homing"
        assert all(not tick.is_alive() for tick in ticks), "tick never got control back"


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------


class TestControllerFailure:
    def test_crash_stops_g1_before_pending_arm_command_can_publish(self, make_robot):
        in_tick = threading.Event()
        sender_started = threading.Event()
        failure = ValueError("inference failed")

        class CrashingController(LocomotionOnlyController):
            def run_step(self, action, state):
                in_tick.set()
                assert sender_started.wait(timeout=2)
                raise failure

        factory, mocks = make_robot
        robot = arm_for_publish(factory(controller=CrashingController()), mocks)
        g1(robot)._lowstate = decoded_lowstate()
        robot._thread = threading.Thread(target=robot._loop)
        robot._thread.start()

        def send_arm_command():
            sender_started.set()
            return robot.send_action({"kLeftElbow.q": 0.3})

        assert in_tick.wait(timeout=2)
        with ThreadPoolExecutor(1) as pool, pytest.raises(RuntimeError, match="Controller stopped") as err:
            pool.submit(send_arm_command).result(timeout=2)
        assert err.value.__cause__ is failure
        robot._thread.join(timeout=2)
        assert not robot._thread.is_alive()
        for call in (robot.get_observation, robot.reset, lambda: robot.send_action({"remote.lx": 1.0})):
            with pytest.raises(RuntimeError, match="Controller stopped") as err:
                call()
            assert err.value.__cause__ is failure
        mocks["publisher_mock"].Write.assert_called_once()
        for joint in robot.joint_index:
            cmd = robot.msg.motor_cmd[joint.value]
            assert (cmd.kp, cmd.kd, cmd.tau) == (0, 0, 0)
        robot.disconnect()

    @pytest.mark.parametrize("stage", ["read_state", "write_joint_targets"])
    def test_stop_failure_does_not_mask_tick_failure(self, make_robot, stage):
        factory, mocks = make_robot
        robot = arm_for_publish(factory(controller=LocomotionOnlyController()), mocks)
        inner = g1(robot)
        inner._lowstate = decoded_lowstate()
        failure = OSError(stage)
        with (
            patch.object(inner, stage, side_effect=failure),
            patch.object(inner, "stop", side_effect=OSError("transport unavailable")) as stop,
        ):
            robot._loop()
            stop.assert_called_once_with()
        with pytest.raises(RuntimeError, match="Controller stopped") as err:
            robot.send_action({"kLeftElbow.q": 0.3})
        assert err.value.__cause__ is failure
        mocks["publisher_mock"].Write.assert_not_called()

    def test_reconnect_after_crash_uses_fresh_state_and_no_old_command(self, make_robot):
        recovered = threading.Event()

        class ControllerStub(LocomotionOnlyController):
            def run_step(self, action, state):
                if action:
                    raise ValueError("bad command")
                if state.q[0] == 0.75:
                    recovered.set()
                return {}

        factory, mocks = make_robot
        robot = hardware_mode(factory(controller=ControllerStub()))
        robot.connect()
        robot.send_action({"remote.lx": 1.0})
        robot._thread.join(timeout=2)
        with pytest.raises(RuntimeError, match="Controller stopped"):
            robot.connect()  # A second connect must not clear the fault on a live session.
        robot.disconnect()
        mocks["lowstate_msg"].motor_state[0].q = 0.75
        robot.connect()
        assert recovered.wait(timeout=2), "reconnected controller never ticked with the new state"
        assert robot.get_observation()["kLeftHipPitch.q"] == 0.75


class TestDisconnect:
    def test_zero_torque_is_the_last_word(self, make_robot):
        """Going passive is only meaningful as the final command on the wire.

        The controller thread publishes at its own rate, so it has to be stopped and joined
        before the zero-gain command; otherwise its next tick re-stiffens the joints and the
        robot never actually goes limp.
        """
        published = []
        tick_started = threading.Event()

        class SlowController(LocomotionOnlyController):
            """Spends time in inference, so a tick is under way when shutdown begins."""

            def run_step(self, action, state):
                tick_started.set()
                time.sleep(0.05)
                published.append("controller")
                return {}

        factory, mocks = make_robot
        robot = arm_for_publish(hardware_mode(factory(controller=SlowController())), mocks)
        g1(robot).stop = lambda: published.append("zero_torque")
        g1(robot)._lowstate = decoded_lowstate()
        robot._thread = threading.Thread(target=robot._loop)
        robot._thread.start()
        assert tick_started.wait(timeout=1.0), "controller loop never started a tick"

        robot.disconnect()

        assert "zero_torque" in published
        after_going_passive = published[published.index("zero_torque") :]
        assert "controller" not in after_going_passive, "controller published after zero torque"

    def test_simulation_skips_zero_torque(self, make_robot):
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks)  # the fixture builds simulated robots
        calls = []
        robot.stop = lambda: calls.append("zero_torque")

        robot.disconnect()

        assert calls == []


# ---------------------------------------------------------------------------
# Controller input plumbing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("override_gains_and_torque", [False, True], ids=["configured", "overrides"])
def test_position_command_serializes_motor_fields(make_robot, override_gains_and_torque):
    defaults = pytest.importorskip("unitree_sdk2py.idl.default")
    messages = pytest.importorskip("unitree_sdk2py.idl.unitree_hg.msg.dds_")
    factory, mocks = make_robot
    robot = arm_for_publish(factory(), mocks)
    robot.msg = defaults.unitree_hg_msg_dds__LowCmd_()
    joint = G1_29_JointIndex.kRightShoulderPitch
    untouched_joint = G1_29_JointIndex.kRightShoulderRoll
    for index in (joint.value, untouched_joint.value):
        command = robot.msg.motor_cmd[index]
        command.mode, command.reserve = 1, 3
        command.q, command.dq, command.kp, command.kd, command.tau = -0.5, 4.0, 12.0, 2.0, 1.5
    untouched_before = robot.msg.motor_cmd[untouched_joint.value].serialize()
    expected = {"q": 0.2, "dq": 0.0, "kp": 50.0, "kd": 1.0, "tau": 0.0}
    overrides = {}
    if override_gains_and_torque:
        # Distinct values per joint also catch incorrect DDS-slot indexing.
        overrides = {
            "kp": np.arange(NUM_MOTORS, dtype=np.float32) + 10.0,
            "kd": np.arange(NUM_MOTORS, dtype=np.float32) + 0.5,
            "tau": np.arange(NUM_MOTORS, dtype=np.float32) - 30.0,
        }
        expected.update(kp=32.0, kd=22.5, tau=-8.0)
    payloads = []
    # Serialize at the transport boundary; no DDS participant or robot is needed.
    mocks["publisher_mock"].Write.side_effect = lambda msg: payloads.append(msg.serialize())

    robot.publish_lowcmd({f"{joint.name}.q": 0.2}, **overrides)

    mocks["publisher_mock"].Write.assert_called_once_with(robot.msg)
    decoded = messages.LowCmd_.deserialize(payloads[0])
    command = decoded.motor_cmd[joint.value]
    # A Python-only `qd` attribute is not serialized and would leave dq at 4.0.
    for field, value in expected.items():
        assert getattr(command, field) == pytest.approx(value), field
    assert command.mode == 1
    assert command.reserve == 3
    assert decoded.motor_cmd[untouched_joint.value].serialize() == untouched_before


class TestControllerInput:
    def test_starts_empty(self, make_robot):
        """Controllers read missing joystick keys as zero, and SONIC holds its neutral token."""
        factory, _ = make_robot
        robot = factory(controller=TokenController())
        assert robot.command == {}

    def test_action_values_are_merged_in(self, make_robot):
        factory, mocks = make_robot
        robot = arm_for_publish(factory(controller=TokenController()), mocks)

        robot.send_action({"remote.lx": 0.5, "motion_token.0.pos": 1.5})

        assert robot.command["remote.lx"] == 0.5
        assert robot.command["motion_token.0.pos"] == 1.5

    def test_none_values_are_skipped(self, make_robot):
        factory, mocks = make_robot
        robot = arm_for_publish(factory(controller=TokenController()), mocks)

        robot.send_action({"remote.lx": 0.5})
        robot.send_action({"remote.lx": None})

        assert robot.command["remote.lx"] == 0.5

    def test_partial_update_keeps_keys(self, make_robot):
        """The controller thread reads a snapshot; stale axes must not be dropped."""
        factory, mocks = make_robot
        robot = arm_for_publish(factory(controller=TokenController()), mocks)

        robot.send_action({"remote.lx": 0.5, "remote.ly": -0.5})
        robot.send_action({"remote.lx": 0.25})

        assert robot.command["remote.lx"] == 0.25
        assert robot.command["remote.ly"] == -0.5

    def test_ticks_run_the_command_and_publish_with_controller_gains(self, make_robot):
        seen = []
        knee = G1_29_JointIndex.kLeftKnee

        class RecordingController(TokenController):
            def run_step(self, action, state):
                seen.append(action)
                return {f"{knee.name}.q": 0.42}

        factory, mocks = make_robot
        controller = RecordingController()
        controller.kp = np.full(NUM_MOTORS, 33.0, np.float32)
        robot = arm_for_publish(factory(controller=controller), mocks)
        g1(robot)._lowstate = decoded_lowstate()
        robot.send_action({"motion_token.0.pos": 1.5})

        robot._thread = threading.Thread(target=robot._loop)
        robot._thread.start()
        deadline = time.monotonic() + 1.0
        while not seen and time.monotonic() < deadline:
            time.sleep(0.005)
        robot._stop.set()
        robot._thread.join(timeout=1.0)

        assert seen[0]["motion_token.0.pos"] == 1.5
        cmd = robot.msg.motor_cmd[knee.value]
        assert cmd.q == pytest.approx(0.42)
        assert cmd.kp == pytest.approx(33.0)


class TestEmbodimentDriver:
    def test_g1_29_simulation_connect_uses_existing_backend(self, make_robot):
        factory, _ = make_robot
        robot = factory()
        env = SimpleNamespace(step=MagicMock(), reset=MagicMock(), close=MagicMock())
        wrapper = {"hub_env": [SimpleNamespace(envs=[env])]}
        with patch("lerobot.envs.make_env", return_value=wrapper) as make_env:
            try:
                robot.connect()
                assert robot.is_connected
                assert robot.sim_env is env
                make_env.assert_called_once_with(robot.config.sim_env)
                assert robot.config.sim_env.trust_remote_code
                assert robot.config.sim_env.end_effector == robot.config.end_effector
                robot._ChannelFactoryInitialize.assert_called_once_with(0, "lo")
                for joint in robot.joint_index:
                    command = robot.msg.motor_cmd[joint.value]
                    assert command.mode == 1
                    assert command.q == pytest.approx(joint.value * 0.1)
                    assert command.kp == robot.config.kp[joint.value]
            finally:
                robot.disconnect()
        env.close.assert_called_once()
        assert not robot.subscribe_thread.is_alive()

    def test_g1_23_hardware_connect_uses_existing_backend(self, make_robot):
        factory, _ = make_robot
        robot = hardware_mode(factory(embodiment="g1_23"))
        with patch("lerobot.envs.make_env") as make_env:
            try:
                robot.connect()
                assert robot.is_connected
                assert robot.sim_env is None
                make_env.assert_not_called()
                robot._ChannelFactoryInitialize.assert_called_once_with(0, config=robot.config)
                for joint in robot.joint_index:
                    command = robot.msg.motor_cmd[joint.value]
                    assert command.mode == 1
                    assert command.q == pytest.approx(joint.value * 0.1)
                    assert command.kp == robot.config.kp[joint.value]
            finally:
                robot.disconnect()
        assert not robot.subscribe_thread.is_alive()

    def test_g1_23_simulation_is_rejected_before_transport(self, make_robot):
        factory, _ = make_robot
        robot = factory(embodiment="g1_23")
        with (
            patch("lerobot.envs.make_env") as make_env,
            pytest.raises(NotImplementedError, match="Simulation is not implemented"),
        ):
            robot.connect()
        make_env.assert_not_called()
        robot._ChannelFactoryInitialize.assert_not_called()
        assert robot.subscribe_thread is None

    @pytest.mark.parametrize("embodiment,count", [("g1_29", 29), ("g1_23", 23)])
    def test_selected_features_and_factory(self, make_robot, embodiment, count):
        factory, _ = make_robot
        robot = factory(embodiment=embodiment)
        expected = {f"{joint.name}.q" for joint in robot.joint_index}
        assert len(expected) == count
        assert set(robot.action_features) == expected
        assert set(robot.observation_features) == expected
        from lerobot.robots.utils import make_robot_from_config

        other = make_robot_from_config(robot.config)
        assert type(other) is type(robot)
        assert other.embodiment is robot.embodiment

    def test_sparse_feedback_uses_wire_indices(self, make_robot):
        factory, mocks = make_robot
        robot = factory(embodiment="g1_23")
        robot.lowstate_subscriber = mocks["subscriber_mock"]

        def receive_once():
            robot._shutdown_event.set()
            return mocks["lowstate_msg"]

        robot.lowstate_subscriber.Read.side_effect = receive_once
        robot._subscribe_lowstate()
        obs = robot.get_observation()
        for joint in robot.joint_index:
            assert obs[f"{joint.name}.q"] == pytest.approx(joint.value * 0.1)
            assert obs[f"{joint.name}.dq"] == pytest.approx(joint.value * 0.01)
            assert obs[f"{joint.name}.tau"] == pytest.approx(joint.value * 0.001)
        assert len([key for key in obs if key.endswith(".q")]) == 23
        assert len(robot._lowstate.motor_state) == NUM_MOTORS
        transport_q = np.array([state.q for state in robot._lowstate.motor_state], dtype=np.float32)
        transport_dq = np.array([state.dq for state in robot._lowstate.motor_state], dtype=np.float32)
        assert np.isfinite(transport_q).all()
        assert np.isfinite(transport_dq).all()
        assert robot._lowstate.motor_state[20].q == pytest.approx(2.0)

    def test_sparse_publication_clears_inactive_and_reserved_slots(self, make_robot):
        factory, mocks = make_robot
        robot = hardware_mode(arm_for_publish(factory(embodiment="g1_23"), mocks))
        for command in robot.msg.motor_cmd:
            command.mode = 1
            command.dq = command.kp = command.kd = command.tau = 123.0
        robot.publish_lowcmd({"kRightShoulderPitch.q": 0.4, "kLeftWristPitch.q": 0.9})
        active = {joint.value for joint in robot.joint_index}
        assert robot.msg.motor_cmd[22].q == pytest.approx(0.4)
        assert robot.msg.motor_cmd[15].q == -1.0  # Partial commands preserve active joints.
        for index, command in enumerate(robot.msg.motor_cmd):
            if index not in active:
                assert (command.mode, command.q, command.dq, command.kp, command.kd, command.tau) == (0,) * 6
        mocks["crc_mock"].Crc.assert_called_once_with(robot.msg)

    @pytest.mark.parametrize("embodiment", ["g1_29", "g1_23"])
    def test_gravity_scatter_uses_arm_order_not_contiguous_offsets(self, make_robot, embodiment):
        factory, mocks = make_robot
        robot = arm_for_publish(factory(embodiment=embodiment), mocks)
        # Inject a solver contract only. G1-23 solver construction stays unsupported.
        robot.config.gravity_compensation = True
        robot.arm_ik = MagicMock()
        torques = np.arange(len(robot.arm_index), dtype=float) + 0.5
        robot.arm_ik.solve_tau.return_value = torques
        action = {f"{joint.name}.q": i / 10 for i, joint in enumerate(robot.arm_index)}
        robot.send_action(action)
        np.testing.assert_array_equal(
            robot.arm_ik.solve_tau.call_args.args[0], np.array(list(action.values()), dtype=np.float32)
        )
        for i, joint in enumerate(robot.arm_index):
            assert robot.msg.motor_cmd[joint.value].tau == torques[i]

    def test_reset_selects_only_active_joints(self, make_robot):
        factory, mocks = make_robot
        robot = sim_ready(arm_for_publish(factory(embodiment="g1_23"), mocks))
        pose = [0.0] * NUM_MOTORS
        for joint in robot.joint_index:
            pose[joint.value] = joint.value / 100
        robot.reset(default_positions=pose)
        for joint in robot.joint_index:
            assert robot.msg.motor_cmd[joint.value].q == pose[joint.value]
        assert robot.msg.motor_cmd[20].q == 0
        robot.sim_env.reset.assert_called_once()

    def test_legacy_lowstate_alias_keeps_transport_width(self):
        from lerobot.robots.unitree_g1.unitree_g1 import G1_29_LowState, G1LowState

        assert G1_29_LowState is G1LowState
        assert len(G1LowState().motor_state) == NUM_MOTORS

    def test_sparse_zero_torque_command(self, make_robot):
        factory, mocks = make_robot
        robot = arm_for_publish(factory(embodiment="g1_23"), mocks)
        robot.stop()  # No readable lowstate is needed to disable the motors.
        for joint in robot.joint_index:
            command = robot.msg.motor_cmd[joint.value]
            assert (command.kp, command.kd, command.tau) == (0.0, 0.0, 0.0)
