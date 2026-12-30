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
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any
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
from lerobot.utils.constants import ACTION, OBS_STATE

TOKEN_DIM = 64

# What the `make_robot` fixture is: a factory of mocked G1s, and the SDK mocks they are built over.
MakeRobot = tuple[Callable[..., Any], dict[str, Any]]

# ---------------------------------------------------------------------------
# Controller stubs
# ---------------------------------------------------------------------------


def at_zero(controller: Controller, **targets: float) -> dict[str, float]:
    """A complete set of targets for `controller`: zero, except the joints given by name."""
    return {**dict.fromkeys(controller.target_joint_names, 0.0), **{f"{k}.q": v for k, v in targets.items()}}


# One tick per session unless a test sets a faster rate: the wire is then quiet once start() returns.
ONE_TICK = 3600.0


class TokenController(Controller):
    """Stand-in for SonicWholeBodyController: declares its own action and proprio spaces."""

    control_dt = ONE_TICK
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
        return at_zero(self)

    def reset(self) -> None:
        self.reset_calls += 1

    def observation_state(self) -> dict[str, float]:
        return dict.fromkeys(self.observation_features, 0.0)


class LocomotionOnlyController(Controller):
    """Stand-in for GR00T/Holosoma: takes the joystick, leaves the arms to the caller."""

    control_dt = ONE_TICK
    state_joint_names = G1_POLICY_JOINTS
    target_joint_names = G1_LOCOMOTION_JOINTS
    optional_target_joint_names = G1_OPTIONAL_WAIST_JOINTS
    action_features = dict.fromkeys(REMOTE_KEYS, float)
    allow_passthrough = True

    def run_step(self, action: RobotAction, state: LowLevelState) -> dict[str, float]:
        return at_zero(self)

    def reset(self) -> None:
        pass


def make_camera_config(width: int = 640, height: int = 480, use_depth: bool = False) -> SimpleNamespace:
    """Duck-typed camera config.

    ``_cameras_ft`` reads the resolution/rgb/depth attributes, and ``RobotConfig`` validates
    that width, height and fps are all set.
    """
    return SimpleNamespace(width=width, height=height, fps=30, use_rgb=True, use_depth=use_depth)


# ---------------------------------------------------------------------------
# SDK mocks
# ---------------------------------------------------------------------------


def _make_lowstate_msg_mock() -> MagicMock:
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


def _make_sdk_mocks() -> dict[str, Any]:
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
def make_robot() -> Iterator[MakeRobot]:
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

        def _factory(
            controller: Controller | None = None, cameras: dict[str, Any] | None = None, **config_kwargs: Any
        ) -> Any:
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


def g1(robot: Any) -> Any:
    """The UnitreeG1 itself, under a ControlledRobot when a controller runs it."""
    return getattr(robot, "robot", robot)


def decoded_lowstate(q: float = 0.0, dq: float = 0.0) -> Any:
    """A lowstate whose every field decodes, for tests that run the controller loop."""
    from lerobot.robots.unitree_g1.unitree_g1 import G1LowState

    lowstate = G1LowState()
    for motor in lowstate.motor_state:
        motor.q, motor.dq = q, dq
    lowstate.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
    lowstate.imu_state.gyroscope = [0.0, 0.0, 0.0]
    return lowstate


def arm_for_publish(robot: Any, mocks: dict[str, Any], kp_value: float = 50.0, kd_value: float = 1.0) -> Any:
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


def start(robot: Any, mocks: dict[str, Any]) -> Any:
    """Connect a controlled G1 over the mocked transport, and return once its first tick is published.

    Each controller write is recorded in ``g1(robot).written`` as ``(targets, kp, kd)``. On a robot
    switched to hardware mode the three-second homing sweep is skipped.
    """
    inner = g1(robot)
    inner.written = []
    ticked = threading.Event()
    write = inner.write_joint_targets

    def record_write(
        targets: dict[str, float], kp: np.ndarray | None = None, kd: np.ndarray | None = None
    ) -> None:
        write(targets, kp=kp, kd=kd)
        inner.written.append((dict(targets), kp, kd))
        ticked.set()

    inner.write_joint_targets = record_write
    env = SimpleNamespace(step=MagicMock(), reset=MagicMock(), close=MagicMock())
    with ExitStack() as stack:
        stack.enter_context(
            patch("lerobot.envs.make_env", return_value={"hub_env": [SimpleNamespace(envs=[env])]})
        )
        if not inner.config.is_simulation:
            stack.enter_context(patch.object(inner, "reset"))
        robot.connect()
    assert ticked.wait(timeout=2), "the controller never published a tick"
    for cmd in inner.msg.motor_cmd:
        cmd.q = -1.0  # sentinel: joints untouched from here on keep this value
    mocks["publisher_mock"].Write.reset_mock()
    return robot


def wait_until(predicate: Callable[[], bool], what: str = "condition") -> None:
    deadline = time.monotonic() + 2.0
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.002)


def published_targets(robot: Any) -> dict[str, float]:
    return {motor.name: robot.msg.motor_cmd[motor.value].q for motor in G1_29_JointIndex}


def hardware_mode(robot: Any) -> Any:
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
    def test_starts_disconnected(self, make_robot: MakeRobot) -> None:
        factory, _ = make_robot
        robot = factory()
        assert not robot.is_connected

    def test_observation_empty_before_connect(self, make_robot: MakeRobot) -> None:
        factory, _ = make_robot
        assert factory().get_observation() == {}

    def test_disconnect_is_safe_before_connect(self, make_robot: MakeRobot) -> None:
        factory, _ = make_robot
        factory().disconnect()

    def test_name_and_config_class(self, make_robot: MakeRobot) -> None:
        factory, _ = make_robot
        robot = factory()
        assert robot.name == "unitree_g1"
        assert robot.config_class is UnitreeG1Config

    def test_g1_exposes_low_level_control(self, make_robot: MakeRobot) -> None:
        from lerobot.controllers import LowLevelControl

        factory, _ = make_robot
        assert isinstance(factory(), LowLevelControl)

    def test_controller_wraps_the_robot(self, make_robot: MakeRobot) -> None:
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
    def test_config_controller_builds_a_controlled_robot(self, make_robot: MakeRobot) -> None:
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

    def test_legacy_controller_name_builds_the_same_controlled_robot(self, make_robot: MakeRobot) -> None:
        from lerobot.controllers import ControlledRobot, GrootLocomotionConfig
        from lerobot.robots.utils import make_robot_from_config

        factory, _ = make_robot
        with pytest.warns(FutureWarning, match="--robot.controller.type=gr00t_locomotion"):
            config = UnitreeG1Config(
                is_simulation=True, gravity_compensation=False, controller="GrootLocomotionController"
            )
        controller = LocomotionOnlyController()
        with patch("lerobot.controllers.make_controller", return_value=controller) as make:
            robot = make_robot_from_config(config)
        make.assert_called_once_with(GrootLocomotionConfig())
        assert isinstance(robot, ControlledRobot)

    def test_driver_built_directly_refuses_to_run_without_its_controller(self, make_robot: MakeRobot) -> None:
        """UnitreeG1(config) builds the driver alone: connecting it would skip the controller in silence."""
        from lerobot.controllers import GrootLocomotionConfig

        factory, _ = make_robot
        robot = hardware_mode(factory())
        robot.config.controller = GrootLocomotionConfig()

        with pytest.raises(
            RuntimeError, match=r"'gr00t_locomotion' controller.*make_robot_from_config\(config\)"
        ):
            robot.connect()

        robot._ChannelFactoryInitialize.assert_not_called()
        assert not robot.is_connected

    def test_driver_built_directly_connects_without_a_controller(self, make_robot: MakeRobot) -> None:
        factory, _ = make_robot
        robot = hardware_mode(factory())
        robot.connect()
        assert robot.is_connected
        robot.disconnect()


# ---------------------------------------------------------------------------
# Feature schemas
# ---------------------------------------------------------------------------


class TestObservationFeatures:
    def test_no_controller_joint_positions(self, make_robot: MakeRobot) -> None:
        factory, _ = make_robot
        features = factory().observation_features
        assert len(features) == NUM_MOTORS
        assert set(features) == {f"{joint.name}.q" for joint in G1_29_JointIndex}

    def test_whole_body_replaces_state(self, make_robot: MakeRobot) -> None:
        """Regression: merging the 29 joint keys with the 64-D token gave a 93-D state and
        broke inference against a checkpoint trained on the token echo alone."""
        factory, _ = make_robot
        controller = TokenController()
        features = factory(controller=controller).observation_features

        assert len(features) == TOKEN_DIM
        assert set(features) == set(controller.observation_features)
        assert not [key for key in features if key.endswith(".q")]

    def test_locomotion_keeps_joint_state(self, make_robot: MakeRobot) -> None:
        """Controllers that declare no proprio features must not lose the joint keys."""
        factory, _ = make_robot
        features = factory(controller=LocomotionOnlyController()).observation_features
        assert set(features) == {f"{joint.name}.q" for joint in G1_29_JointIndex}

    def test_camera_loss_rejects_task_commands_but_keeps_balance_running(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        robot = start(
            factory(controller=LocomotionOnlyController(), cameras={"head": make_camera_config()}), mocks
        )
        robot.send_action({"remote.ly": 0.4})
        with robot.robot.control_lock:
            robot.robot.cameras["head"].is_connected = False
            with pytest.raises(RuntimeError, match="camera"):
                robot.send_action({"remote.ly": 0.5, "kLeftElbow.q": 0.7})
            assert not robot._command
            assert robot.robot.read_state() is not None
            robot.robot.cameras["head"].is_connected = True
        assert robot.send_action({"remote.ly": 0.1}) == {"remote.ly": 0.1}

    def test_cameras_are_added_alongside_state(self, make_robot: MakeRobot) -> None:
        factory, _ = make_robot
        robot = factory(controller=TokenController(), cameras={"ego_view": make_camera_config()})
        features = robot.observation_features

        assert len(features) == TOKEN_DIM + 1
        assert features["ego_view"] == (480, 640, 3)

    def test_depth_camera_adds_a_second_entry(self, make_robot: MakeRobot) -> None:
        factory, _ = make_robot
        robot = factory(cameras={"ego_view": make_camera_config(use_depth=True)})
        features = robot.observation_features

        assert features["ego_view"] == (480, 640, 3)
        assert features["ego_view_depth"] == (480, 640, 1)


class TestActionFeatures:
    def test_no_controller_is_full_joint_teleop(self, make_robot: MakeRobot) -> None:
        factory, _ = make_robot
        features = factory().action_features
        assert set(features) == {f"{joint.name}.q" for joint in G1_29_JointIndex}

    def test_whole_body_owns_action_space(self, make_robot: MakeRobot) -> None:
        factory, _ = make_robot
        controller = TokenController()
        features = factory(controller=controller).action_features

        assert len(features) == TOKEN_DIM
        assert set(features) == set(controller.action_features)

    def test_locomotion_gets_arms_joystick(self, make_robot: MakeRobot) -> None:
        factory, _ = make_robot
        features = factory(controller=LocomotionOnlyController()).action_features

        expected = {f"{joint.name}.q" for joint in G1_29_JointArmIndex} | set(REMOTE_KEYS)
        assert set(features) == expected
        assert len(features) == len(G1_29_JointArmIndex) + len(REMOTE_KEYS)

    def test_token_observation_is_exactly_what_is_advertised(self, make_robot: MakeRobot) -> None:
        """The 64 token values and the camera frames, not those on top of the G1's own telemetry."""
        factory, mocks = make_robot
        robot = start(factory(controller=TokenController(), cameras={"head": make_camera_config()}), mocks)

        observation = robot.get_observation()

        assert set(observation) == set(robot.observation_features)
        assert len(observation) == TOKEN_DIM + 1
        assert len(g1(robot).get_observation()) > len(observation)

    def test_locomotion_observation_keeps_the_wireless_remote(self, make_robot: MakeRobot) -> None:
        """The G1 teleoperator reads the joystick from the robot's observation."""
        factory, mocks = make_robot
        robot = start(factory(controller=LocomotionOnlyController()), mocks)
        before = g1(robot)._lowstate.received_at
        observation = robot.get_observation()
        assert "wireless_remote" in observation
        assert before <= observation["wireless_remote_received_at"] <= g1(robot)._lowstate.received_at
        assert "wireless_remote_received_at" not in robot.observation_features

    def test_token_spaces_match(self, make_robot: MakeRobot) -> None:
        """A token policy consumes its own previous action as state; both must be 64-D."""
        factory, _ = make_robot
        robot = factory(controller=TokenController())
        assert len(robot.action_features) == len(robot.observation_features) == TOKEN_DIM


# ---------------------------------------------------------------------------
# Rollout hold contract
# ---------------------------------------------------------------------------


def thread_safe(robot: Any) -> Any:
    """Wrap in rollout's robot wrapper, whose hold contract gates remote admission."""
    pytest.importorskip("datasets", reason="lerobot.rollout requires datasets")
    from lerobot.rollout.robot_wrapper import ThreadSafeRobot

    return ThreadSafeRobot(robot)


class TestPositionHold:
    @pytest.mark.dataset
    def test_token_controller_is_holdable(self, make_robot: MakeRobot) -> None:
        """Re-sending the last token keeps the SONIC decoder balancing, so it can be retained."""
        factory, _ = make_robot
        robot = factory(controller=TokenController())

        assert robot.supports_position_hold
        thread_safe(robot).configure_hold()

    @pytest.mark.dataset
    def test_locomotion_controller_is_not_holdable(self, make_robot: MakeRobot) -> None:
        """Joystick velocities cannot be retained as a target."""
        factory, _ = make_robot
        robot = factory(controller=LocomotionOnlyController())

        assert not robot.supports_position_hold
        with pytest.raises(ValueError, match="position-hold"):
            thread_safe(robot).configure_hold()

    @pytest.mark.dataset
    def test_raw_joint_control_is_not_holdable(self, make_robot: MakeRobot) -> None:
        factory, _ = make_robot
        robot = factory()

        assert not robot.supports_position_hold
        with pytest.raises(ValueError, match="position-hold"):
            thread_safe(robot).configure_hold()

    @pytest.mark.dataset
    def test_hold_before_first_command_replays_the_echoed_token(self, make_robot: MakeRobot) -> None:
        """Until a policy action arrives, the hold replays the token the controller echoes as
        state, so the echo must use the action keys (SONIC seeds it with the neutral token)."""
        factory, mocks = make_robot
        controller = TokenController()
        echo = {key: 0.01 * i for i, key in enumerate(controller.observation_features)}
        controller.observation_state = lambda: dict(echo)
        robot = start(factory(controller=controller), mocks)
        wrapper = thread_safe(robot)
        wrapper.configure_hold()

        wrapper.get_observation()
        with patch.object(robot, "send_action", wraps=robot.send_action) as send:
            wrapper.hold()

        send.assert_called_once_with(echo)


# ---------------------------------------------------------------------------
# Recording and rollout features
# ---------------------------------------------------------------------------

ARM_KEYS = tuple(f"{joint.name}.q" for joint in G1_29_JointArmIndex)
FULL_KEYS = (*ARM_KEYS, *REMOTE_KEYS)


@pytest.mark.dataset
@pytest.mark.parametrize(
    "teleop_keys,recorded_keys",
    [
        pytest.param(REMOTE_KEYS, REMOTE_KEYS, id="joystick-only"),
        pytest.param(FULL_KEYS[::-1], FULL_KEYS, id="reversed-teleop"),
    ],
)
def test_record_keeps_each_controller_input_under_its_name(
    make_robot: MakeRobot, tmp_path: Path, teleop_keys: tuple[str, ...], recorded_keys: tuple[str, ...]
) -> None:
    """One recorded frame holds the teleoperator's values in the robot's order, whatever order it sends."""
    pytest.importorskip("datasets")
    from lerobot.configs import DatasetRecordConfig
    from lerobot.scripts import lerobot_record
    from lerobot.teleoperators import Teleoperator
    from lerobot.teleoperators.unitree_g1 import UnitreeG1TeleoperatorConfig

    factory, mocks = make_robot
    robot = start(factory(controller=LocomotionOnlyController()), mocks)
    # A distinct value per key, exact in float32, exposes a value recorded under another name.
    action = {key: (FULL_KEYS.index(key) + 1) / 64 for key in teleop_keys}
    teleop = MagicMock(spec=Teleoperator, action_features=dict.fromkeys(teleop_keys, float))
    teleop.get_action.return_value = action
    cfg = lerobot_record.RecordConfig(
        robot=robot.config,
        teleop=UnitreeG1TeleoperatorConfig(),
        dataset=DatasetRecordConfig(
            repo_id="test/g1",
            root=tmp_path / "g1",
            single_task="test",
            num_episodes=1,
            episode_time_s=0.001,
            video=False,
            push_to_hub=False,
        ),
        play_sounds=False,
    )
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
    with (
        patch.object(lerobot_record, "make_robot_from_config", return_value=robot),
        patch.object(lerobot_record, "make_teleoperator_from_config", return_value=teleop),
        patch.object(lerobot_record, "init_keyboard_listener", return_value=(None, events)),
    ):
        dataset = lerobot_record.record(cfg)

    frame = dataset.hf_dataset[0]
    assert dataset.features[ACTION]["names"] == list(recorded_keys)
    np.testing.assert_array_equal(frame[ACTION], [action[key] for key in recorded_keys])
    assert dataset.features[OBS_STATE]["names"] == [f"{joint.name}.q" for joint in G1_29_JointIndex]
    np.testing.assert_allclose(frame[OBS_STATE], per_slot(feedback_q), atol=1e-6)


def build_g1_rollout(
    robot: Any,
    policy_keys: tuple[str, ...],
    *,
    named: bool = False,
    strategy: str | None = None,
    teleop_keys: tuple[str, ...] = REMOTE_KEYS,
) -> Any:
    """Build a local rollout context over a stub policy that outputs `policy_keys`.

    With a recording `strategy`, the teleoperator sends the joystick alone and its processor adds arm targets.
    """
    pytest.importorskip("datasets")
    from lerobot.configs import DatasetRecordConfig, FeatureType, PolicyFeature
    from lerobot.policies import ACTConfig, PI05Config
    from lerobot.processor import (
        HoldUncommandedJointsProcessorStep,
        PolicyProcessorPipeline,
        make_default_teleop_action_processor,
    )
    from lerobot.rollout import DAggerStrategyConfig, EpisodicStrategyConfig, RolloutConfig, context
    from lerobot.teleoperators import Teleoperator
    from lerobot.teleoperators.unitree_g1 import UnitreeG1TeleoperatorConfig

    policy_kwargs: dict[str, Any] = {
        "device": "cpu",
        "pretrained_path": Path("unused"),
        "output_features": {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(len(policy_keys),))},
    }
    policy = (
        PI05Config(**policy_kwargs, action_feature_names=list(policy_keys))
        if named
        else ACTConfig(**policy_kwargs)
    )
    # The teleop processor must not affect a policy-only rollout or a reset between episodes.
    processor = make_default_teleop_action_processor()
    processor.steps = [HoldUncommandedJointsProcessorStep(ARM_KEYS)]
    recording: dict[str, Any] = {}
    if strategy is not None:
        recording = {
            "strategy": DAggerStrategyConfig() if strategy == "dagger" else EpisodicStrategyConfig(),
            "teleop": UnitreeG1TeleoperatorConfig(),
            "dataset": DatasetRecordConfig(repo_id="test/rollout_g1", push_to_hub=False),
        }
    teleop = MagicMock(spec=Teleoperator, action_features=dict.fromkeys(teleop_keys, float))
    teleop.name = "mock_teleop"
    cfg = RolloutConfig(robot=robot.config, policy=policy, device="cpu", tf32=None, **recording)
    pipelines = (PolicyProcessorPipeline([]), PolicyProcessorPipeline([]))
    with (
        patch.object(context, "make_robot_from_config", return_value=robot),
        patch.object(context, "make_teleoperator_from_config", return_value=teleop),
        patch.object(context, "_load_pretrained_policy"),
        patch.object(context, "make_pre_post_processors", return_value=pipelines),
        patch.object(context, "create_inference_engine"),
        patch.object(context, "_build_rollout_dataset", return_value=None),
    ):
        return context.build_rollout_context(cfg, threading.Event(), teleop_action_processor=processor)


@pytest.mark.dataset
@pytest.mark.parametrize(
    "policy_keys,named,strategy",
    [
        pytest.param(REMOTE_KEYS, False, None, id="joystick-policy"),
        pytest.param(FULL_KEYS, False, None, id="arms-and-joystick-policy"),
        pytest.param(FULL_KEYS[::-1], True, None, id="named-checkpoint-order"),
        # The operator may move the arms during an unrecorded reset, even if the policy cannot.
        pytest.param(REMOTE_KEYS, False, "episodic", id="arm-targets-only-in-reset"),
        pytest.param(FULL_KEYS, False, "dagger", id="processed-correction-matches-policy"),
    ],
)
def test_local_rollout_dispatches_and_records_the_policy_keys(
    make_robot: MakeRobot, policy_keys: tuple[str, ...], named: bool, strategy: str | None
) -> None:
    pytest.importorskip("datasets")
    import torch

    from lerobot.rollout.strategies.core import send_next_action
    from lerobot.utils.action_interpolator import ActionInterpolator

    factory, _ = make_robot
    robot = hardware_mode(factory(controller=LocomotionOnlyController()))
    ctx = build_g1_rollout(robot, policy_keys, named=named, strategy=strategy)

    assert robot.is_connected
    assert ctx.data.dataset_features[ACTION]["names"] == list(policy_keys)
    observation = {f"{joint.name}.q": 0.0 for joint in G1_29_JointIndex}
    assert ctx.data.dataset_features[OBS_STATE]["names"] == list(observation)

    # Check the value reaching each command, including a checkpoint in reverse order.
    expected = {key: (i + 1) / 64 for i, key in enumerate(policy_keys)}
    ctx.policy.inference.dispatch_allowed.return_value = True
    ctx.policy.inference.get_action.return_value = torch.tensor(list(expected.values()))
    with patch.object(robot, "send_action", side_effect=dict) as send:
        send_next_action(observation, observation, ctx, ActionInterpolator(multiplier=1))
    send.assert_called_once_with(expected)


@pytest.mark.dataset
@pytest.mark.parametrize(
    "policy_keys,teleop_keys,error",
    [
        pytest.param(REMOTE_KEYS, REMOTE_KEYS, "unknown.*kLeftElbow", id="processor-adds-arms"),
        pytest.param(
            FULL_KEYS, ("action.remote.lx", *REMOTE_KEYS[1:]), "unknown.*action.remote.lx", id="prefixed-key"
        ),
    ],
)
def test_dagger_rejects_corrections_the_policy_cannot_output_before_connecting(
    make_robot: MakeRobot, policy_keys: tuple[str, ...], teleop_keys: tuple[str, ...], error: str
) -> None:
    factory, _ = make_robot
    robot = factory(controller=LocomotionOnlyController())
    with patch.object(robot, "connect") as connect, pytest.raises(ValueError, match=error):
        build_g1_rollout(robot, policy_keys, strategy="dagger", teleop_keys=teleop_keys)
    connect.assert_not_called()


# ---------------------------------------------------------------------------
# Low-level state decoding
# ---------------------------------------------------------------------------


class TestJointLayout:
    def test_permutation_applies_to_feedback_gains_and_home_in_opposite_directions(
        self, make_robot: MakeRobot
    ) -> None:
        order = np.roll(np.arange(NUM_MOTORS), -1)
        seen = []

        class PermutedController(TokenController):
            state_joint_names = tuple(G1_POLICY_JOINTS[i] for i in order)

            def run_step(self, action: RobotAction, state: LowLevelState) -> dict[str, float]:
                seen.append(state)
                return at_zero(self, kLeftKnee=float(state.q[0]))

        factory, mocks = make_robot
        ctrl = PermutedController()
        ctrl.kp = order.astype(np.float32) + 10
        ctrl.kd = ctrl.kp + 100
        ctrl.default_angles = ctrl.kp / 100
        for i in range(NUM_MOTORS):
            motor = mocks["lowstate_msg"].motor_state[i]
            motor.q, motor.dq = float(i), -float(i)
        robot = factory(controller=ctrl)
        inner = g1(robot)
        expected_kp = np.arange(NUM_MOTORS) + 10

        with patch.object(inner, "reset", wraps=inner.reset) as home:
            start(robot, mocks)
            np.testing.assert_allclose(home.call_args.kwargs["default_positions"], expected_kp / 100)
            robot.reset()
            np.testing.assert_allclose(home.call_args.kwargs["default_positions"], expected_kp / 100)
            robot.reset(default_positions=expected_kp)  # Explicit caller pose is already in robot order.
            np.testing.assert_array_equal(home.call_args.kwargs["default_positions"], expected_kp)

        np.testing.assert_array_equal(inner.kp, expected_kp)
        np.testing.assert_array_equal(inner.kd, expected_kp + 100)
        np.testing.assert_array_equal(seen[0].q, order)
        np.testing.assert_array_equal(seen[0].dq, -order)
        targets, kp, kd = inner.written[0]
        assert targets == at_zero(ctrl, kLeftKnee=float(order[0]))
        np.testing.assert_array_equal(kp, expected_kp)
        np.testing.assert_array_equal(kd, expected_kp + 100)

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
    def test_bad_layout_fails_before_connect(
        self, make_robot: MakeRobot, field: str, value: Any, error: str
    ) -> None:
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


# ---------------------------------------------------------------------------
# Motor slots of the built-in controllers
# ---------------------------------------------------------------------------

# The slot of each joint in Unitree's `hg` LowCmd and LowState messages. Written out here rather than
# read from the library's tables: these tests are what notices a table whose indices moved.
MOTOR_SLOTS = {
    name: slot
    for slot, name in enumerate(
        [
            "kLeftHipPitch",
            "kLeftHipRoll",
            "kLeftHipYaw",
            "kLeftKnee",
            "kLeftAnklePitch",
            "kLeftAnkleRoll",
            "kRightHipPitch",
            "kRightHipRoll",
            "kRightHipYaw",
            "kRightKnee",
            "kRightAnklePitch",
            "kRightAnkleRoll",
            "kWaistYaw",
            "kWaistRoll",
            "kWaistPitch",
            "kLeftShoulderPitch",
            "kLeftShoulderRoll",
            "kLeftShoulderYaw",
            "kLeftElbow",
            "kLeftWristRoll",
            "kLeftWristPitch",
            "kLeftWristYaw",
            "kRightShoulderPitch",
            "kRightShoulderRoll",
            "kRightShoulderYaw",
            "kRightElbow",
            "kRightWristRoll",
            "kRightWristPitch",
            "kRightWristYaw",
        ]
    )
}
FIRST_ARM_SLOT = 15
# The joints a 23-DoF G1 lacks. Their slots exist on the wire and must stay zero.
G1_23_ABSENT = frozenset(
    {"kWaistRoll", "kWaistPitch", "kLeftWristPitch", "kLeftWristYaw", "kRightWristPitch", "kRightWristYaw"}
)
# The joint at each index of the SONIC decoder's input and output (IsaacLab's breadth-first order).
SONIC_DECODER_JOINTS = [
    "kLeftHipPitch",
    "kRightHipPitch",
    "kWaistYaw",
    "kLeftHipRoll",
    "kRightHipRoll",
    "kWaistRoll",
    "kLeftHipYaw",
    "kRightHipYaw",
    "kWaistPitch",
    "kLeftKnee",
    "kRightKnee",
    "kLeftShoulderPitch",
    "kRightShoulderPitch",
    "kLeftAnklePitch",
    "kRightAnklePitch",
    "kLeftShoulderRoll",
    "kRightShoulderRoll",
    "kLeftAnkleRoll",
    "kRightAnkleRoll",
    "kLeftShoulderYaw",
    "kRightShoulderYaw",
    "kLeftElbow",
    "kRightElbow",
    "kLeftWristRoll",
    "kRightWristRoll",
    "kLeftWristPitch",
    "kRightWristPitch",
    "kLeftWristYaw",
    "kRightWristYaw",
]
# The standing pose each locomotion checkpoint was trained around; every other joint is at zero.
GROOT_STAND = {"HipPitch": -0.1, "Knee": 0.3, "AnklePitch": -0.2}
HOLOSOMA_STAND = {"HipPitch": -0.312, "Knee": 0.669, "AnklePitch": -0.363}
LOCOMOTION_ACTION_SCALE = 0.25


def stand_angle(stand: dict[str, float], joint: str) -> float:
    return stand.get(joint.removeprefix("kLeft").removeprefix("kRight"), 0.0)


# One value per slot or network index, all different, so a joint that lands in its neighbor's slot shows.
def slot_kp(slot: int) -> float:
    return 100.0 + slot


def slot_kd(slot: int) -> float:
    return 1.0 + slot / 10


def feedback_q(slot: int) -> float:
    return 0.1 * slot  # What the fixture's lowstate reports.


def feedback_dq(slot: int) -> float:
    return 0.01 * slot


def network_output(index: int) -> float:
    return 0.1 * (index + 1)


def sonic_default(slot: int) -> float:
    return -0.01 * (slot + 1)


def sonic_scale(slot: int) -> float:
    return 0.5 + slot / 100


def per_slot(value: Callable[[int], float]) -> np.ndarray:
    return np.array([value(slot) for slot in range(NUM_MOTORS)], dtype=np.float32)


def present(embodiment: str) -> dict[str, int]:
    """The joints of `embodiment`, with their slots."""
    return {
        joint: slot
        for joint, slot in MOTOR_SLOTS.items()
        if embodiment == "g1_29" or joint not in G1_23_ABSENT
    }


def build_builtin_controller(model: str) -> tuple[Controller, MagicMock]:
    """A built-in controller over a stub network, whose output and constants differ at every index."""
    pytest.importorskip("onnxruntime")
    from lerobot.controllers.unitree_g1 import gr00t_locomotion, holosoma_locomotion, sonic_whole_body

    session = MagicMock()
    width = 15 if model == "gr00t" else NUM_MOTORS
    session.run.return_value = [np.array([[network_output(i) for i in range(width)]], dtype=np.float32)]
    kp, kd = per_slot(slot_kp), per_slot(slot_kd)
    if model == "gr00t":
        with patch.object(gr00t_locomotion, "load_groot_policies", return_value=(session, session)):
            controller = gr00t_locomotion.GrootLocomotionController()
    elif model == "holosoma":
        with patch.object(holosoma_locomotion, "load_policy", return_value=(session, kp, kd)):
            controller = holosoma_locomotion.HolosomaLocomotionController()
    else:
        constants = (
            session,
            kp,
            kd,
            per_slot(sonic_default),
            per_slot(sonic_scale),
            np.zeros(64, np.float32),
        )
        with patch.object(sonic_whole_body, "load_policy", return_value=constants):
            controller = sonic_whole_body.SonicWholeBodyController()
    controller.control_dt = ONE_TICK
    return controller, session


def expected_target(model: str, joint: str) -> float:
    """The position the stub network's output means for `joint`, worked out by joint name."""
    slot = MOTOR_SLOTS[joint]
    if model == "sonic":
        return sonic_scale(slot) * network_output(SONIC_DECODER_JOINTS.index(joint)) + sonic_default(slot)
    stand = GROOT_STAND if model == "gr00t" else HOLOSOMA_STAND
    # Both locomotion networks emit the legs and waist in slot order.
    return LOCOMOTION_ACTION_SCALE * network_output(slot) + stand_angle(stand, joint)


def record_slots(mocks: dict[str, Any]) -> list[list[tuple[float, float, float]]]:
    """Copy every published lowcmd as one ``(q, kp, kd)`` per motor slot: the message object is reused."""
    packets: list[list[tuple[float, float, float]]] = []

    def copy_packet(msg: Any) -> None:
        packets.append(
            [
                (float(msg.motor_cmd[slot].q), float(msg.motor_cmd[slot].kp), float(msg.motor_cmd[slot].kd))
                for slot in range(NUM_MOTORS)
            ]
        )

    mocks["publisher_mock"].Write.side_effect = copy_packet
    return packets


def start_builtin(
    make_robot: MakeRobot, model: str, embodiment: str
) -> tuple[Any, MagicMock, list[list[tuple[float, float, float]]]]:
    """Run one tick of a built-in controller on the mocked G1, and return what it published."""
    factory, mocks = make_robot
    controller, session = build_builtin_controller(model)
    joints = present(embodiment).values()
    # GR00T ships no gains of its own: it runs on the robot's, made distinct here as well.
    gains = {
        name: [value(slot) if slot in joints else 0.0 for slot in range(NUM_MOTORS)]
        for name, value in (("kp", slot_kp), ("kd", slot_kd))
    }
    packets = record_slots(mocks)
    robot = factory(controller=controller, embodiment=embodiment, ease_in_s=0.0, **gains)
    start(hardware_mode(robot), mocks)
    return robot, session, packets


LOCOMOTION = ["gr00t", "holosoma"]
SUPPORTED = [
    (model, embodiment)
    for model in (*LOCOMOTION, "sonic")
    for embodiment in ("g1_23", "g1_29")
    if (model, embodiment) != ("sonic", "g1_23")
]


class TestMotorSlots:
    """Every joint of the built-in controllers reads and writes its own motor slot, on both G1 models."""

    @pytest.mark.parametrize("model,embodiment", SUPPORTED)
    def test_controller_targets_and_gains_reach_their_own_slots(
        self, make_robot: MakeRobot, model: str, embodiment: str
    ) -> None:
        _, _, packets = start_builtin(make_robot, model, embodiment)

        assert len(packets) == 1
        for joint, slot in MOTOR_SLOTS.items():
            if joint not in present(embodiment):
                expected = (0.0, 0.0, 0.0)  # An absent joint's slot stays passive.
            elif model in LOCOMOTION and slot >= FIRST_ARM_SLOT:
                # The arms are the caller's: until it commands them they hold where they are.
                expected = (feedback_q(slot), slot_kp(slot), slot_kd(slot))
            else:
                expected = (expected_target(model, joint), slot_kp(slot), slot_kd(slot))
            assert packets[0][slot] == pytest.approx(expected, abs=1e-5), f"{joint} (slot {slot})"

    @pytest.mark.parametrize("model", LOCOMOTION)
    @pytest.mark.parametrize("embodiment", ["g1_23", "g1_29"])
    def test_arm_targets_sent_next_to_a_locomotion_controller_reach_their_own_slots(
        self, make_robot: MakeRobot, model: str, embodiment: str
    ) -> None:
        robot, _, packets = start_builtin(make_robot, model, embodiment)
        arms = {joint: slot for joint, slot in present(embodiment).items() if slot >= FIRST_ARM_SLOT}
        packets.clear()

        robot.send_action({f"{joint}.q": 1.0 + slot / 100 for joint, slot in arms.items()})

        assert len(packets) == 1
        for joint, slot in MOTOR_SLOTS.items():
            if joint not in present(embodiment):
                expected = (0.0, 0.0, 0.0)
            elif joint in arms:
                expected = (1.0 + slot / 100, slot_kp(slot), slot_kd(slot))
            else:
                continue
            assert packets[0][slot] == pytest.approx(expected, abs=1e-5), f"{joint} (slot {slot})"
        # start() left -1.0 in every slot: the arm command wrote no leg or waist target.
        legs_and_waist = [slot for slot in present(embodiment).values() if slot < FIRST_ARM_SLOT]
        assert [packets[0][slot][0] for slot in legs_and_waist] == [-1.0] * len(legs_and_waist)

    @pytest.mark.parametrize("model,embodiment", SUPPORTED)
    def test_network_reads_each_joint_from_its_own_slot(
        self, make_robot: MakeRobot, model: str, embodiment: str
    ) -> None:
        """The feedback of slot `s` is `0.1 * s` rad and `0.01 * s` rad/s, on both G1 models."""
        _, session, _ = start_builtin(make_robot, model, embodiment)

        (network_input,) = session.run.call_args.args[1].values()
        frame = network_input[0]
        if model == "gr00t":
            # The newest of six 86-D frames: ..., joint positions [13:42], joint velocities [42:71], ...
            newest = frame[-86:]
            order = list(MOTOR_SLOTS)
            q, dq = newest[13:42], newest[42:71]
            expected_q = [feedback_q(MOTOR_SLOTS[j]) - stand_angle(GROOT_STAND, j) for j in order]
            expected_dq = [0.05 * feedback_dq(MOTOR_SLOTS[j]) for j in order]
        elif model == "holosoma":
            # One 100-D frame: ..., joint positions [37:66], joint velocities [66:95], ... The arms
            # are hidden from the policy: it reads them at their default pose, at rest.
            order = list(MOTOR_SLOTS)
            q, dq = frame[37:66], frame[66:95]
            legs = [j for j in order if MOTOR_SLOTS[j] < FIRST_ARM_SLOT]
            hidden = [0.0] * (NUM_MOTORS - len(legs))
            expected_q = [feedback_q(MOTOR_SLOTS[j]) - stand_angle(HOLOSOMA_STAND, j) for j in legs] + hidden
            expected_dq = [0.05 * feedback_dq(MOTOR_SLOTS[j]) for j in legs] + hidden
        else:
            # 64-D token, ten 3-D angular velocities, then ten frames each of q, dq and last action.
            order = SONIC_DECODER_JOINTS
            q_start = 64 + 10 * 3
            q = frame[q_start + 9 * NUM_MOTORS : q_start + 10 * NUM_MOTORS]
            dq = frame[q_start + 19 * NUM_MOTORS : q_start + 20 * NUM_MOTORS]
            expected_q = [feedback_q(MOTOR_SLOTS[j]) - sonic_default(MOTOR_SLOTS[j]) for j in order]
            expected_dq = [feedback_dq(MOTOR_SLOTS[j]) for j in order]
        for index, joint in enumerate(order):
            assert q[index] == pytest.approx(expected_q[index], abs=1e-5), f"position of {joint}"
            assert dq[index] == pytest.approx(expected_dq[index], abs=1e-6), f"velocity of {joint}"

    def test_sonic_is_refused_on_the_23_dof_g1_before_anything_is_sent(self, make_robot: MakeRobot) -> None:
        """SONIC drives all 29 joints: on a G1 without six of them it must not start at all."""
        from lerobot.controllers import SonicWholeBodyConfig

        with pytest.raises(ValueError, match="sonic_whole_body is not supported for g1_23"):
            UnitreeG1Config(embodiment="g1_23", controller=SonicWholeBodyConfig())

        # Wrapping the driver by hand skips the config check: the joint layout check still refuses.
        factory, mocks = make_robot
        controller, session = build_builtin_controller("sonic")
        absent = sorted(f"{joint}.q" for joint in G1_23_ABSENT)
        with pytest.raises(ValueError) as error:
            factory(controller=controller, embodiment="g1_23")
        assert str(error.value) == f"Robot cannot drive required controller joints: {absent}"
        session.run.assert_not_called()
        mocks["publisher_mock"].Write.assert_not_called()


class TestReadState:
    def test_none_before_the_first_lowstate(self, make_robot: MakeRobot) -> None:
        factory, _ = make_robot
        assert factory().read_state() is None

    def test_decodes_the_full_transport_state_in_dds_slot_order(self, make_robot: MakeRobot) -> None:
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

    def test_state_without_an_imu_sample_is_an_error(self, make_robot: MakeRobot) -> None:
        """Controllers balance on the IMU: a controller step must fail rather than run on NaN."""
        from lerobot.robots.unitree_g1.unitree_g1 import G1LowState

        factory, _ = make_robot
        robot = factory()
        robot._lowstate = G1LowState()

        with pytest.raises(RuntimeError, match="no IMU sample"):
            robot.read_state()

    def test_state_is_stamped_when_it_arrives_not_when_it_is_read(self, make_robot: MakeRobot) -> None:
        """A ControlledRobot ages feedback from this stamp, so reading again must not refresh it."""
        factory, mocks = make_robot
        robot = hardware_mode(factory())
        before = time.monotonic()
        robot.connect()
        arrived = robot.read_state().received_at
        assert before <= arrived <= time.monotonic()

        # The robot goes silent: the subscriber gets no new message.
        mocks["subscriber_mock"].Read.return_value = None
        time.sleep(0.05)  # Lets a read already under way finish.
        stamp = robot.read_state().received_at
        time.sleep(0.05)

        assert robot.read_state().received_at == stamp
        robot.disconnect()


# ---------------------------------------------------------------------------
# Command publishing
# ---------------------------------------------------------------------------


def packet_state(robot: Any) -> tuple[Any, list[tuple[Any, ...]]]:
    """The CRC and every motor field that publish_lowcmd reuses from one packet to the next."""
    fields = ("mode", "q", "dq", "kp", "kd", "tau")
    return robot.msg.crc, [tuple(getattr(cmd, name) for name in fields) for cmd in robot.msg.motor_cmd]


failed_publish = pytest.mark.parametrize(
    "mock,method,failure",
    [
        pytest.param("crc_mock", "Crc", {"side_effect": OSError("crc failed")}, id="crc-error"),
        pytest.param("publisher_mock", "Write", {"side_effect": OSError("write failed")}, id="write-error"),
        pytest.param("publisher_mock", "Write", {"return_value": False}, id="write-false"),
    ],
)


class TestPublishLowcmd:
    @failed_publish
    @pytest.mark.parametrize("embodiment", ["g1_29", "g1_23"])
    def test_failed_command_never_reaches_the_next_packet(
        self, make_robot: MakeRobot, embodiment: str, mock: str, method: str, failure: dict[str, Any]
    ) -> None:
        """Partial commands resend every slot, so the shared message must be rolled back in full."""
        factory, mocks = make_robot
        robot = arm_for_publish(factory(embodiment=embodiment), mocks)
        robot.msg.crc, mocks["crc_mock"].Crc.return_value = 11, 22
        before = packet_state(robot)
        overrides = {name: np.full(NUM_MOTORS, 9.0, np.float32) for name in ("kp", "kd", "tau")}

        with patch.object(mocks[mock], method, **failure), pytest.raises(OSError, match="failed"):
            robot.publish_lowcmd({"kLeftElbow.q": 0.9}, **overrides)
        assert packet_state(robot) == before

        packets = record_slots(mocks)  # Its Write returns None, which is a success.
        robot.publish_lowcmd({"kLeftKnee.q": 0.2})
        assert packets[0][MOTOR_SLOTS["kLeftElbow"]][0] == -1.0
        assert packets[0][MOTOR_SLOTS["kLeftKnee"]] == pytest.approx((0.2, 50.0, 1.0))
        assert robot.msg.crc == 22

    @pytest.mark.parametrize("gain", ["kp", "kd"])
    def test_nonfinite_default_gain_is_never_serialized(self, make_robot: MakeRobot, gain: str) -> None:
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks)
        getattr(robot, gain)[MOTOR_SLOTS["kLeftElbow"]] = np.nan
        before = packet_state(robot)

        with pytest.raises(ValueError, match=f"nonfinite {gain} for \\['kLeftElbow'\\]"):
            robot.publish_lowcmd({"kLeftKnee.q": 0.2, "kLeftElbow.q": 0.9})

        mocks["publisher_mock"].Write.assert_not_called()
        assert packet_state(robot) == before

    @pytest.mark.parametrize("field,value", [("kp", -1.0), ("kd", -1.0), ("tau", 1e40)])
    def test_invalid_motor_field_is_rejected_before_publication(
        self, make_robot: MakeRobot, field: str, value: float
    ) -> None:
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks)
        with pytest.raises(ValueError, match=field):
            robot.publish_lowcmd({"kLeftElbow.q": 0.1}, **{field: [value] * NUM_MOTORS})
        mocks["publisher_mock"].Write.assert_not_called()

    def test_writes_only_present_joints(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks)

        robot.publish_lowcmd({f"{G1_29_JointIndex.kLeftKnee.name}.q": 0.42})

        assert robot.msg.motor_cmd[G1_29_JointIndex.kLeftKnee.value].q == pytest.approx(0.42)
        assert robot.msg.motor_cmd[G1_29_JointIndex.kRightKnee.value].q == pytest.approx(-1.0)

    def test_applies_configured_gains(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks, kp_value=77.0, kd_value=3.0)

        robot.publish_lowcmd({f"{G1_29_JointIndex.kWaistYaw.name}.q": 0.0})

        cmd = robot.msg.motor_cmd[G1_29_JointIndex.kWaistYaw.value]
        assert cmd.kp == pytest.approx(77.0)
        assert cmd.kd == pytest.approx(3.0)

    def test_gain_overrides_win(self, make_robot: MakeRobot) -> None:
        """The controller thread passes its own gains (SONIC reads them from the ONNX)."""
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks, kp_value=77.0)

        override_kp = np.full(NUM_MOTORS, 10.0, np.float32)
        override_kd = np.full(NUM_MOTORS, 0.5, np.float32)
        robot.publish_lowcmd({f"{G1_29_JointIndex.kWaistYaw.name}.q": 0.0}, kp=override_kp, kd=override_kd)

        cmd = robot.msg.motor_cmd[G1_29_JointIndex.kWaistYaw.value]
        assert cmd.kp == pytest.approx(10.0)
        assert cmd.kd == pytest.approx(0.5)

    def test_concurrent_publishes_dont_tear(self, make_robot: MakeRobot) -> None:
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

            def __getitem__(self, key: int) -> Any:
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

        def publish_parked() -> None:
            robot.publish_lowcmd(ParkedAction({f"{knee.name}.q": 1.0 for knee in knees}))

        def publish_other() -> None:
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

    def test_zero_gains_make_joints_passive(self, make_robot: MakeRobot) -> None:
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

    def test_tau_defaults_to_zero(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks)

        robot.publish_lowcmd({f"{G1_29_JointIndex.kLeftElbow.name}.q": 0.1})

        assert robot.msg.motor_cmd[G1_29_JointIndex.kLeftElbow.value].tau == pytest.approx(0.0)

    def test_stamps_crc_and_writes_once(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks)
        mocks["publisher_mock"].Write.reset_mock()
        mocks["crc_mock"].Crc.reset_mock()

        robot.publish_lowcmd({f"{G1_29_JointIndex.kLeftKnee.name}.q": 0.0})

        mocks["crc_mock"].Crc.assert_called_once_with(robot.msg)
        mocks["publisher_mock"].Write.assert_called_once_with(robot.msg)

    @pytest.mark.parametrize("field", ["q", "kp", "kd", "tau"])
    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_nonfinite_value_is_never_serialized(self, make_robot: MakeRobot, field: str, bad: float) -> None:
        """The last gate before the wire, whoever the writer is."""
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks)
        knee, elbow = G1_29_JointIndex.kLeftKnee, G1_29_JointIndex.kLeftElbow
        action = {f"{knee.name}.q": 0.1, f"{elbow.name}.q": 0.2}
        gains = {name: np.ones(NUM_MOTORS, np.float32) for name in ("kp", "kd", "tau")}
        if field == "q":
            action[f"{elbow.name}.q"] = bad
        else:
            gains[field][elbow.value] = bad

        with pytest.raises(ValueError, match=f"nonfinite {field} for \\['kLeftElbow'\\]"):
            robot.publish_lowcmd(action, **gains)

        mocks["publisher_mock"].Write.assert_not_called()
        assert robot.msg.motor_cmd[knee.value].q == -1.0, "the valid half of the command was written"

    def test_ignores_unknown_keys(self, make_robot: MakeRobot) -> None:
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
    def test_disconnect_can_stop_the_robot_during_arm_gravity_computation(
        self, make_robot: MakeRobot
    ) -> None:
        factory, mocks = make_robot
        robot = start(hardware_mode(factory(controller=LocomotionOnlyController(), ease_in_s=0.0)), mocks)
        inner = g1(robot)
        inner.config.gravity_compensation = True
        inner.arm_ik = MagicMock()
        entered, resume = threading.Event(), threading.Event()

        def solve_tau(positions: np.ndarray) -> np.ndarray:
            entered.set()
            assert resume.wait(timeout=3)
            return np.zeros_like(positions)

        inner.arm_ik.solve_tau.side_effect = solve_tau
        packets = record_packets(mocks)
        with ThreadPoolExecutor(max_workers=2) as pool:
            send = pool.submit(robot.send_action, {"kLeftElbow.q": 0.9, "remote.ly": 0.7})
            try:
                assert entered.wait(timeout=1)
                pool.submit(robot.disconnect).result(timeout=1)
                assert len(packets) == 1 and is_passive(packets[0])
            finally:
                resume.set()
            with pytest.raises(ConnectionError):
                send.result(timeout=1)
        assert len(packets) == 1, "an old arm target was published after the stop"

    def test_token_only_action_stays_off_the_wire(self, make_robot: MakeRobot) -> None:
        """With a controller loaded, a token-only action has nothing for send_action to publish.

        Writing anyway just repeats the controller thread's last command with a fresh CRC, so
        the robot sees commands at the policy rate on top of the controller rate.
        """
        factory, mocks = make_robot
        robot = start(factory(controller=TokenController()), mocks)

        robot.send_action({f"motion_token.{i}.pos": 0.5 for i in range(TOKEN_DIM)})

        mocks["publisher_mock"].Write.assert_not_called()

    def test_arm_targets_are_published_under_a_locomotion_controller(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        robot = start(factory(controller=LocomotionOnlyController(), ease_in_s=0.0), mocks)
        shoulder = G1_29_JointArmIndex.kLeftShoulderPitch

        robot.send_action({f"{shoulder.name}.q": 0.3, "remote.lx": 0.5})

        mocks["publisher_mock"].Write.assert_called_once_with(robot.msg)
        assert robot.msg.motor_cmd[shoulder.value].q == pytest.approx(0.3)

    @pytest.mark.parametrize("key", ["kLeftElbow.q", "kLeftKnee.q", "remote.lx"])
    def test_whole_body_controller_takes_tokens_only(self, make_robot: MakeRobot, key: str) -> None:
        """SONIC drives all 29 joints, so a joint target sent next to it never reaches the motors."""
        factory, mocks = make_robot
        robot = start(factory(controller=TokenController()), mocks)

        with pytest.raises(ValueError, match="does not accept"):
            robot.send_action({key: 0.3, "motion_token.0.pos": 0.5})

        mocks["publisher_mock"].Write.assert_not_called()
        for cmd in robot.msg.motor_cmd:
            assert cmd.q == -1.0

    def test_locomotion_controller_owns_the_legs(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        robot = start(factory(controller=LocomotionOnlyController()), mocks)

        with pytest.raises(ValueError, match="does not accept"):
            robot.send_action({"kLeftKnee.q": 0.3, "kLeftElbow.q": 0.1})

        mocks["publisher_mock"].Write.assert_not_called()

    def test_joint_action_is_published_without_ctrl(self, make_robot: MakeRobot) -> None:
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


def sim_ready(robot: Any) -> Any:
    """Point the robot at a stub sim env so reset() takes its single-publish branch."""
    g1(robot).sim_env = MagicMock()
    return robot


class TestReset:
    @pytest.mark.parametrize("startup", [True, False])
    def test_stop_interrupts_homing_writes(self, make_robot: MakeRobot, startup: bool) -> None:
        factory, mocks = make_robot
        controller = LocomotionOnlyController()
        controller.default_angles = np.zeros(NUM_MOTORS, np.float32)
        robot = hardware_mode(factory(controller=controller))
        if not startup:
            start(robot, mocks)
        packets = record_packets(mocks)
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                homing = pool.submit(robot.connect if startup else robot.reset)
                wait_until(lambda: len(packets) >= 3, "homing commands")
                before = len(packets)
                robot.stop()
                with pytest.raises(RuntimeError, match="stopped"):
                    homing.result(timeout=2)
            assert is_passive(packets[-1])
            assert sum(not is_passive(packet) for packet in packets[before:]) <= 1
        finally:
            robot.disconnect()

    def test_feedback_expires_during_homing(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        robot = arm_for_publish(factory(controller=LocomotionOnlyController()), mocks)
        robot._session_open = True
        robot.robot._lowstate = decoded_lowstate()
        robot.robot._lowstate.received_at = 0.0
        now = 0.0
        robot._clock = lambda: now
        packets = record_packets(mocks)

        def advance(dt: float) -> bool:
            nonlocal now
            now += dt
            return False

        clock = SimpleNamespace(monotonic=robot._clock)
        with (
            patch.object(robot._stop, "wait", advance),
            patch("lerobot.robots.unitree_g1.unitree_g1.time", clock),
            pytest.raises(TimeoutError, match="motor feedback"),
        ):
            robot.reset(control_dt=robot.controller.feedback_timeout_s / 2)
        assert [is_passive(packet) for packet in packets] == [False, False, True]
        with pytest.raises(RuntimeError, match="Controller stopped"):
            robot.send_action({"kLeftElbow.q": 0.9})

    @pytest.mark.parametrize("event", ["stop", "reset"])
    def test_pending_torque_cannot_cross_stop_or_reset(self, make_robot: MakeRobot, event: str) -> None:
        factory, mocks = make_robot
        robot = sim_ready(arm_for_publish(factory(), mocks))
        write = robot.prepare_direct_action({"kLeftElbow.q": 0.9})
        getattr(robot, event)()
        packets = record_packets(mocks)
        with pytest.raises(RuntimeError, match="stopped or reset"):
            write()
        assert not packets

    def test_homes_to_controller_pose(self, make_robot: MakeRobot) -> None:
        """The controller's home pose is what its policy expects, so it wins over the config."""
        factory, mocks = make_robot
        controller = TokenController()
        controller.default_angles = np.full(NUM_MOTORS, 0.25, np.float32)
        robot = start(factory(controller=controller), mocks)

        robot.reset()

        assert all(q == pytest.approx(0.25) for q in published_targets(robot).values())

    def test_homes_to_config_without_ctrl(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        robot = sim_ready(arm_for_publish(factory(default_positions=[0.7] * NUM_MOTORS), mocks))

        robot.reset()

        assert all(q == pytest.approx(0.7) for q in published_targets(robot).values())

    def test_explicit_pose_still_wins(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        controller = TokenController()
        controller.default_angles = np.full(NUM_MOTORS, 0.25, np.float32)
        robot = start(factory(controller=controller), mocks)

        robot.reset(default_positions=np.full(NUM_MOTORS, -0.1, np.float32))

        assert all(q == pytest.approx(-0.1) for q in published_targets(robot).values())

    def test_clears_controller_state(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        controller = TokenController()
        robot = start(factory(controller=controller), mocks)
        resets = controller.reset_calls

        robot.reset()

        assert controller.reset_calls == resets + 1

    def test_eases_into_first_targets(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        controller = LocomotionOnlyController()
        controller.default_angles = np.full(NUM_MOTORS, 0.25, np.float32)
        robot = start(factory(controller=controller, ease_in_s=2.0), mocks)
        shoulder = G1_29_JointArmIndex.kLeftShoulderPitch
        target = {f"{shoulder.name}.q": 1.25}
        sender = threading.current_thread()

        robot.reset()
        # Advance only the arm's ease-in clock. The subscriber must timestamp real feedback normally.
        with patch("lerobot.robots.unitree_g1.unitree_g1.time", wraps=time) as clock:
            times = iter((100.0, 101.0, 102.0, 103.0))
            clock.monotonic.side_effect = lambda: (
                next(times) if threading.current_thread() is sender else time.monotonic()
            )
            sent = [robot.send_action(target)[f"{shoulder.name}.q"] for _ in range(4)]

        assert sent == pytest.approx([0.25, 0.75, 1.25, 1.25])
        assert robot.msg.motor_cmd[shoulder.value].q == pytest.approx(1.25)

    @failed_publish
    def test_failed_command_does_not_change_the_ease_in(
        self, make_robot: MakeRobot, mock: str, method: str, failure: dict[str, Any]
    ) -> None:
        factory, mocks = make_robot
        robot = arm_for_publish(factory(ease_in_s=2.0), mocks)
        robot._arm_ease_in()
        clock = MagicMock()

        def fail_at(now: float) -> None:
            clock.return_value = now
            with patch.object(mocks[mock], method, **failure), pytest.raises(OSError, match="failed"):
                robot.send_action({"kLeftElbow.q": 1.0, "kLeftKnee.q": 1.0})

        with patch("lerobot.robots.unitree_g1.unitree_g1.time.monotonic", clock):
            fail_at(100.0)
            assert (robot._ease_in_from, robot._ease_in_start) == ({}, None)

            # The first written command starts the blend, from the pose held before the failure.
            clock.return_value = 105.0
            assert robot.send_action({"kLeftElbow.q": 1.0})["kLeftElbow.q"] == pytest.approx(-1.0)

            for now in (106.0, 110.0):  # Halfway through the blend, then past its end.
                fail_at(now)
                assert (robot._ease_in_from, robot._ease_in_start) == ({"kLeftElbow.q": -1.0}, 105.0)

    def test_zero_ease_in_publishes_targets_directly(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        controller = LocomotionOnlyController()
        controller.default_angles = np.full(NUM_MOTORS, 0.25, np.float32)
        robot = start(factory(controller=controller, ease_in_s=0.0), mocks)
        shoulder = G1_29_JointArmIndex.kLeftShoulderPitch

        robot.reset()
        robot.send_action({f"{shoulder.name}.q": 1.25})

        assert robot.msg.motor_cmd[shoulder.value].q == pytest.approx(1.25)

    def test_holds_control_authority(self, make_robot: MakeRobot) -> None:
        """A controller tick starting mid-reset must wait instead of fighting the sweep.

        The tick is launched from inside reset's own publish, so it is guaranteed to land while
        the homing sweep is in progress rather than depending on thread scheduling.
        """
        factory, mocks = make_robot
        controller = TokenController()
        robot = start(factory(controller=controller), mocks)

        ticks: list[threading.Thread] = []
        blocked: list[bool] = []

        def controller_tick() -> None:
            with robot._control_lock:  # what the controller loop holds around a tick
                pass

        def on_write(msg: Any) -> None:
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


def record_packets(mocks: dict[str, Any]) -> list[dict[str, tuple[float, float]]]:
    """Copy every published lowcmd as ``{joint: (q, kp)}``: the message object itself is reused."""
    packets: list[dict[str, tuple[float, float]]] = []

    def copy_packet(msg: Any) -> None:
        packets.append(
            {
                joint.name: (msg.motor_cmd[joint.value].q, msg.motor_cmd[joint.value].kp)
                for joint in G1_29_JointIndex
            }
        )

    mocks["publisher_mock"].Write.side_effect = copy_packet
    return packets


def is_passive(packet: dict[str, tuple[float, float]]) -> bool:
    return all(kp == 0 for _, kp in packet.values())


class PausableController(LocomotionOnlyController):
    """Walks one knee from the joystick, and can be held inside inference."""

    control_dt = 0.001

    def __init__(self) -> None:
        self.gate = threading.Event()
        self.gate.set()
        self.entered = threading.Event()
        self.failure: Exception | None = None

    def run_step(self, action: RobotAction, state: LowLevelState) -> dict[str, float]:
        self.entered.set()
        assert self.gate.wait(timeout=2)
        if self.failure is not None:
            raise self.failure
        return at_zero(self, kLeftKnee=float(action.get("remote.lx", 0.0)))

    def pause(self) -> None:
        self.gate.clear()
        self.entered.clear()
        assert self.entered.wait(timeout=2), "no step started"


class TestControllerFailure:
    def test_crash_makes_the_g1_passive_and_refuses_the_next_arm_command(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        controller = PausableController()
        robot = start(hardware_mode(factory(controller=controller)), mocks)
        packets = record_packets(mocks)
        controller.failure = ValueError("inference failed")
        wait_until(lambda: packets and is_passive(packets[-1]), "the passive packet")

        for call in (
            lambda: robot.send_action({"kLeftElbow.q": 0.3}),
            lambda: robot.send_action({"remote.lx": 1.0}),
            robot.get_observation,
            robot.reset,
        ):
            with pytest.raises(RuntimeError, match="Controller stopped") as err:
                call()
            assert err.value.__cause__ is controller.failure

        assert is_passive(packets[-1])
        for joint in robot.joint_index:
            cmd = robot.msg.motor_cmd[joint.value]
            assert (cmd.kp, cmd.kd, cmd.tau) == (0, 0, 0)

    def test_reconnect_after_crash_uses_fresh_state_and_no_old_command(self, make_robot: MakeRobot) -> None:
        recovered = threading.Event()
        crashed = threading.Event()

        class ControllerStub(LocomotionOnlyController):
            control_dt = 0.001

            def run_step(self, action: RobotAction, state: LowLevelState) -> dict[str, float]:
                if action:
                    crashed.set()
                    raise ValueError("bad command")
                if state.q[0] == 0.75:
                    recovered.set()
                return at_zero(self)

        factory, mocks = make_robot
        robot = start(hardware_mode(factory(controller=ControllerStub())), mocks)
        robot.send_action({"remote.lx": 1.0})
        assert crashed.wait(timeout=2)
        with pytest.raises(RuntimeError, match="Controller stopped"):
            robot.connect()  # A second connect must not clear the fault on a live session.
        robot.disconnect()
        mocks["lowstate_msg"].motor_state[0].q = 0.75
        start(robot, mocks)
        assert recovered.wait(timeout=2), "reconnected controller never ticked with the new state"
        assert robot.get_observation()["kLeftHipPitch.q"] == 0.75


class TestDisconnect:
    def test_zero_torque_is_the_last_word(self, make_robot: MakeRobot) -> None:
        """Going passive is only meaningful as the final command on the wire.

        Inference is held while an arm command is queued and the robot disconnects. Whatever the
        step returns afterwards, the passive packet must stay the last one published.
        """
        factory, mocks = make_robot
        controller = PausableController()
        robot = start(hardware_mode(factory(controller=controller, ease_in_s=0.0)), mocks)
        packets = record_packets(mocks)
        robot.send_action({"remote.lx": 0.5})
        wait_until(lambda: packets and packets[-1]["kLeftKnee"][0] == 0.5, "the walking target")
        controller.pause()

        robot.send_action({"kLeftElbow.q": 0.3})
        queued = len(packets)
        releaser = threading.Timer(0.05, controller.gate.set)
        releaser.start()
        robot.disconnect()
        releaser.join()
        time.sleep(0.05)  # A step published after the stop would land here.

        elbow, kp = packets[queued - 1]["kLeftElbow"]
        assert (elbow, kp > 0) == (0.3, True)
        assert len(packets) == queued + 1, "the held step published once the session had ended"
        assert is_passive(packets[-1])

    @pytest.mark.parametrize("controlled", [False, True], ids=["raw", "controlled"])
    def test_final_stop_does_not_depend_on_the_connection_check(
        self, make_robot: MakeRobot, monkeypatch: pytest.MonkeyPatch, controlled: bool
    ) -> None:
        """With #4584 is_connected turns False as soon as shutdown begins: the stop must still go out."""
        from lerobot.robots.unitree_g1.unitree_g1 import UnitreeG1

        connected = UnitreeG1.is_connected.fget
        monkeypatch.setattr(
            UnitreeG1,
            "is_connected",
            property(lambda self: connected(self) and not self._shutdown_event.is_set()),
        )
        factory, mocks = make_robot
        robot = hardware_mode(factory(controller=PausableController() if controlled else None))
        if controlled:
            start(robot, mocks)
        else:
            robot.connect()
        packets = record_packets(mocks)

        robot.disconnect()

        assert packets and is_passive(packets[-1])

    def test_simulation_skips_zero_torque(self, make_robot: MakeRobot) -> None:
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
def test_position_command_serializes_motor_fields(
    make_robot: MakeRobot, override_gains_and_torque: bool
) -> None:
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
    def test_ticks_run_the_command_and_publish_with_controller_gains(self, make_robot: MakeRobot) -> None:
        seen = []
        knee = G1_29_JointIndex.kLeftKnee

        class RecordingController(TokenController):
            control_dt = 0.001

            def run_step(self, action: RobotAction, state: LowLevelState) -> dict[str, float]:
                seen.append(action)
                return at_zero(self, **{knee.name: 0.42})

        factory, mocks = make_robot
        controller = RecordingController()
        controller.kp = np.full(NUM_MOTORS, 33.0, np.float32)
        robot = start(factory(controller=controller), mocks)
        token = dict.fromkeys(controller.action_features, 1.5)

        robot.send_action(token)
        wait_until(lambda: seen[-1] == token, "the token to reach the controller")
        robot.disconnect()

        cmd = robot.msg.motor_cmd[knee.value]
        assert cmd.q == pytest.approx(0.42)
        assert cmd.kp == pytest.approx(33.0)


class TestEmbodimentDriver:
    def test_envhub_uses_motor_packets_without_starting_dds(self, make_robot: MakeRobot) -> None:
        pytest.importorskip("zmq")
        factory, mocks = make_robot
        robot = factory(sim_publish_images=False, sim_onscreen=False, ease_in_s=0.0)
        for motor in mocks["lowcmd_default"].motor_cmd:
            motor.dq = motor.tau = 0.0
        state = np.zeros(NUM_MOTORS * 3 + 10, dtype=np.float32)
        state[:3] = [0.2, 0.1, 0.3]
        state[-10] = 1.0
        env = MagicMock()
        env.step.return_value = ({"agent_pos": state}, 0.0, False, False, {})

        def reset() -> None:
            state[0] = 0.75

        wrapper = {"unitree_g1": {0: SimpleNamespace(envs=[env])}}
        with patch("lerobot.envs.make_env", return_value=wrapper):
            try:
                robot.connect()
                robot._ChannelFactoryInitialize.assert_not_called()
                mocks["crc_mock"].Crc.assert_not_called()
                assert robot.config.sim_env.gym_kwargs["cameras"] == []
                feedback = robot.read_state()
                assert feedback.q[0] == pytest.approx(0.2)
                assert feedback.dq[0] == pytest.approx(0.1)
                np.testing.assert_array_equal(feedback.quat, [1, 0, 0, 0])
                robot.send_action({"kLeftElbow.q": 0.25})
                index = G1_29_JointIndex.kLeftElbow.value
                wait_until(lambda: env.step.call_args.args[0][index * 5] == 0.25, "elbow command")
                packet = env.step.call_args.args[0].reshape(NUM_MOTORS, 5)
                env.reset.side_effect = reset
                robot.reset()
                np.testing.assert_allclose(packet[index], [0.25, 0.0, robot.kp[index], robot.kd[index], 0])
                assert env.reset.call_count == 2
                assert robot.read_state().q[0] == pytest.approx(0.75)
            finally:
                robot.disconnect()
        assert not robot.is_connected
        env.close.assert_called_once_with()

    def test_g1_29_simulation_connect_uses_existing_backend(self, make_robot: MakeRobot) -> None:
        factory, _ = make_robot
        robot = factory()
        env = SimpleNamespace(step=MagicMock(), reset=MagicMock(), close=MagicMock())
        env.simulator = SimpleNamespace(sim_env=SimpleNamespace(image_publish_process=None))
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
        robot.lowstate_subscriber.Close.assert_called_once_with()
        robot.lowcmd_publisher.Close.assert_called_once_with()

    def test_reset_waits_for_a_legacy_physics_step(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        robot = arm_for_publish(factory(), mocks)
        entered, release, resetting = threading.Event(), threading.Event(), threading.Event()

        def step() -> None:
            entered.set()
            assert release.wait(2)
            robot._shutdown_event.set()

        def reset() -> None:
            with robot.control_lock:
                resetting.set()
                robot.reset()

        robot.sim_env = SimpleNamespace(step=step, reset=MagicMock(), close=MagicMock())
        robot.lowstate_subscriber = mocks["subscriber_mock"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            tick = pool.submit(robot._subscribe_lowstate)
            try:
                assert entered.wait(2)
                home = pool.submit(reset)
                assert resetting.wait(2)
                with pytest.raises(TimeoutError):
                    home.result(timeout=0.05)
                robot.sim_env.reset.assert_not_called()
            finally:
                release.set()
            tick.result(timeout=2)
            home.result(timeout=2)
        robot.sim_env.reset.assert_called_once_with()

    def test_reset_discards_pending_legacy_feedback(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        robot = factory()
        reading, reset = threading.Event(), threading.Event()
        env = SimpleNamespace(step=MagicMock(), reset=reset.set, close=MagicMock())

        def read(timeout: float) -> Any:
            if reading.is_set():
                return None
            if robot.is_connected:
                reading.set()
                assert reset.wait(2)
            return mocks["lowstate_msg"]

        mocks["subscriber_mock"].Read.side_effect = read
        with patch("lerobot.envs.make_env", return_value={"hub_env": [SimpleNamespace(envs=[env])]}):
            try:
                robot.connect()
                assert reading.wait(2)
                with pytest.raises(TimeoutError, match="feedback"):
                    robot.reset(feedback_timeout_s=0.1)
                assert robot.read_state() is None
            finally:
                reset.set()
                robot.disconnect()

    def test_g1_23_hardware_connect_uses_existing_backend(self, make_robot: MakeRobot) -> None:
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

    def test_g1_23_simulation_is_rejected_before_transport(self, make_robot: MakeRobot) -> None:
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
    def test_selected_features_and_factory(self, make_robot: MakeRobot, embodiment: str, count: int) -> None:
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

    def test_sparse_feedback_uses_wire_indices(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        robot = factory(embodiment="g1_23")
        robot.lowstate_subscriber = mocks["subscriber_mock"]

        def receive_once() -> Any:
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

    def test_sparse_publication_clears_inactive_and_reserved_slots(self, make_robot: MakeRobot) -> None:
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
    def test_gravity_scatter_uses_arm_order_not_contiguous_offsets(
        self, make_robot: MakeRobot, embodiment: str
    ) -> None:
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

    def test_reset_selects_only_active_joints(self, make_robot: MakeRobot) -> None:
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

    def test_legacy_lowstate_alias_keeps_transport_width(self) -> None:
        from lerobot.robots.unitree_g1.unitree_g1 import G1_29_LowState, G1LowState

        assert G1_29_LowState is G1LowState
        assert len(G1LowState().motor_state) == NUM_MOTORS

    def test_sparse_zero_torque_command(self, make_robot: MakeRobot) -> None:
        factory, mocks = make_robot
        robot = arm_for_publish(factory(embodiment="g1_23"), mocks)
        robot.stop()  # No readable lowstate is needed to disable the motors.
        for joint in robot.joint_index:
            command = robot.msg.motor_cmd[joint.value]
            assert (command.kp, command.kd, command.tau) == (0.0, 0.0, 0.0)
