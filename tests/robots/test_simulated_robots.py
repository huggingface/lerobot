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

"""Robot classes run in an env (`--robot.type=<robot> --robot.env.*`), on toy envs that speak their transport."""

import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import draccus
import pytest

from lerobot.envs.configs import HubEnvConfig
from lerobot.motors import MotorCalibration
from lerobot.robots import RobotConfig, make_robot_from_config
from lerobot.robots.bi_so_follower import BiSOFollowerConfig
from lerobot.robots.lekiwi import LeKiwiConfig
from lerobot.robots.openarm_follower import OpenArmFollowerConfig
from lerobot.robots.sim_robot import SimRobot
from lerobot.robots.so_follower import SOFollower, SOFollowerConfig, SOFollowerRobotConfig
from lerobot.robots.yam_follower import YamFollowerConfig
from lerobot.robots.yam_follower.config_yam_follower import MOTOR_NAMES as YAM_MOTORS
from tests.mocks.mock_robot import MockRobot, MockRobotConfig


@RobotConfig.register_subclass("sdk_arm")
@dataclass
class SdkArmConfig(MockRobotConfig):
    pass


class SdkArm(MockRobot):
    """An arm driven through its vendor SDK's client, which has no simulated twin."""

    config_class = SdkArmConfig
    name = "sdk_arm"

    def __init__(self, config: SdkArmConfig):
        super().__init__(config)
        self.bus = SimpleNamespace(client="vendor SDK")


# An SO follower's bus as an env: each joint moves halfway to its goal per step, in the bus's units.
SO_ENV = """
import gymnasium as gym
import numpy as np
from gymnasium import spaces

NAMES = [f"{j}.pos" for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]


def sim_settings(task, **_):
    return {"fps": 30, "state_names": NAMES, "action_names": NAMES, "robot_type": ROBOT_TYPE}


class Arm(gym.Env):
    def __init__(self):
        self.observation_space = spaces.Dict({
            "agent_pos": spaces.Box(-360, 360, (6,), np.float32),
            "pixels": spaces.Dict({"front": spaces.Box(0, 255, (4, 4, 3), np.uint8)}),
        })
        self.action_space = spaces.Box(-360, 360, (6,), np.float32)
        self._max_episode_steps = 100
        self.task = "arm"

    def _obs(self):
        return {"agent_pos": self.q.astype(np.float32), "pixels": {"front": np.zeros((4, 4, 3), np.uint8)}}

    def reset(self, seed=None, **_):
        self.q = np.array([0.0, -60.0, 60.0, 35.0, 0.0, 30.0])
        return self._obs(), {}

    def step(self, action):
        self.q += (np.asarray(action) - self.q) / 2
        return self._obs(), 0.0, False, False, {}


def make_env(n_envs=1, use_async_envs=False, **_):
    return {"arm": {0: gym.vector.SyncVectorEnv([Arm] * n_envs)}}
"""


def _env(tmp_path: Path, source: str, robot_type: str) -> HubEnvConfig:
    (tmp_path / "env.py").write_text(f"ROBOT_TYPE = {robot_type!r}\n{source}")
    return HubEnvConfig(hub_path=str(tmp_path), trust_remote_code=True)


def test_so_follower_runs_through_its_own_class(tmp_path):
    config = SOFollowerRobotConfig(
        max_relative_target=5.0,
        calibration_dir=tmp_path,
        env=_env(tmp_path, SO_ENV, "so_follower"),
    )
    robot = make_robot_from_config(config)
    try:
        assert isinstance(robot, SimRobot) and isinstance(robot.robot, SOFollower)
        assert (robot.name, robot.robot_type) == ("so_follower", "so_follower")
        assert robot.action_features == robot.robot.action_features
        assert robot.observation_features == {**robot.robot.observation_features, "front": (4, 4, 3)}

        robot.connect()
        start = robot.get_observation()
        target = {name: start[name] for name in robot.action_features}
        target["shoulder_pan.pos"] = 20.0
        # The follower's own limit clips the goal to 5 degrees from the present position.
        assert robot.send_action(target)["shoulder_pan.pos"] == pytest.approx(5.0)
        # One step per action: halfway to the goal.
        assert robot.get_observation()["shoulder_pan.pos"] == pytest.approx(2.5)
        assert robot.get_observation()["front"].shape == (4, 4, 3)

        robot.start_episode()
        assert robot.get_observation()["shoulder_pan.pos"] == 0.0
        assert robot.robot.is_connected
    finally:
        robot.disconnect()
    assert not robot.robot.is_connected


def test_env_round_trips_through_a_saved_config():
    config = SOFollowerRobotConfig(env=HubEnvConfig(hub_path="user/env", trust_remote_code=True))
    saved = draccus.encode(config, RobotConfig)
    assert saved["env"]["type"] == "envhub"
    assert draccus.decode(RobotConfig, saved) == config


def test_a_real_robot_needs_its_hardware_address():
    with pytest.raises(ValueError, match=r"Set --robot.port to connect to the hardware"):
        make_robot_from_config(SOFollowerRobotConfig())
    config = BiSOFollowerConfig(left_arm_config=SOFollowerConfig(port="/dev/ttyACM0"))
    with pytest.raises(ValueError, match=r"Set --robot.right_arm_config.port to connect"):
        make_robot_from_config(config)


def test_env_must_simulate_the_robot(tmp_path):
    config = SOFollowerRobotConfig(calibration_dir=tmp_path, env=_env(tmp_path, SO_ENV, "koch_follower"))
    with pytest.raises(ValueError, match="not 'so_follower'.*--robot.type=sim"):
        make_robot_from_config(config)


def test_robot_without_a_simulated_transport_is_refused(tmp_path):
    config = SdkArmConfig(calibration_dir=tmp_path, env=_env(tmp_path, SO_ENV, "sdk_arm"))
    with pytest.raises(
        NotImplementedError, match="sdk_arm doesn't run in simulation.*register_twin.*--robot.type=sim"
    ):
        make_robot_from_config(config)


# A plugin robot that reaches its arm through its vendor's SDK client, and the twin its plugin registers for it.
TOY_SDK = """
class Client:
    def __init__(self, address):
        raise ConnectionError(f"no arm at {address}")
"""

TOY_PLUGIN = """
from dataclasses import dataclass

import toy_sdk

from lerobot.robots import Robot, RobotConfig

NAMES = [f"{j}.pos" for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]


@RobotConfig.register_subclass("toy_arm")
@dataclass
class ToyArmConfig(RobotConfig):
    address: str = "192.168.0.2"


class ToyArm(Robot):
    config_class = ToyArmConfig
    name = "toy_arm"

    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self._Client = toy_sdk.Client
        self._client = None

    observation_features = action_features = property(lambda self: dict.fromkeys(NAMES, float))
    is_connected = property(lambda self: self._client is not None)
    is_calibrated = property(lambda self: True)

    def connect(self, calibrate=True):
        self._client = self._Client(self.config.address)

    def calibrate(self):
        pass

    def configure(self):
        pass

    def get_observation(self):
        return self._client.read()

    def send_action(self, action):
        self._client.write(action)
        return action

    def disconnect(self):
        self._client = None
"""

TOY_PLUGIN_SIM = """
from lerobot.robots.sim_robot import register_twin


class SimClient:
    def __init__(self, port, address):
        self._port = port

    def read(self):
        return self._port.read_state()

    def write(self, values):
        self._port.write_command(values)


register_twin("toy_sdk.Client", lambda _, port, __: lambda address: SimClient(port, address))
"""


def test_a_plugin_robot_runs_with_the_twin_its_plugin_registers(tmp_path, monkeypatch):
    plugins = tmp_path / "site"
    (plugins / "lerobot_robot_toy_arm").mkdir(parents=True)
    (plugins / "toy_sdk.py").write_text(TOY_SDK)
    (plugins / "lerobot_robot_toy_arm" / "__init__.py").write_text(TOY_PLUGIN)
    (plugins / "lerobot_robot_toy_arm" / "sim.py").write_text(TOY_PLUGIN_SIM)
    monkeypatch.syspath_prepend(str(plugins))
    import lerobot_robot_toy_arm

    config = lerobot_robot_toy_arm.ToyArmConfig(env=_env(tmp_path, SO_ENV, "toy_arm"))
    robot = make_robot_from_config(config)
    try:
        robot.connect()
        start = robot.get_observation()
        robot.send_action({**{name: start[name] for name in robot.action_features}, "gripper.pos": 10.0})
        # The env stepped once with the action the twin wrote: the gripper went halfway from 30 to 10.
        assert robot.get_observation()["gripper.pos"] == pytest.approx(20.0)
    finally:
        robot.disconnect()


# The G1's socket bridge as an env: lowcmd in, lowstate out, each motor at its commanded position after a step.
G1_ENV = """
import gymnasium as gym
import numpy as np
from gymnasium import spaces

ACTIONS = [f"motor_cmd.{i}.{f}" for i in range(29) for f in ("q", "dq", "kp", "kd", "tau")]
STATES = [f"motor_state.{i}.{f}" for i in range(29) for f in ("q", "dq", "tau_est")] + [
    f"imu_state.{f}.{i}" for f, n in (("quaternion", 4), ("gyroscope", 3), ("accelerometer", 3)) for i in range(n)
]


def sim_settings(task, **_):
    return {"fps": 250, "state_names": STATES, "action_names": ACTIONS, "robot_type": ROBOT_TYPE}


class Body(gym.Env):
    def __init__(self):
        self.observation_space = spaces.Dict({"agent_pos": spaces.Box(-np.inf, np.inf, (len(STATES),), np.float32)})
        self.action_space = spaces.Box(-np.inf, np.inf, (len(ACTIONS),), np.float32)
        self._max_episode_steps = 10**6
        self.task = "body"

    def _obs(self):
        state = np.zeros((29, 3))
        state[:, 0] = self.q
        return {"agent_pos": np.concatenate([state.ravel(), [1, 0, 0, 0], np.zeros(6)]).astype(np.float32)}

    def reset(self, seed=None, **_):
        self.q = np.zeros(29)
        return self._obs(), {}

    def step(self, action):
        self.q = np.asarray(action).reshape(29, 5)[:, 0]
        return self._obs(), 0.0, False, False, {}


def make_env(n_envs=1, use_async_envs=False, **_):
    return {"body": {0: gym.vector.SyncVectorEnv([Body] * n_envs)}}
"""


def test_unitree_g1_runs_through_its_own_class(tmp_path):
    pytest.importorskip("unitree_sdk2py")
    pytest.importorskip("zmq")
    from lerobot.robots.unitree_g1 import UnitreeG1, UnitreeG1Config

    config = UnitreeG1Config(
        calibration_dir=tmp_path, ease_in_s=0.0, env=_env(tmp_path, G1_ENV, "unitree_g1")
    )
    robot = make_robot_from_config(config)
    try:
        assert isinstance(robot.robot, UnitreeG1)
        assert robot.action_features == robot.robot.action_features
        robot.connect()
        # The robot's own state loop steps the env and reads its lowstate; its lowcmd is the env's action.
        robot.send_action({"kLeftElbow.q": 0.5})
        deadline = time.monotonic() + 5
        while robot.get_observation()["kLeftElbow.q"] != pytest.approx(0.5) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert robot.get_observation()["kLeftElbow.q"] == pytest.approx(0.5)

        robot.start_episode()
        assert robot.robot.subscribe_thread.is_alive()
        assert robot.get_observation()["kLeftElbow.q"] == pytest.approx(0.0)
    finally:
        robot.disconnect()
    assert not robot.robot.subscribe_thread.is_alive()


# An env that speaks any transport: each step sets every state component to the action component of the same name.
ECHO_ENV = """
import gymnasium as gym
import numpy as np
from gymnasium import spaces


def sim_settings(task, **_):
    return {
        "fps": FPS, "state_names": STATE, "action_names": ACTION, "robot_type": ROBOT_TYPE, "calibration": CALIBRATION
    }


class Echo(gym.Env):
    def __init__(self):
        cameras = {"pixels": spaces.Dict({c: spaces.Box(0, 255, (48, 64, 3), np.uint8) for c in CAMERAS})}
        self.observation_space = spaces.Dict(
            {"agent_pos": spaces.Box(-np.inf, np.inf, (len(STATE),), np.float32), **(cameras if CAMERAS else {})}
        )
        self.action_space = spaces.Box(-np.inf, np.inf, (len(ACTION),), np.float32)
        self._max_episode_steps = 10**6
        self.task = "echo"

    def reset(self, seed=None, **_):
        self.state = np.array([INIT.get(name, 0.0) for name in STATE])
        return self._obs(), {}

    def step(self, action):
        command = dict(zip(ACTION, np.asarray(action)))
        self.state = np.array([command.get(name, value) for name, value in zip(STATE, self.state)])
        return self._obs(), 0.0, False, False, {}

    def _obs(self):
        cameras = {"pixels": {c: np.full((48, 64, 3), 100, np.uint8) for c in CAMERAS}}
        return {"agent_pos": self.state.astype(np.float32), **(cameras if CAMERAS else {})}


def make_env(n_envs=1, use_async_envs=False, **_):
    return {"echo": {0: gym.vector.SyncVectorEnv([Echo] * n_envs)}}
"""


def _echo_env(
    tmp_path, robot_type, state, action, fps=30, init=None, cameras=(), calibration=None
) -> HubEnvConfig:
    header = (
        f"ROBOT_TYPE, STATE, ACTION, FPS, INIT, CAMERAS, CALIBRATION = {robot_type!r}, {state!r}, {action!r}, "
        f"{fps}, {init or {}!r}, {list(cameras)!r}, {calibration!r}\n"
    )
    path = tmp_path / "env"
    path.mkdir()
    (path / "env.py").write_text(header + ECHO_ENV)
    return HubEnvConfig(hub_path=str(path), trust_remote_code=True)


def _names(motors, suffixes, prefix=""):
    return [f"{prefix}{motor}.{suffix}" for motor in motors for suffix in suffixes]


SO_MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def test_each_arm_of_a_bimanual_robot_speaks_its_side_of_the_env(tmp_path):
    names = _names(SO_MOTORS, ["pos"], "left_") + _names(SO_MOTORS, ["pos"], "right_")
    config = BiSOFollowerConfig(
        left_arm_config=SOFollowerConfig(),
        right_arm_config=SOFollowerConfig(),
        calibration_dir=tmp_path,
        env=_echo_env(tmp_path, "bi_so_follower", names, names),
    )
    robot = make_robot_from_config(config)
    try:
        robot.connect()
        action = dict.fromkeys(names, 0.0) | {"left_shoulder_pan.pos": 10.0, "right_elbow_flex.pos": -20.0}
        robot.send_action(action)
        observation = robot.get_observation()
        assert {name: observation[name] for name in names} == pytest.approx(action)
    finally:
        robot.disconnect()


def test_mobile_base_velocities_go_through_its_wheels(tmp_path):
    motors = [f"arm_{m}" for m in SO_MOTORS] + ["base_left_wheel", "base_back_wheel", "base_right_wheel"]
    names = _names(motors, ["pos", "vel"])
    config = LeKiwiConfig(
        cameras={}, calibration_dir=tmp_path, env=_echo_env(tmp_path, "lekiwi", names, names)
    )
    robot = make_robot_from_config(config)
    try:
        assert robot.arm_action_prefix == "arm_"
        robot.connect()
        action = dict.fromkeys(robot.action_features, 0.0) | {"x.vel": 0.1, "y.vel": 0.05, "theta.vel": 10.0}
        robot.send_action(action)
        observation = robot.get_observation()
        # The robot's own kinematics turn the base velocity into wheel speeds, and the wheel speeds back.
        assert robot.read_state()["base_left_wheel.vel"] != 0.0
        assert {k: observation[k] for k in ("x.vel", "y.vel", "theta.vel")} == pytest.approx(
            {"x.vel": 0.1, "y.vel": 0.05, "theta.vel": 10.0}, abs=0.02
        )
    finally:
        robot.disconnect()


def test_mit_motors_receive_the_robot_gains(tmp_path, monkeypatch):
    monkeypatch.setattr("lerobot.motors.damiao.damiao.require_package", lambda *_, **__: None)
    motors = list(OpenArmFollowerConfig().motor_config)
    state = _names(motors, ["pos", "vel", "torque"])
    action = _names(motors, ["pos", "vel", "kp", "kd", "tau"])
    # The echo env returns the commanded gains as state, so that the test sees what the robot sent.
    state += _names(motors, ["kp", "kd"])
    config = OpenArmFollowerConfig(
        calibration_dir=tmp_path, env=_echo_env(tmp_path, "openarm_follower", state, action)
    )
    robot = make_robot_from_config(config)
    try:
        robot.connect()
        robot.send_action(dict.fromkeys(robot.action_features, 0.0) | {"joint_1.pos": 3.0})
        sent = robot.read_state()
        assert sent["joint_1.pos"] == 3.0
        assert (sent["joint_1.kp"], sent["joint_1.kd"]) == (config.position_kp[0], config.position_kd[0])
    finally:
        robot.disconnect()


@pytest.fixture
def yam(monkeypatch):
    monkeypatch.setattr("lerobot.robots.yam_follower.yam_follower.require_package", lambda *_, **__: None)
    return YamFollowerConfig(gravity_compensation=False)


def test_two_arms_with_their_own_control_loops_step_the_env_once(tmp_path, yam):
    from lerobot.robots.bi_yam_follower import BiYamFollowerConfig

    state = _names(YAM_MOTORS, ["pos", "vel", "torque"], "left_") + _names(
        YAM_MOTORS, ["pos", "vel", "torque"], "right_"
    )
    action = _names(YAM_MOTORS, ["pos", "vel", "kp", "kd", "tau"], "left_") + _names(
        YAM_MOTORS, ["pos", "vel", "kp", "kd", "tau"], "right_"
    )
    # Open grippers, within the stroke of the gripper the env declares: no calibration file is read.
    init = {"left_gripper.pos": 0.2, "right_gripper.pos": 0.2}
    gripper = vars(MotorCalibration(id=7, drive_mode=0, homing_offset=0, range_min=6, range_max=350))
    calibration = {"left_gripper": gripper, "right_gripper": gripper}
    config = BiYamFollowerConfig(
        left_arm_config=yam,
        right_arm_config=replace(yam),
        id="sim",
        calibration_dir=tmp_path,
        env=_echo_env(
            tmp_path, "bi_yam_follower", state, action, fps=100, init=init, calibration=calibration
        ),
    )
    robot = make_robot_from_config(config)
    steps = []
    step = robot.step
    robot.step = lambda: (steps.append(time.monotonic()), step())  # type: ignore[method-assign]
    try:
        assert not robot.steps_on_action
        assert robot.robot.left_arm.calibration["gripper"].range_max == 350
        assert not list(tmp_path.glob("*.json"))
        robot.connect()
        # Both arms' control loops run at 100 Hz; the env steps at its 100 Hz, not once per arm.
        start = len(steps)
        time.sleep(1.0)
        assert 60 <= len(steps) - start <= 120
        action = {name: robot.get_observation()[name] for name in robot.action_features}
        robot.send_action(action | {"right_joint_1.pos": 2.0})
        deadline = time.monotonic() + 5
        while (
            robot.get_observation()["right_joint_1.pos"] != pytest.approx(2.0) and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        assert robot.get_observation()["right_joint_1.pos"] == pytest.approx(2.0)
    finally:
        robot.disconnect()


def test_a_robot_still_needs_its_calibration(tmp_path, yam):
    from lerobot.robots.yam_follower import YamFollowerRobotConfig

    names = _names(YAM_MOTORS, ["pos", "vel", "torque"])
    config = YamFollowerRobotConfig(
        id="uncalibrated",
        calibration_dir=tmp_path,
        env=_echo_env(tmp_path, "yam_follower", names, names),
    )
    with pytest.raises(ValueError, match="calibration in simulation too"):
        make_robot_from_config(config)


def _calibration(path: Path, robot_id: str, motors) -> None:
    path.mkdir(parents=True, exist_ok=True)
    calibration = {
        motor: vars(MotorCalibration(id=i, drive_mode=0, homing_offset=0, range_min=-1000, range_max=1000))
        for i, motor in enumerate(motors, start=1)
    }
    (path / f"{robot_id}.json").write_text(json.dumps(calibration))


def test_two_arms_that_open_their_can_controller_in_connect_get_one_twin_each(tmp_path, monkeypatch):
    from enum import IntEnum

    import lerobot.robots.rebot_b601_follower.rebot_b601_follower as rebot
    from lerobot.robots.bi_rebot_b601_follower import BiRebotB601FollowerConfig
    from lerobot.robots.rebot_b601_follower import RebotB601FollowerConfig
    from lerobot.robots.rebot_b601_follower.motor_family import JOINT_NAMES

    # MotorBridge isn't a test dependency: a class with its controller's name stands for it.
    controller = type("Controller", (), {"__module__": "motorbridge.core"})
    monkeypatch.setattr(rebot, "require_package", lambda *_, **__: None)
    monkeypatch.setattr(rebot, "MotorBridgeController", controller)
    monkeypatch.setattr(rebot, "MotorBridgeMode", IntEnum("Mode", {"MIT": 1, "POS_VEL": 2, "FORCE_POS": 4}))
    commands = ["mode", "pos", "vel", "kp", "kd", "tau", "vlim", "ratio"]
    state = [
        *_names(JOINT_NAMES, ["pos", "vel", "torque"], "left_"),
        *_names(JOINT_NAMES, ["pos", "vel", "torque"], "right_"),
    ]
    action = [*_names(JOINT_NAMES, commands, "left_"), *_names(JOINT_NAMES, commands, "right_")]
    for side in ("left", "right"):
        _calibration(tmp_path / "calibration", f"sim_{side}", JOINT_NAMES)
    config = BiRebotB601FollowerConfig(
        left_arm_config=RebotB601FollowerConfig(port="unused_left"),
        right_arm_config=RebotB601FollowerConfig(port="unused_right"),
        id="sim",
        calibration_dir=tmp_path / "calibration",
        env=_echo_env(tmp_path, "bi_rebot_b601_follower", state, action),
    )
    robot = make_robot_from_config(config)
    try:
        robot.connect()
        targets = {"left_elbow_flex.pos": -20.0, "right_elbow_flex.pos": -40.0}
        robot.send_action(dict.fromkeys(robot.action_features, 0.0) | targets)
        assert {name: robot.get_observation()[name] for name in targets} == pytest.approx(targets)
        # The robot's own control modes: the arm joints in MIT, the gripper in FORCE_POS.
        assert (robot._command["right_elbow_flex.mode"], robot._command["right_gripper.mode"]) == (1, 4)
    finally:
        robot.disconnect()
    # Torque off.
    assert robot._command["left_elbow_flex.mode"] == robot._command["right_gripper.mode"] == 0


def test_a_bimanual_arm_disconnecting_first_hands_the_env_clock_over(tmp_path, monkeypatch, caplog):
    import lerobot.robots.metal_follower.metal_follower as metal
    from lerobot.robots.bi_metal_follower import BiMetalFollowerConfig
    from lerobot.robots.metal_follower import MetalFollowerConfig
    from lerobot.robots.metal_follower.config_metal_follower import MOTOR_NAMES

    monkeypatch.setattr(metal, "require_package", lambda *_, **__: None)
    mit = ["pos", "vel", "kp", "kd", "tau"]
    state = [
        *_names(MOTOR_NAMES, ["pos", "vel", "torque"], "left_"),
        *_names(MOTOR_NAMES, ["pos", "vel", "torque"], "right_"),
    ]
    action = [*_names(MOTOR_NAMES, mit, "left_"), *_names(MOTOR_NAMES, mit, "right_")]
    config = BiMetalFollowerConfig(
        left_arm_config=MetalFollowerConfig(gravity_compensation=False),
        right_arm_config=MetalFollowerConfig(gravity_compensation=False),
        env=_echo_env(tmp_path, "bi_metal_follower", state, action, fps=100),
    )
    robot = make_robot_from_config(config)
    robot.connect()
    targets = {"left_shoulder_pan.pos": 8.0, "right_shoulder_pan.pos": -6.0}
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        robot.send_action(dict.fromkeys(robot.action_features, 0.0) | targets)
        if {name: robot.get_observation()[name] for name in targets} == pytest.approx(targets):
            break
        time.sleep(0.01)
    assert {name: robot.get_observation()[name] for name in targets} == pytest.approx(targets)
    # Each arm returns to rest before releasing torque: the right one too, after the left arm's loop has stopped.
    robot.disconnect()
    assert not [record.message for record in caplog.records if record.levelname in ("WARNING", "ERROR")]


def test_a_robot_behind_an_sdk_server_runs_through_its_http_calls(tmp_path):
    from lerobot.robots.earthrover_mini_plus import EarthRoverMiniPlusConfig

    # The env models speed and the wheels, not the battery or GPS, which read as the SDK's defaults.
    state = ["speed", "linear", "angular", "lamp", *[f"rpms.{i}" for i in range(4)]]
    env = _echo_env(
        tmp_path,
        "earthrover_mini_plus",
        state,
        ["linear", "angular", "lamp"],
        init={"speed": 3.0},
        cameras=("front", "rear"),
    )
    robot = make_robot_from_config(EarthRoverMiniPlusConfig(env=env))
    try:
        robot.connect()
        robot.send_action({"linear_velocity": 0.5, "angular_velocity": -0.2})
        assert (robot._command["linear"], robot._command["angular"]) == pytest.approx((0.5, -0.2))
        observation = robot.get_observation()
        assert (observation["speed"], observation["battery_level"]) == (3.0, 0.0)
        assert observation["front"].shape == observation["rear"].shape == (48, 64, 3)
    finally:
        robot.disconnect()


def test_a_client_runs_with_its_host_in_the_env(tmp_path):
    from lerobot.robots.lekiwi import LeKiwiClientConfig

    motors = [f"arm_{m}" for m in SO_MOTORS] + ["base_left_wheel", "base_back_wheel", "base_right_wheel"]
    names = _names(motors, ["pos", "vel"])
    # A LeKiwi env: the client reaches it through LeKiwi's host, as on the robot.
    env = _echo_env(tmp_path, "lekiwi", names, names, cameras=("front",))
    robot = make_robot_from_config(LeKiwiClientConfig(cameras={}, env=env))
    try:
        assert robot.robot_type == "lekiwi_client"
        robot.connect()
        velocities = {"x.vel": 0.1, "y.vel": 0.0, "theta.vel": 20.0}
        robot.send_action(
            dict.fromkeys(robot.action_features, 0.0) | {"arm_elbow_flex.pos": 15.0} | velocities
        )
        observation = robot.get_observation()
        assert observation["arm_elbow_flex.pos"] == pytest.approx(15.0)
        assert {name: observation[name] for name in velocities} == pytest.approx(velocities, abs=0.02)
        assert observation["front"].shape == (48, 64, 3)
    finally:
        robot.disconnect()


def test_a_robot_with_its_own_sdk_client_runs_under_it(tmp_path):
    pytest.importorskip("menlo.asimov")
    from lerobot.robots.asimov import AsimovConfig
    from lerobot.robots.asimov.constants import ASIMOV_JOINTS

    imu = (
        [f"imu.gravity.{a}" for a in "xyz"]
        + [f"imu.gyro.{a}" for a in "xyz"]
        + [f"imu.quat.{a}" for a in "wxyz"]
    )
    state = [*(f"{joint}.pos" for joint in ASIMOV_JOINTS), *imu, "vx", "vy", "vyaw"]
    env = _echo_env(tmp_path, "asimov", state, ["vx", "vy", "vyaw"], fps=50, init={"imu.quat.w": 1.0})
    robot = make_robot_from_config(AsimovConfig(max_linear_velocity=0.3, env=env))
    try:
        robot.connect()
        # The SDK client clamps the command to the robot's limits and holds it, as on hardware.
        sent = robot.send_action({"x.vel": 0.8, "y.vel": 0.0, "theta.vel": 0.0})
        assert sent["x.vel"] == pytest.approx(0.3)
        assert robot._command["vx"] == pytest.approx(0.3)
        assert robot.get_observation()["imu.quat.w"] == 1.0
    finally:
        robot.disconnect()
