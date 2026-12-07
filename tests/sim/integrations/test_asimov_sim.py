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

"""Offline contracts plus opt-in physics/recording checks using the pinned public assets."""

import json
import os
import socket
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import draccus
import numpy as np
import pytest

from lerobot.robots import RobotConfig, make_robot_from_config
from lerobot.robots.asimov import Asimov, AsimovConfig
from lerobot.robots.asimov.camera_asimov import AsimovCameraConfig
from lerobot.robots.asimov.constants import BASE_ACTIONS
from lerobot.robots.asimov.simulation import AsimovSimRobot
from lerobot.robots.utils import check_control_rate
from lerobot.sim.integrations import asimov


@pytest.mark.parametrize("host", ["albert.simulation", "ALBERT.SIMULATION."])
def test_host_routes_offline_without_sdk_or_dns(monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", Mock(side_effect=AssertionError("DNS must not be used")))
    monkeypatch.setattr(asimov, "_assets", Mock(side_effect=AssertionError("features need no assets")))
    monkeypatch.setattr("lerobot.robots.asimov.asimov.require_package", Mock(side_effect=AssertionError))
    config = AsimovConfig(host=host, cameras={"overview": AsimovCameraConfig(width=160, height=120)})
    robot = make_robot_from_config(config)
    try:
        assert isinstance(robot, AsimovSimRobot)
        assert list(robot.action_features) == list(BASE_ACTIONS)
        assert list(robot.observation_features) == [*asimov.STATE_NAMES, "overview"]
        assert robot.observation_features["overview"] == (120, 160, 3)
        assert robot.descriptor.control_mode == "velocity"
        assert robot.robot_type == "asimov" and robot.record_sent_action
        check_control_rate(robot, 30, "--fps")
        with pytest.raises(ValueError, match="fps"):
            check_control_rate(robot, 60, "--fps")
        with pytest.raises(ValueError, match="make_robot_from_config"):
            Asimov(config)
    finally:
        robot.disconnect()


def test_generic_sim_config_has_same_contract() -> None:
    config = draccus.decode(RobotConfig, {"type": "sim", "env": {"type": "asimov_sim", "fps": 50}})
    robot = make_robot_from_config(config)
    try:
        assert tuple(robot.observation_features) == asimov.STATE_NAMES
        assert tuple(robot.action_features) == BASE_ACTIONS
        assert robot.descriptor.fps == 50
    finally:
        robot.disconnect()


def test_simulation_matches_physical_feature_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lerobot.robots.asimov.asimov.require_package", Mock())
    hardware = make_robot_from_config(AsimovConfig(host="albert.local"))
    simulated = make_robot_from_config(AsimovConfig(host="albert.simulation"))
    try:
        assert isinstance(hardware, Asimov)
        assert list(simulated.observation_features.items()) == list(hardware.observation_features.items())
        assert list(simulated.action_features.items()) == list(hardware.action_features.items())
    finally:
        hardware.disconnect()
        simulated.disconnect()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fps": 25},
        {"cameras": {"unknown": (64, 48)}},
        {"cameras": {"front": (0, 48)}},
        {"velocity_limits": (0.3, float("nan"), 30)},
    ],
)
def test_invalid_settings_fail_before_asset_download(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        asimov.sim_settings("walk", **kwargs)


@pytest.fixture
def physics_env() -> Iterator[asimov.AsimovEnv]:
    if os.environ.get("LEROBOT_TEST_ASIMOV_SIM") != "1":
        pytest.skip("Set LEROBOT_TEST_ASIMOV_SIM=1 to download pinned assets and run CPU physics")
    pytest.importorskip("mujoco")
    pytest.importorskip("onnxruntime")
    env = asimov.AsimovEnv(velocity_limits=(0.4, 0.4, 45.0))
    try:
        env.reset()
        yield env
    finally:
        env.close()


@pytest.mark.parametrize("fps", [30, 50, 60])
def test_physics_timing_and_reset(physics_env: asimov.AsimovEnv, fps: int) -> None:
    env = physics_env
    env.fps = fps
    initial, _ = env.reset(seed=7)
    for i in range(fps * 2):
        observation, _, terminated, truncated, info = env.step(np.array([0.3, 0.0, 0.0]))
        assert not terminated and not truncated
        assert abs(info["sim_time"] - (i + 1) / fps) <= 0.0025 + 1e-10
        assert env.observation_space.contains(observation)
    assert info["sim_time"] == pytest.approx(2.0)
    restored, _ = env.reset(seed=7)
    np.testing.assert_array_equal(restored["agent_pos"], initial["agent_pos"])
    assert env.data.time == 0 and not env.last_action.any()
    # Reset removes all previous command/history: the next zero step is reproducible.
    first = env.step(np.zeros(3))[0]["agent_pos"]
    env.reset(seed=7)
    np.testing.assert_array_equal(env.step(np.zeros(3))[0]["agent_pos"], first)


def test_policy_units_and_motor_observations(
    physics_env: asimov.AsimovEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = physics_env
    inputs = []
    original = env._policy_step

    def capture(command: np.ndarray) -> None:
        inputs.append(command.copy())
        original(command)

    monkeypatch.setattr(env, "_policy_step", capture)
    env.step(np.array([0.3, -0.2, 45.0]))
    np.testing.assert_allclose(inputs[0], [0.3, -0.2, np.pi / 4])
    joints = env.data.qpos[env.qids]
    state = dict(zip(asimov.STATE_NAMES, env._observation()["agent_pos"], strict=True))
    assert state["L_Ankle_A.pos"] == pytest.approx(2.02 * joints[4] - 0.8 * joints[5])
    assert state["L_Ankle_B.pos"] == pytest.approx(-2.02 * joints[4] - 0.8 * joints[5])
    assert np.linalg.norm([state[f"imu.quat.{axis}"] for axis in "wxyz"]) == pytest.approx(1.0)
    assert state["mode"] == 2 and state["faulted"] == 0


@pytest.mark.parametrize(
    "command,axis,sign", [([0.3, 0, 0], 0, 1), ([0, 0.4, 0], 1, 1), ([0, 0, 45], 2, 1), ([0, 0, -45], 2, -1)]
)
def test_learned_controller_moves_free_base(
    physics_env: asimov.AsimovEnv, command: list, axis: int, sign: int
) -> None:
    env = physics_env
    yaw = 0.0
    for i in range(8 * env.fps):
        _, _, terminated, truncated, info = env.step(np.zeros(3) if i < 2 * env.fps else np.array(command))
        assert not terminated and not truncated
        yaw += float(env._imu(env.pelvis)[0][2]) / env.fps
    motion = yaw if axis == 2 else info["base_position"][axis]
    assert sign * motion > 0.5


def test_fall_and_time_limit_require_reset(physics_env: asimov.AsimovEnv) -> None:
    env = physics_env
    env.data.qpos[2] = 0.8
    env.data.qpos[3:7] = [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]
    asimov.mujoco.mj_forward(env.model, env.data)
    observation, _, terminated, _, _ = env.step(np.zeros(3))
    assert terminated and observation["agent_pos"][-1] == 1.0
    with pytest.raises(RuntimeError, match="Reset"):
        env.step(np.zeros(3))
    env.reset()
    env._max_episode_steps = 1
    assert env.step(np.zeros(3))[3]
    with pytest.raises(RuntimeError, match="Reset"):
        env.step(np.zeros(3))


def test_robot_clamps_commands_without_holding_previous_axes(physics_env: asimov.AsimovEnv) -> None:
    robot = make_robot_from_config(AsimovConfig(host="albert.simulation"))
    try:
        robot.connect()
        assert robot.send_action({"x.vel": 2.0, "theta.vel": 90.0}) == pytest.approx(
            {"x.vel": 0.3, "y.vel": 0.0, "theta.vel": 30.0}
        )
        assert robot.send_action({"y.vel": -0.1}) == pytest.approx(
            {"x.vel": 0.0, "y.vel": -0.1, "theta.vel": 0.0}
        )
        for invalid in ({"theta.vel": float("nan")}, {"x.vel": float("inf")}, {"unknown": 0}):
            with pytest.raises(ValueError):
                robot.send_action(invalid)
        before = robot.get_observation()
        robot.hold()
        assert robot.get_observation() == before  # Wall-clock stalls do not advance physics.
    finally:
        robot.disconnect()


@pytest.mark.dataset
@pytest.mark.hardware
@pytest.mark.viz
def test_record_simulated_video(
    physics_env: asimov.AsimovEnv, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if os.environ.get("LEROBOT_TEST_ASIMOV_RENDER") != "1":
        pytest.skip("Set LEROBOT_TEST_ASIMOV_RENDER=1 with a working MuJoCo OpenGL backend")
    av = pytest.importorskip("av")
    from lerobot.scripts import lerobot_record
    from lerobot.teleoperators.keyboard import KeyboardTeleop

    monkeypatch.setattr(
        lerobot_record,
        "init_keyboard_listener",
        lambda **kw: (None, {"exit_early": False, "stop_recording": False, "rerecord_episode": False}),
    )
    monkeypatch.setattr("lerobot.teleoperators.keyboard.teleop_keyboard.require_package", Mock())
    monkeypatch.setattr(KeyboardTeleop, "is_connected", property(lambda self: self.listener is not None))

    def connect(self: KeyboardTeleop, calibrate: bool = True) -> None:
        self.listener = Mock()
        self.event_queue.put(("z", True))  # AZERTY forward

    monkeypatch.setattr(KeyboardTeleop, "connect", connect)
    cfg = draccus.parse(
        lerobot_record.RecordConfig,
        args=[
            "--robot.type=asimov",
            "--robot.host=albert.simulation",
            f"--robot.calibration_dir={tmp_path}",
            "--robot.cameras={front: {type: asimov, width: 64, height: 48}, overview: {type: asimov, width: 160, height: 120}}",
            "--teleop.type=composite",
            "--teleop.base.type=keyboard",
            f"--teleop.base.calibration_dir={tmp_path}",
            "--teleop.mapping.type=keyboard",
            "--teleop.mapping.layout=azerty",
            "--teleop.mapping.linear_speeds=[0.9]",
            "--teleop.mapping.angular_speeds=[45]",
            "--dataset.repo_id=test/asimov-simulation",
            f"--dataset.root={tmp_path / 'recording'}",
            "--dataset.single_task=Walk forward",
            "--dataset.num_episodes=2",
            "--dataset.episode_time_s=0.4",
            "--dataset.reset_time_s=0",
            "--dataset.push_to_hub=false",
            "--dataset.rgb_encoder.vcodec=h264",
            "--play_sounds=false",
        ],
    )
    dataset = lerobot_record.record(cfg)
    assert dataset.num_episodes == 2 and dataset.num_frames > 0
    assert dataset.features["action"]["names"] == list(BASE_ACTIONS)
    for action in dataset.hf_dataset["action"]:
        np.testing.assert_allclose(action, [0.3, 0.0, 0.0])
    assert dataset.features["observation.state"]["names"] == list(asimov.STATE_NAMES)
    for camera, shape in (("front", (48, 64, 3)), ("overview", (120, 160, 3))):
        assert dataset.features[f"observation.images.{camera}"]["dtype"] == "video"
        frames = []
        for path in dataset.root.glob(f"videos/observation.images.{camera}/**/*.mp4"):
            with av.open(str(path)) as container:
                frames.extend(frame.to_ndarray(format="rgb24") for frame in container.decode(video=0))
        assert len(frames) == dataset.num_frames
        assert frames[0].shape == shape and frames[0].std() > 10


@pytest.mark.parametrize("invalid", ["joint_order", "tensor_shape", "action_scale"])
def test_incompatible_policy_rejected(
    physics_env: asimov.AsimovEnv, monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    session = Mock(wraps=physics_env.session)
    metadata = dict(physics_env.session.get_modelmeta().custom_metadata_map)
    if invalid == "joint_order":
        metadata["joint_names"] = json.dumps(list(reversed(asimov.JOINT_NAMES[:12])))
    elif invalid == "action_scale":
        metadata["action_scale"] = "[1.0]"
    else:
        session.get_inputs.return_value = [SimpleNamespace(name="obs", shape=[1, 78], type="tensor(float)")]
    session.get_modelmeta.return_value = SimpleNamespace(custom_metadata_map=metadata)
    monkeypatch.setattr(asimov.ort, "InferenceSession", Mock(return_value=session))
    with pytest.raises(ValueError, match="Asimov"):
        asimov.AsimovEnv()
