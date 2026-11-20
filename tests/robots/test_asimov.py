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

"""Exercise the robot contract without a robot or the optional Menlo SDK."""

import threading
import time
from dataclasses import dataclass
from math import radians
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import draccus
import numpy as np
import pytest

from lerobot.cameras import DepthCamera, make_cameras_from_configs
from lerobot.robots import RobotConfig, make_robot_from_config
from lerobot.robots.asimov import Asimov, AsimovConfig, asimov as module
from lerobot.robots.asimov.asimov import JOINT_INDEX, MENLO_AMP_KP
from lerobot.robots.asimov.camera_asimov import AsimovCamera, AsimovCameraConfig
from lerobot.robots.asimov.constants import ASIMOV_JOINTS, BASE_ACTIONS
from lerobot.teleoperators.keyboard import KeyboardTeleop
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError


def profile(livekit: object | None = None, host: str | None = "192.0.2.10") -> SimpleNamespace:
    """A saved Menlo SDK robot profile with Manager credentials."""
    udp = SimpleNamespace(host=host) if host is not None else None
    return SimpleNamespace(livekit=object() if livekit is None else livekit, udp=udp)


@dataclass
class Velocity:
    vx: float = 0.0
    vy: float = 0.0
    vyaw: float = 0.0


@pytest.fixture
def setup_robot(monkeypatch, tmp_path):
    state = SimpleNamespace(
        joints=tuple(SimpleNamespace(name=name, pos=i / 100) for i, name in enumerate(ASIMOV_JOINTS)),
        gravity=(0.0, 0.0, -1.0),
        gyro=(0.1, 0.2, 0.3),
        quat=(1.0, 0.0, 0.0, 0.0),
        age_s=0.01,
        mode=2,
        faulted=False,
    )
    client = Mock(connected=True)
    client.get_state.return_value = state
    client.info.joint_names = ASIMOV_JOINTS
    sdk = SimpleNamespace(
        Robot=Mock(return_value=client),
        ConnectionConfig=Mock(side_effect=lambda **kw: SimpleNamespace(**kw)),
        UdpConfig=Mock(side_effect=lambda **kw: SimpleNamespace(**kw)),
        Limits=Velocity,
        Velocity=Velocity,
        Mode=SimpleNamespace(DAMP=0, STAND=1, MOVE=2, FAULT_DAMP=5),
    )

    def set_velocity(vx, vy, vyaw, *, duration, wait, timeout):
        assert duration > 0 and wait is False and timeout == 0.0
        limits = sdk.Robot.call_args.kwargs["limits"]
        command = Velocity(
            *(
                max(-limit, min(limit, value))
                for value, limit in zip((vx, vy, vyaw), (limits.vx, limits.vy, limits.vyaw), strict=True)
            )
        )
        return SimpleNamespace(command=command)

    client.set_velocity.side_effect = set_velocity
    monkeypatch.setattr(module, "menlo", sdk)
    monkeypatch.setattr(module, "require_package", Mock())
    route_socket = MagicMock()
    route_socket.__enter__.return_value = route_socket
    route_socket.getsockname.return_value = ("192.0.2.20", 49152)
    socket_factory = Mock(return_value=route_socket)
    monkeypatch.setattr(
        module,
        "socket",
        SimpleNamespace(
            AF_INET=module.socket.AF_INET,
            SOCK_DGRAM=module.socket.SOCK_DGRAM,
            getaddrinfo=module.socket.getaddrinfo,
            socket=socket_factory,
        ),
    )
    cameras = {}
    monkeypatch.setattr(module, "make_cameras_from_configs", lambda configs: cameras)
    robots = []

    def make(**kwargs):
        config = AsimovConfig(host="192.0.2.10", calibration_dir=tmp_path, **kwargs)
        robot = make_robot_from_config(config)
        robots.append(robot)
        return robot

    yield SimpleNamespace(
        make=make,
        client=client,
        sdk=sdk,
        state=state,
        cameras=cameras,
        route_socket=route_socket,
        socket_factory=socket_factory,
    )
    for robot in robots:
        # Tests explicitly exercise failures; remove those before fixture teardown.
        client.close.side_effect = None
        for camera in cameras.values():
            if isinstance(camera, Mock):
                camera.disconnect.side_effect = None
        robot.disconnect()


def test_onboard_camera_shares_connection_and_cleans_up(setup_robot):
    env = setup_robot
    config = draccus.decode(
        AsimovConfig,
        {"host": "192.0.2.10", "cameras": {"front": {"type": "asimov", "width": 4, "height": 2}}},
    ).cameras["front"]
    camera = AsimovCamera(config)
    env.cameras["front"] = camera
    pixels = np.full((4, 8, 3), [200, 50, 10], dtype=np.uint8)
    frame = SimpleNamespace(encoding="rgb8", width=8, height=4, age_s=0.01, to_numpy=lambda: pixels)
    env.client.camera.photo.return_value = frame
    env.client.camera.latest.return_value = frame
    livekit = object()
    env.sdk.ConnectionConfig.from_environment.return_value = profile(livekit)
    robot = env.make(sdk_robot="test_robot", cameras={"front": config})
    assert robot.observation_features["front"] == (2, 4, 3)
    robot.connect()
    env.client.connect.assert_called_once_with("hybrid", timeout=5.0, persist=False)
    env.sdk.ConnectionConfig.from_environment.assert_called_once_with(robot="test_robot")
    assert env.sdk.Robot.call_args.args[0].livekit is livekit
    np.testing.assert_array_equal(robot.get_observation()["front"], np.full((2, 4, 3), [200, 50, 10]))
    np.testing.assert_array_equal(camera.read_latest(), robot.get_observation()["front"])
    frame.age_s = 1.0
    with pytest.raises(TimeoutError, match="recent frame"):
        camera.read_latest()
    robot.disconnect()
    assert not camera.is_connected
    env.client.close.assert_called_once()
    env.client.set_velocity.assert_not_called()

    env.client.camera.photo.side_effect = TimeoutError("no video")
    with pytest.raises(TimeoutError, match="no video"):
        robot.connect()
    assert not robot.is_connected
    assert not camera.is_connected


@pytest.mark.parametrize(
    "encoding,dtype,shape",
    [("bgr8", np.uint8, (2, 4, 3)), ("rgb8", float, (2, 4, 3)), ("rgb8", np.uint8, (2, 4))],
)
def test_onboard_camera_rejects_invalid_pixels(encoding, dtype, shape):
    camera = AsimovCamera(AsimovCameraConfig(width=4, height=2))
    stream = Mock()
    stream.photo.return_value = SimpleNamespace(
        encoding=encoding, width=4, height=2, to_numpy=lambda: np.zeros(shape, dtype=dtype)
    )
    with pytest.raises(ValueError, match="RGB"):
        camera.connect(stream=stream)
    assert not camera.is_connected


def test_features_and_factory_before_connection(setup_robot):
    env = setup_robot
    robot = env.make()
    assert isinstance(robot, Asimov)
    assert robot.config.type == "asimov"
    assert set(robot.action_features) == set(BASE_ACTIONS)
    assert len(robot.observation_features) == 37
    assert "x.vel" not in robot.observation_features  # Firmware does not report odometry.
    assert robot.is_calibrated and not robot.is_connected
    env.sdk.Robot.assert_not_called()


@pytest.mark.parametrize("recovers", [True, False])
def test_recording_camera_waits_for_fresh_frame_after_stall(
    setup_robot: SimpleNamespace, recovers: bool
) -> None:
    env = setup_robot
    camera_config = AsimovCameraConfig(width=4, height=2, read_timeout_s=1.5)
    camera = AsimovCamera(camera_config)
    env.cameras["front"] = camera
    pixels = np.full((2, 4, 3), 100, dtype=np.uint8)
    fresh = SimpleNamespace(encoding="rgb8", width=4, height=2, age_s=0.01, to_numpy=lambda: pixels)
    env.client.camera.photo.return_value = fresh
    env.sdk.ConnectionConfig.from_environment.return_value = profile()
    robot = env.make(sdk_robot="test_robot", cameras={"front": camera_config})
    robot.connect()
    env.client.camera.latest.return_value = SimpleNamespace(age_s=1.0)
    env.client.camera.photo.reset_mock()

    def next_frame(*, timeout: float):
        assert timeout == 1.5
        if not recovers:
            raise TimeoutError("stream stopped")
        env.state.gyro = (0.0, 0.0, 0.7)
        return fresh

    env.client.camera.photo.side_effect = next_frame
    if recovers:
        observation = robot.get_observation()
        np.testing.assert_array_equal(observation["front"], pixels)
        assert observation["imu.gyro.z"] == 0.7
    else:
        with pytest.raises(TimeoutError, match="stream stopped"):
            robot.get_observation()
    env.client.camera.photo.assert_called_once_with(timeout=1.5)
    env.client.set_velocity.assert_not_called()


@pytest.mark.parametrize("timeout", [0.0, float("nan")])
def test_onboard_camera_rejects_invalid_read_timeout(timeout: float) -> None:
    with pytest.raises(ValueError, match="read_timeout_s"):
        AsimovCameraConfig(read_timeout_s=timeout)


@pytest.mark.parametrize("state_host", [None, "192.0.2.30"])
def test_connection_observes_without_changing_mode(
    setup_robot: SimpleNamespace, state_host: str | None
) -> None:
    env = setup_robot
    env.state.mode = 0  # DAMP can be observed, but not driven.
    robot = env.make(state_host=state_host)
    robot.connect()
    assert robot.is_connected
    env.client.connect.assert_called_once_with("udp", timeout=5.0, persist=False)
    env.sdk.UdpConfig.assert_called_once_with(
        host="192.0.2.10",
        command_port=8850,
        state_bind=(state_host or "192.0.2.20", 8851),
        state_source="192.0.2.10",
        version_port=3000,
        version_timeout=5.0,
    )
    if state_host is None:
        env.socket_factory.assert_called_once_with(module.socket.AF_INET, module.socket.SOCK_DGRAM)
        env.route_socket.connect.assert_called_once_with(("192.0.2.10", 8850))
        env.route_socket.send.assert_not_called()
        env.route_socket.sendto.assert_not_called()
        env.route_socket.__exit__.assert_called_once()
    else:
        env.socket_factory.assert_not_called()
    env.client.stand.assert_not_called()
    env.client.damp.assert_not_called()
    env.client.set_velocity.assert_not_called()
    with pytest.raises(DeviceAlreadyConnectedError):
        robot.connect()


def test_address_detection_failure_does_not_open_sdk_connection(setup_robot: SimpleNamespace) -> None:
    env = setup_robot
    env.route_socket.connect.side_effect = OSError("No route to host")
    robot = env.make()
    with pytest.raises(ConnectionError, match="--robot.state_host"):
        robot.connect()
    env.route_socket.__exit__.assert_called_once()
    env.sdk.Robot.assert_not_called()
    assert not robot.is_connected


def test_observation_contains_measured_state_and_camera(setup_robot):
    env = setup_robot
    camera = Mock(is_connected=False)
    camera.connect.side_effect = lambda: setattr(camera, "is_connected", True)
    image = np.zeros((32, 48, 3), dtype=np.uint8)
    camera.read_latest.return_value = image
    env.cameras["front"] = camera
    robot = env.make(cameras={"front": SimpleNamespace(width=48, height=32, fps=30)})
    robot.connect()
    observation = robot.get_observation()
    assert set(observation) == set(robot.observation_features)
    assert observation["Neck_Pitch.pos"] == pytest.approx(0.24)
    assert observation["imu.gravity.z"] == -1.0
    assert observation["imu.quat.w"] == 1.0
    assert observation["mode"] == 2.0
    assert observation["front"] is image
    assert robot.observation_features["front"] == image.shape


def test_actions_convert_units_and_return_sdk_command(setup_robot, caplog):
    env = setup_robot
    robot = env.make(max_angular_velocity=40.0)
    robot.connect()
    action = {"x.vel": 0.9, "y.vel": -0.8, "theta.vel": 90.0}
    with caplog.at_level("WARNING"):
        sent = robot.send_action(action)
        robot.send_action(action)
    # Report clamping once without flooding the control loop's logs.
    assert [record.message.startswith("Asimov clamped") for record in caplog.records] == [True]
    assert sent == pytest.approx({"x.vel": 0.3, "y.vel": -0.2, "theta.vel": 40.0})
    env.client.set_velocity.assert_any_call(
        vx=0.9,
        vy=-0.8,
        vyaw=radians(90),
        duration=0.25,
        wait=False,
        timeout=0.0,
    )
    env.client.set_velocity.reset_mock()
    assert action["theta.vel"] == 90.0
    assert robot.send_action({"x.vel": -0.1}) == {"x.vel": -0.1, "y.vel": 0.0, "theta.vel": 0.0}
    assert robot.send_action({}) == dict.fromkeys(BASE_ACTIONS, 0.0)


def test_depth_only_camera_matches_features(setup_robot):
    env = setup_robot
    camera = Mock(
        spec=DepthCamera,
        is_connected=False,
        use_rgb=False,
        use_depth=True,
        connect=Mock(),
        disconnect=Mock(),
        read_latest=Mock(),
    )
    camera.connect.side_effect = lambda: setattr(camera, "is_connected", True)
    depth = np.zeros((32, 48, 1), dtype=np.float32)
    camera.read_latest_depth.return_value = depth
    env.cameras["front"] = camera
    robot = env.make(
        cameras={
            "front": SimpleNamespace(width=48, height=32, fps=30, use_rgb=False, use_depth=True),
        }
    )
    robot.connect()
    observation = robot.get_observation()
    assert set(observation) == set(robot.observation_features)
    assert observation["front_depth"] is depth
    assert "front" not in observation
    camera.read_latest.assert_not_called()


def test_camera_cannot_overwrite_proprioception(setup_robot):
    with pytest.raises(ValueError, match="collides"):
        setup_robot.make(cameras={"mode": SimpleNamespace(width=48, height=32, fps=30)})


@pytest.mark.parametrize("action", [{"theta.vel": float("nan")}, {"x.vel": float("inf")}, {"joint.pos": 0.0}])
def test_invalid_actions_never_reach_sdk(setup_robot, action):
    env = setup_robot
    robot = env.make()
    robot.connect()
    with pytest.raises(ValueError):
        robot.send_action(action)
    env.client.set_velocity.assert_not_called()


@pytest.mark.parametrize("mode,faulted", [(0, False), (1, False), (5, True), (2, True), (-1, False)])
def test_motion_requires_move_and_no_faults(setup_robot, mode, faulted):
    env = setup_robot
    robot = env.make()
    robot.connect()
    env.state.mode, env.state.faulted = mode, faulted
    with pytest.raises(RuntimeError, match="MOVE"):
        robot.send_action({"x.vel": 0.1})
    env.client.set_velocity.assert_not_called()


@pytest.mark.parametrize("age", [0.51, float("inf"), float("nan")])
def test_stale_state_rejected_for_observation_and_action(setup_robot: SimpleNamespace, age: float) -> None:
    env = setup_robot
    robot = env.make(state_read_timeout_s=0.001)
    robot.connect()
    env.state.age_s = age
    with pytest.raises(RuntimeError, match="stale"):
        robot.get_observation()
    with pytest.raises(RuntimeError, match="stale"):
        robot.send_action({"x.vel": 0.1})
    env.client.set_velocity.assert_not_called()


def test_stale_action_never_waits_for_telemetry(
    setup_robot: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = setup_robot
    robot = env.make()
    robot.connect()
    env.state.age_s = 0.7
    clock = SimpleNamespace(monotonic=Mock(return_value=0.0), sleep=Mock())
    monkeypatch.setattr(module, "time", clock)
    with pytest.raises(RuntimeError, match="age 0.700s"):
        robot.send_action({"x.vel": 0.1})
    clock.sleep.assert_not_called()
    env.client.set_velocity.assert_not_called()


def test_observation_wait_stops_on_disconnect(
    setup_robot: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = setup_robot
    robot = env.make()
    robot.connect()
    env.state.age_s = 0.7
    clock = SimpleNamespace(monotonic=Mock(return_value=0.0), sleep=Mock())
    clock.sleep.side_effect = lambda _: setattr(env.client, "connected", False)
    monkeypatch.setattr(module, "time", clock)
    with pytest.raises(DeviceNotConnectedError, match="closed or lost"):
        robot.get_observation()
    env.client.set_velocity.assert_not_called()


@pytest.mark.parametrize(
    "field,value", [("gyro", None), ("quat", (1.0,)), ("gravity", (0.0, 0.0, float("nan"))), ("joints", ())]
)
def test_incomplete_telemetry_is_not_fabricated(setup_robot, field, value):
    env = setup_robot
    robot = env.make()
    robot.connect()
    setattr(env.state, field, value)
    with pytest.raises(ValueError):
        robot.get_observation()


def test_disconnect_after_link_loss_still_releases_resources(setup_robot):
    env = setup_robot
    robot = env.make()
    robot.connect()
    robot.send_action({"x.vel": 0.1})
    env.client.connected = False
    assert robot.is_connected  # Cleanup is still owed.
    with pytest.raises(DeviceNotConnectedError):
        robot.get_observation()
    with pytest.raises(DeviceNotConnectedError):
        robot.send_action({})
    robot.disconnect()
    robot.disconnect()
    env.client.close.assert_called_once()
    env.client.damp.assert_not_called()
    env.client.stand.assert_not_called()
    assert not robot.is_connected


@pytest.mark.parametrize("failure", ["sdk", "body", "state", "camera"])
def test_connect_failure_closes_sdk_and_connected_cameras(setup_robot, failure):
    env = setup_robot
    good = Mock(is_connected=False)
    good.connect.side_effect = lambda: setattr(good, "is_connected", True)
    good.disconnect.side_effect = lambda: setattr(good, "is_connected", False)
    bad = Mock(is_connected=False)
    env.cameras.update(first=good, second=bad)
    if failure == "sdk":
        env.client.connect.side_effect = RuntimeError("connect failed")
    elif failure == "body":
        env.client.info.joint_names = ("other",)
    elif failure == "state":
        env.state.gyro = None
    else:
        bad.connect.side_effect = RuntimeError("camera failed")
    robot = env.make()
    with pytest.raises((RuntimeError, ValueError)):
        robot.connect()
    env.client.close.assert_called_once()
    if failure == "camera":
        good.disconnect.assert_called_once()
    assert not robot.is_connected


def test_cleanup_continues_after_camera_failure_and_can_be_retried(setup_robot):
    env = setup_robot
    first, second = Mock(is_connected=True), Mock(is_connected=True)
    robot = env.make()
    robot.connect()
    env.cameras.update(first=first, second=second)
    first.disconnect.side_effect = RuntimeError("disconnect failed")
    second.disconnect.side_effect = lambda: setattr(second, "is_connected", False)
    with pytest.raises(RuntimeError, match="disconnect failed"):
        robot.disconnect()
    env.client.close.assert_called_once()
    second.disconnect.assert_called_once()
    assert robot.is_connected
    first.disconnect.side_effect = lambda: setattr(first, "is_connected", False)
    robot.disconnect()
    assert not robot.is_connected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"host": ""},
        {"state_port": 0},
        {"command_port": 65536},
        {"version_port": 1.5},
        {"command_timeout_s": 0},
        {"connect_timeout_s": -1},
        {"max_state_age_s": float("nan")},
        {"state_read_timeout_s": 0},
        {"state_read_timeout_s": float("inf")},
        {"max_linear_velocity": -1},
        {"max_lateral_velocity": 0.5},
        {"max_angular_velocity": 90},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        AsimovConfig(**{"host": "192.0.2.10", **kwargs})


@pytest.mark.dataset
@pytest.mark.hardware
@pytest.mark.parametrize("input_type", ["keyboard", "gamepad"])
def test_record_onboard_video_and_actions(
    setup_robot: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, input_type: str
) -> None:
    pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")
    pytest.importorskip("deepdiff")
    av = pytest.importorskip("av")
    from lerobot.scripts import lerobot_record

    env = setup_robot
    # Keep camera creation, configuration parsing, input mapping, recording, and encoding real.
    monkeypatch.setattr(module, "make_cameras_from_configs", make_cameras_from_configs)
    pixels = np.full((48, 64, 3), [200, 50, 10], dtype=np.uint8)
    frame = SimpleNamespace(encoding="rgb8", width=64, height=48, age_s=0.01, to_numpy=lambda: pixels)
    env.client.camera.photo.return_value = frame
    env.client.camera.latest.return_value = frame
    env.sdk.ConnectionConfig.from_environment.return_value = profile()
    monkeypatch.setattr(
        lerobot_record,
        "init_keyboard_listener",
        lambda **kwargs: (None, {"exit_early": False, "stop_recording": False, "rerecord_episode": False}),
    )
    if input_type == "keyboard":
        monkeypatch.setattr("lerobot.teleoperators.keyboard.teleop_keyboard.require_package", Mock())
        monkeypatch.setattr(KeyboardTeleop, "is_connected", property(lambda self: self.listener is not None))

        def connect_keyboard(self: KeyboardTeleop, calibrate: bool = True) -> None:
            self.listener = Mock()
            self.event_queue.put(("a", True))
            self.event_queue.put(("z", True))

        monkeypatch.setattr(KeyboardTeleop, "connect", connect_keyboard)
        input_args = ["--teleop.mapping.linear_speeds=[0.3]", "--teleop.mapping.angular_speeds=[30]"]
    else:
        backend = Mock(running=True)
        backend.get_deltas.return_value = (0.0, 1.0, 1.0)
        monkeypatch.setattr(
            "lerobot.teleoperators.gamepad.gamepad_utils.GamepadController", lambda **kwargs: backend
        )
        input_args = [
            "--teleop.base.use_gripper=false",
            "--teleop.mapping.linear_speed=0.3",
            "--teleop.mapping.angular_speed=30",
        ]
    cfg = draccus.parse(
        lerobot_record.RecordConfig,
        args=[
            "--robot.type=asimov",
            "--robot.host=192.0.2.10",
            f"--robot.calibration_dir={tmp_path}",
            "--robot.sdk_robot=test_robot",
            "--robot.cameras={front: {type: asimov, width: 32, height: 24, fps: 30}}",
            "--teleop.type=composite",
            f"--teleop.base.type={input_type}",
            f"--teleop.base.calibration_dir={tmp_path}",
            f"--teleop.mapping.type={input_type}",
            *input_args,
            "--dataset.repo_id=test/asimov",
            f"--dataset.root={tmp_path / 'recording'}",
            "--dataset.single_task=Walk and turn",
            "--dataset.num_episodes=1",
            "--dataset.episode_time_s=0.2",
            "--dataset.reset_time_s=0",
            "--dataset.push_to_hub=false",
            "--dataset.rgb_encoder.vcodec=h264",
            "--play_sounds=false",
        ],
    )
    dataset = lerobot_record.record(cfg)
    assert dataset.num_episodes == 1
    assert dataset.num_frames > 0
    assert dataset.features["action"]["names"] == list(BASE_ACTIONS)
    for action in dataset.hf_dataset["action"]:
        # Both inputs request 0.3 m/s sideways; the SDK limit is 0.2 m/s.
        np.testing.assert_allclose(action, [0.0, 0.2, 30.0])
    assert dataset.features["observation.images.front"]["dtype"] == "video"
    videos = list(dataset.root.glob("videos/**/*.mp4"))
    assert len(videos) == 1
    with av.open(str(videos[0])) as container:
        decoded = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    assert len(decoded) == dataset.num_frames
    assert decoded[0].shape == (24, 32, 3)
    np.testing.assert_allclose(decoded[0].mean(axis=(0, 1)), [200, 50, 10], atol=5)
    env.client.close.assert_called_once()
    env.client.stand.assert_not_called()
    env.client.damp.assert_not_called()


@pytest.mark.parametrize(
    "sdk_robot,saved",
    [(None, profile()), ("other", profile(host="192.0.2.99")), ("other", profile(host=None))],
)
def test_onboard_video_requires_profile_for_the_same_robot(setup_robot, sdk_robot, saved):
    env = setup_robot
    camera_config = AsimovCameraConfig(width=4, height=2)
    env.cameras["front"] = AsimovCamera(camera_config)
    env.sdk.ConnectionConfig.from_environment.return_value = saved
    robot = env.make(sdk_robot=sdk_robot, cameras={"front": camera_config})
    with pytest.raises(ValueError, match="sdk_robot|same robot"):
        robot.connect()
    env.sdk.Robot.assert_not_called()
    assert not robot.is_connected


def test_missing_sdk_has_actionable_install_error(monkeypatch, tmp_path):
    from lerobot.utils import import_utils

    monkeypatch.setitem(import_utils._require_package_cache, "menlo", False)
    with pytest.raises(ImportError, match="asimov"):
        Asimov(AsimovConfig(host="192.0.2.10", calibration_dir=tmp_path))


# ── control_mode="joints" ────────────────────────────────────────────────────

ARM = ("R_Shoulder_Pitch", "R_Shoulder_Roll", "R_Shoulder_Yaw", "R_Elbow", "R_Wrist_Yaw")
# Fast lifecycle; a long keepalive keeps the watchdog out of call counts unless a test wants it.
JOINTS = {"control_mode": "joints", "take_over_s": 0.01, "release_s": 0.01, "keepalive_s": 0.9}


@pytest.fixture
def joint_robot(setup_robot, monkeypatch):
    monkeypatch.setattr(module, "_CONFIRM_BALANCE_S", 0.0)
    return setup_robot


def measured(env):
    return [joint.pos for joint in env.state.joints]


def test_joint_mode_features(joint_robot):
    robot = joint_robot.make(**JOINTS, controlled_joints=["R_Elbow", "Neck_Pitch"])
    assert set(robot.action_features) == {"R_Elbow.pos", "Neck_Pitch.pos"}
    assert len(robot.observation_features) == 37  # Same observation in both modes.
    assert robot.supports_command_hold
    assert not joint_robot.make().supports_command_hold


def test_first_action_takes_over_then_sends_clipped_targets(joint_robot):
    env = joint_robot
    robot = env.make(**JOINTS)
    robot.connect()
    env.client.set_joints.assert_not_called()  # Connection stays observational.
    elbow = JOINT_INDEX["R_Elbow"]
    start = module._clip_ankles(measured(env))
    sent = robot.send_action({"R_Elbow.pos": start[elbow] + 1.0, "R_Wrist_Yaw.pos": start[elbow + 1] - 0.05})
    env.client.set_joints.assert_called_once_with(start, duration=0.01, wait=False)
    target = env.client.trajectory.call_args.args[0]
    assert len(target) == len(ASIMOV_JOINTS)
    assert target[elbow] == pytest.approx(start[elbow] + 0.1)  # max_joint_step
    assert target[elbow + 1] == pytest.approx(start[elbow + 1] - 0.05)
    # Omitted joints keep their target; legs hold the measured pose with ankles clipped.
    assert target[:12] == start[:12] and start[10:12] != measured(env)[10:12]
    assert sent == {f"{name}.pos": target[JOINT_INDEX[name]] for name in ARM}
    env.client.set_velocity.assert_not_called()

    robot.send_action({"R_Elbow.pos": start[elbow] + 1.0})
    assert env.client.trajectory.call_args.args[0][elbow] == pytest.approx(start[elbow] + 0.2)
    env.client.set_joints.assert_called_once()  # Taken over once.


def test_joint_limits_and_gains(joint_robot):
    env = joint_robot
    robot = env.make(
        **JOINTS, joint_gains="menlo_amp", max_joint_step=10.0, joint_limits={"R_Elbow": [-0.5, 0.1]}
    )
    robot.connect()
    sent = robot.send_action({"R_Elbow.pos": 2.0})
    assert sent["R_Elbow.pos"] == 0.1
    kwargs = env.client.trajectory.call_args.kwargs
    assert kwargs["kp"] == MENLO_AMP_KP and len(kwargs["kd"]) == len(ASIMOV_JOINTS)
    assert env.client.set_joints.call_args.kwargs["kp"] == MENLO_AMP_KP


def test_leg_stance_mirrors_legs_and_keeps_ankle_roll(joint_robot):
    env = joint_robot
    robot = env.make(**JOINTS, leg_stance=[-0.5, 0.55, -0.21])
    robot.connect()
    robot.send_action({})
    pose = env.client.set_joints.call_args.args[0]
    assert pose[JOINT_INDEX["L_Hip_Pitch"]] == -0.5 and pose[JOINT_INDEX["R_Hip_Pitch"]] == 0.5
    assert pose[JOINT_INDEX["L_Knee"]] == 0.55 and pose[JOINT_INDEX["R_Knee"]] == -0.55
    for (a, b), pitch in zip(module._ANKLES, (-0.21, 0.21), strict=True):
        assert (pose[a] - pose[b]) / (2 * module._ANKLE_K_PITCH) == pytest.approx(pitch)
    left_roll = -(measured(env)[4] + measured(env)[5]) / (2 * module._ANKLE_K_ROLL)
    assert -(pose[4] + pose[5]) / (2 * module._ANKLE_K_ROLL) == pytest.approx(left_roll)
    assert pose[12:] == pytest.approx(measured(env)[12:])


@pytest.mark.parametrize("mode,faulted", [(0, False), (5, True), (2, True), (-1, False)])
def test_take_over_requires_stand_or_move_without_faults(joint_robot, mode, faulted):
    env = joint_robot
    robot = env.make(**JOINTS)
    robot.connect()
    env.state.mode, env.state.faulted = mode, faulted
    with pytest.raises(RuntimeError, match="STAND or MOVE"):
        robot.send_action({"R_Elbow.pos": 0.0})
    env.client.set_joints.assert_not_called()
    env.client.trajectory.assert_not_called()


def test_invalid_joint_actions_never_reach_sdk(joint_robot):
    env = joint_robot
    robot = env.make(**JOINTS)
    robot.connect()
    for action in ({"R_Elbow.pos": float("nan")}, {"L_Knee.pos": 0.0}, {"x.vel": 0.1}):
        with pytest.raises(ValueError):
            robot.send_action(action)
    env.client.set_joints.assert_not_called()


def test_disconnect_glides_back_then_stands_and_balances(joint_robot):
    env = joint_robot
    robot = env.make(**JOINTS, max_joint_step=10.0)
    robot.connect()
    home = module._clip_ankles(measured(env))
    robot.send_action({"R_Elbow.pos": 1.5})
    env.client.reset_mock()
    robot.disconnect()
    names = [call[0] for call in env.client.method_calls if call[0] != "get_state"]
    assert names == ["set_joints", "stand", "balance", "close"]
    assert env.client.set_joints.call_args.args[0] == pytest.approx(home)
    env.client.damp.assert_not_called()
    robot.disconnect()  # Idempotent: no second handover.
    assert env.client.stand.call_count == 1


def test_balance_is_retried_when_robot_does_not_report_move(joint_robot):
    env = joint_robot
    robot = env.make(**JOINTS)
    robot.connect()
    robot.send_action({})
    env.client.balance.side_effect = lambda **kw: setattr(env.state, "mode", 1)
    robot.disconnect()
    assert env.client.stand.call_count == env.client.balance.call_count == 2


@pytest.mark.parametrize("mode,faulted", [(0, False), (5, True)])
def test_operator_takeover_ends_joint_control_without_rearming(joint_robot, mode, faulted):
    env = joint_robot
    robot = env.make(**JOINTS)
    robot.connect()
    robot.send_action({})
    calls = env.client.trajectory.call_count
    env.state.mode, env.state.faulted = mode, faulted
    with pytest.raises(RuntimeError, match="took over"):
        robot.send_action({"R_Elbow.pos": 0.0})
    with pytest.raises(RuntimeError, match="Reconnect"):
        robot.send_action({"R_Elbow.pos": 0.0})
    robot.disconnect()
    assert env.client.trajectory.call_count == calls
    env.client.stand.assert_not_called()
    env.client.balance.assert_not_called()
    env.client.damp.assert_not_called()


def test_handover_skipped_when_robot_damped_before_disconnect(joint_robot):
    env = joint_robot
    robot = env.make(**JOINTS)
    robot.connect()
    robot.send_action({})
    env.state.mode = 0
    robot.disconnect()
    env.client.stand.assert_not_called()
    env.client.balance.assert_not_called()
    env.client.close.assert_called_once()


def wait_for(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_watchdog_keeps_targets_alive_while_caller_pauses(joint_robot):
    env = joint_robot
    robot = env.make(**{**JOINTS, "keepalive_s": 0.05})
    robot.connect()
    robot.send_action({"R_Elbow.pos": 0.1})
    target = env.client.trajectory.call_args.args[0]
    assert wait_for(lambda: env.client.trajectory.call_count >= 3)
    assert all(call.args[0] == target for call in env.client.trajectory.call_args_list)


def test_watchdog_hands_back_on_tilt(joint_robot):
    env = joint_robot
    robot = env.make(**JOINTS)
    robot.connect()
    robot.send_action({})
    env.state.gravity = (0.0, -0.5, -0.866)  # 30 deg
    assert wait_for(lambda: env.client.balance.called)
    env.client.stand.assert_called_once()
    with pytest.raises(RuntimeError, match="tilt"):
        robot.send_action({"R_Elbow.pos": 0.0})
    robot.disconnect()
    env.client.stand.assert_called_once()  # Not handed back twice.


def test_disconnect_waits_for_a_watchdog_handover(joint_robot):
    env = joint_robot
    robot = env.make(**JOINTS)
    robot.connect()
    robot.send_action({})
    standing = threading.Event()

    def slow_stand(**kwargs):
        standing.set()
        time.sleep(0.2)

    env.client.stand.side_effect = slow_stand
    env.state.gravity = (0.0, -0.5, -0.866)
    assert standing.wait(2.0)
    robot.disconnect()
    names = [call[0] for call in env.client.method_calls if call[0] in ("balance", "close")]
    assert names == ["balance", "close"]  # The link stayed open for the handover.


def test_hold_resends_targets(joint_robot):
    env = joint_robot
    robot = env.make(**JOINTS)
    robot.connect()
    robot.hold()
    env.client.trajectory.assert_not_called()  # Nothing owned yet.
    robot.send_action({"R_Elbow.pos": 0.0})
    target = env.client.trajectory.call_args.args[0]
    robot.hold()
    assert env.client.trajectory.call_args.args[0] == target


def test_velocity_stop_only_ends_commands_from_current_connection(setup_robot: SimpleNamespace) -> None:
    robot = setup_robot.make()
    robot.connect()
    robot.send_action({"x.vel": 0.1})
    robot.stop()
    setup_robot.client.balance.assert_called_once_with(wait=False, timeout=0.0)
    robot.send_action({"x.vel": 0.1})
    robot.disconnect()
    setup_robot.client.reset_mock()
    robot.connect()
    robot.stop()
    setup_robot.client.balance.assert_not_called()


def test_stop_in_joint_mode_hands_back(joint_robot):
    env = joint_robot
    robot = env.make(**JOINTS)
    robot.connect()
    robot.stop()
    env.client.stand.assert_not_called()  # Nothing owned yet.
    robot.send_action({})
    robot.stop()
    env.client.stand.assert_called_once_with(timeout=5.0)
    env.client.balance.assert_called_once_with(timeout=5.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"control_mode": "walk"},
        {"controlled_joints": []},
        {"controlled_joints": ["R_Elbow", "R_Elbow"]},
        {"controlled_joints": ["L_Knee"]},
        {"joint_gains": "stiff"},
        {"leg_stance": [-0.5, 0.55]},
        {"leg_stance": [-0.5, 0.55, float("nan")]},
        {"joint_limits": {"Neck_Yaw": [-0.1, 0.1]}},
        {"joint_limits": {"R_Elbow": [0.1, -0.1]}},
        {"max_joint_step": 0},
        {"keepalive_s": 1.5},
        {"max_tilt_deg": 60},
        {"take_over_s": float("inf")},
    ],
)
def test_invalid_joint_config(kwargs):
    with pytest.raises(ValueError):
        AsimovConfig(**{"host": "192.0.2.10", **kwargs})


def test_joint_cli_config_roundtrip():
    @dataclass
    class Config:
        robot: RobotConfig

    config = draccus.parse(
        Config,
        args=[
            "--robot.type=asimov",
            "--robot.host=192.0.2.10",
            "--robot.control_mode=joints",
            "--robot.controlled_joints=[R_Elbow,Neck_Pitch]",
            "--robot.leg_stance=[-0.5,0.55,-0.21]",
            "--robot.joint_gains=menlo_amp",
        ],
    )
    assert config.robot.controlled_joints == ["R_Elbow", "Neck_Pitch"]
    assert config.robot.leg_stance == [-0.5, 0.55, -0.21]
    assert draccus.decode(Config, draccus.encode(config)) == config
