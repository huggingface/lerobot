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

"""Native Sourccey wire compatibility and partial-action behavior."""

import queue
import threading
import time
from contextlib import suppress
from dataclasses import dataclass

import draccus
import pytest

pytest.importorskip("zmq")
pytest.importorskip("google.protobuf")
import zmq

from lerobot.robots import RobotConfig, make_robot_from_config
from lerobot.robots.sourccey import SourcceyClient, SourcceyClientConfig
from lerobot.robots.sourccey.sourccey_client import BASE_AXES, JOINTS, POSITION_KEYS
from lerobot.transport import sourccey_pb2 as wire


@pytest.fixture
def host():
    ready = queue.Queue()
    commands = queue.Queue()
    stopped = threading.Event()
    streaming = threading.Event()
    streaming.set()
    state = wire.SourcceyRobotState(protocol_version=1)
    for side in ("left", "right"):
        for joint in JOINTS:
            setattr(getattr(state, f"{side}_arm_joints"), joint, 20)
    state.base_position.z_pos = 10
    state.base_velocity.x_vel = 0

    def serve():
        context = zmq.Context()
        incoming = context.socket(zmq.PULL)
        outgoing = context.socket(zmq.PUSH)
        incoming.linger = outgoing.linger = 0
        outgoing.sndhwm = 1
        command_port = incoming.bind_to_random_port("tcp://127.0.0.1")
        state_port = outgoing.bind_to_random_port("tcp://127.0.0.1")
        ready.put((command_port, state_port))
        try:
            while not stopped.wait(0.005):
                if streaming.is_set():
                    with suppress(zmq.Again):
                        outgoing.send(state.SerializeToString(), zmq.NOBLOCK)
                if incoming.poll(0):
                    message = wire.SourcceyRobotAction()
                    message.ParseFromString(incoming.recv())
                    commands.put(message)
        finally:
            incoming.close()
            outgoing.close()
            context.term()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    ports = ready.get(timeout=5)
    yield ports, state, streaming, commands
    stopped.set()
    thread.join(timeout=2)
    assert not thread.is_alive()


def make_robot(host, tmp_path, **kwargs):
    ports, *_ = host
    return SourcceyClient(
        SourcceyClientConfig(
            remote_ip="127.0.0.1",
            port_zmq_cmd=ports[0],
            port_zmq_observations=ports[1],
            calibration_dir=tmp_path,
            connect_timeout_s=0.5,
            max_state_age_s=0.05,
            **kwargs,
        )
    )


def test_real_zmq_base_patch_and_disconnect_stop(host, tmp_path):
    robot = make_robot(host, tmp_path)
    robot.connect()
    assert host[3].empty()  # Connecting sends no action.
    obs = robot.get_observation()
    assert set(obs) == set(robot.observation_features)
    sent = robot.send_action({"x.vel": 1, "theta.vel": -0.1})
    assert sent == {"x.vel": 0.2, "y.vel": 0, "theta.vel": -0.1}
    message = host[3].get(timeout=1)
    assert message.protocol_version == 1
    assert set(message.update_fields) == set(BASE_AXES)
    assert not message.HasField("left_arm_target_joints")
    assert not message.HasField("right_arm_target_joints")
    assert not message.HasField("base_target_position")
    assert message.base_target_velocity.x_vel == pytest.approx(0.2)
    robot.disconnect()
    stop = host[3].get(timeout=1)
    assert set(stop.update_fields) == set(BASE_AXES)
    assert stop.base_target_velocity.x_vel == 0
    assert not robot.is_connected
    robot.disconnect()


def test_whole_body_updates_only_requested_joints_and_lift(host, tmp_path):
    robot = make_robot(host, tmp_path, whole_body=True)
    with robot:
        assert set(robot.action_features) == {*BASE_AXES, *POSITION_KEYS}
        sent = robot.send_action({"left_shoulder_lift.pos": 99, "z.pos": 0})
        message = host[3].get(timeout=1)
        assert set(message.update_fields) == {*BASE_AXES, "left_shoulder_lift.pos", "z.pos"}
        assert message.left_arm_target_joints.shoulder_lift == 25
        assert message.base_target_position.z_pos == 5
        assert not message.HasField("right_arm_target_joints")
        assert set(sent) == set(robot.action_features)
        assert sent["right_gripper.pos"] == 20


def test_old_protocol_fails_closed_and_cleans_up(host, tmp_path):
    host[1].protocol_version = 0
    robot = make_robot(host, tmp_path)
    with pytest.raises(ValueError, match="protocol-v1"):
        robot.connect()
    assert not robot.is_connected
    assert host[3].empty()


def test_missing_and_nonfinite_state_rejected(host, tmp_path):
    robot = make_robot(host, tmp_path)
    host[1].ClearField("base_velocity")
    with pytest.raises(ValueError, match="missing"):
        robot.connect()
    host[1].base_velocity.x_vel = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        robot.connect()
    assert not robot.is_connected


def test_stale_observations_and_invalid_commands_do_not_move(host, tmp_path):
    robot = make_robot(host, tmp_path)
    with robot:
        for action in ({"delta_x": 1}, {"x.vel": float("nan")}, {"left_gripper.pos": 50}):
            with pytest.raises(ValueError):
                robot.send_action(action)
        assert host[3].empty()
        host[2].clear()
        time.sleep(0.06)
        # Consume any final queued frame before checking a silent host.
        with suppress(TimeoutError):
            robot.get_observation()
        time.sleep(0.06)
        with pytest.raises(TimeoutError):
            robot.send_action({"x.vel": 0.1})
        assert host[3].empty()


def test_factory_and_configuration(tmp_path):
    @dataclass
    class Config:
        robot: RobotConfig

    parsed = draccus.parse(
        Config,
        args=[
            "--robot.type=sourccey_client",
            "--robot.remote_ip=localhost",
            f"--robot.calibration_dir={tmp_path}",
        ],
    )
    assert isinstance(make_robot_from_config(parsed.robot), SourcceyClient)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"remote_ip": " "},
        {"port_zmq_cmd": 0},
        {"max_state_age_s": 0},
        {"max_linear_velocity": 2},
        {"max_angular_velocity": float("nan")},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        SourcceyClientConfig(**{"remote_ip": "localhost", **kwargs})
