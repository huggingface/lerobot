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

"""MicroDuck JSON-RPC transport tests against a local robotd stand-in."""

import asyncio
import json
import queue
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import draccus
import pytest

from lerobot.robots import RobotConfig, make_robot_from_config
from lerobot.robots.microduck import MicroDuck, MicroDuckConfig
from lerobot.robots.microduck.microduck import JOINT_NAMES
from lerobot.robots.microduck.network_server import RobotdBridge, server_context

pytestmark = pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="robotd uses Unix sockets")


@pytest.fixture
def daemon(tmp_path):
    socket_dir = TemporaryDirectory(prefix="md-", dir="/tmp")
    path = socket_dir.name + "/robotd.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(path)
    listener.listen()
    listener.settimeout(0.1)
    stopped = threading.Event()
    streaming = threading.Event()
    streaming.set()
    calls = queue.Queue()
    settings = {"version": 68, "names": list(JOINT_NAMES), "refuse": False}
    state = {
        "t": 0,
        "joints": [0.1] * 15,
        "move": {"applied": [0.02, 0, 0.5]},
        "safety": {"fallen": False, "limp": False},
        "policy": "walk",
    }

    def serve():
        while not stopped.is_set():
            try:
                connection, _ = listener.accept()
            except TimeoutError:
                continue
            with connection:
                connection.settimeout(0.01)
                buffer = b""
                subscribed = False
                while not stopped.is_set():
                    try:
                        try:
                            data = connection.recv(65536)
                            if not data:
                                break
                            buffer += data
                        except TimeoutError:
                            pass
                        while b"\n" in buffer:
                            line, buffer = buffer.split(b"\n", 1)
                            message = json.loads(line)
                            calls.put(message)
                            method = message["method"]
                            result = {"accepted": True}
                            if method == "hello":
                                result = {"api_version": settings["version"]}
                            elif method == "robot.model":
                                result = {"joint_names": settings["names"]}
                            elif method == "robot.subscribe":
                                result = {"accepted": not settings["refuse"], "reason": "test refusal"}
                                subscribed = not settings["refuse"]
                            if "id" in message:
                                response = (
                                    json.dumps(
                                        {"jsonrpc": "2.0", "id": message["id"], "result": result}
                                    ).encode()
                                    + b"\n"
                                )
                                # Exercise a reply split across transport writes.
                                connection.sendall(response[:7])
                                connection.sendall(response[7:])
                        if subscribed and streaming.is_set():
                            state["t"] += 0.02
                            connection.sendall(
                                (
                                    json.dumps({"jsonrpc": "2.0", "method": "robot.state", "params": state})
                                    + "\n"
                                ).encode()
                            )
                    except (BrokenPipeError, ConnectionResetError):
                        break
        listener.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    yield path, state, streaming, calls, settings
    stopped.set()
    thread.join(timeout=2)
    assert not thread.is_alive()
    socket_dir.cleanup()


def robot_for(daemon, tmp_path):
    return MicroDuck(
        MicroDuckConfig(
            socket_path=daemon[0], calibration_dir=tmp_path, connect_timeout_s=0.5, max_state_age_s=0.05
        )
    )


def next_move(daemon):
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        message = daemon[3].get(timeout=1)
        if message["method"] == "robot.move":
            return message
    raise AssertionError("No robot.move received")


def test_handshake_observations_units_and_final_zero(daemon, tmp_path):
    robot = robot_for(daemon, tmp_path)
    robot.connect()
    assert daemon[3].qsize() == 3  # hello/model/subscribe only, no enable or init.
    observation = robot.get_observation()
    assert set(observation) == set(robot.observation_features)
    assert observation["theta.vel"] == pytest.approx(28.6478898)
    sent = robot.send_action({"x.vel": 100, "theta.vel": 90})
    assert sent == {"x.vel": 0.15, "y.vel": 0, "theta.vel": 30}
    message = next_move(daemon)
    assert "id" not in message
    assert message["params"] == pytest.approx({"vx": 0.15, "vy": 0, "vyaw": 0.5235987756})
    robot.disconnect()
    assert next_move(daemon)["params"] == {"vx": 0, "vy": 0, "vyaw": 0}
    assert not robot.is_connected
    robot.disconnect()


@pytest.mark.parametrize(
    "setting,value,match", [("version", 5, "API"), ("names", ["wrong"], "joint"), ("refuse", True, "refused")]
)
def test_handshake_failures_cleanup(daemon, tmp_path, setting, value, match):
    daemon[4][setting] = value
    robot = robot_for(daemon, tmp_path)
    with pytest.raises((ValueError, RuntimeError), match=match):
        robot.connect()
    assert not robot.is_connected


def test_invalid_actions_and_fallen_state(daemon, tmp_path):
    robot = robot_for(daemon, tmp_path)
    with robot:
        for action in ({"delta_x": 1}, {"x.vel": float("inf")}):
            with pytest.raises(ValueError):
                robot.send_action(action)
        daemon[1]["safety"]["fallen"] = True
        while not robot.get_observation()["fallen"]:
            pass
        with pytest.raises(RuntimeError, match="not ready"):
            robot.send_action({"x.vel": 0.1})
        assert robot.send_action({}) == {"x.vel": 0, "y.vel": 0, "theta.vel": 0}


def test_competing_controller_warns_only_during_motion(daemon, tmp_path, caplog):
    daemon[1]["move"]["source"] = "padd"
    with robot_for(daemon, tmp_path) as robot:
        robot.get_observation()
        assert "overwriting" not in caplog.text
        robot.send_action({"x.vel": 0.05})
        robot.get_observation()
        robot.get_observation()
        assert caplog.text.count("Another controller may be overwriting commands") == 1
        assert "padd" in caplog.text
        assert "Leave robotd running" in caplog.text


def test_stale_or_repeated_state_is_not_refreshed(daemon, tmp_path):
    robot = robot_for(daemon, tmp_path)
    with robot:
        stamp = robot._state_at
        robot._accept_state(dict(robot._state))
        assert robot._state_at == stamp
        daemon[2].clear()
        with suppress(TimeoutError):
            robot.get_observation()
        time.sleep(0.06)
        with pytest.raises(TimeoutError):
            robot.send_action({"x.vel": 0.1})


def test_malformed_telemetry_rejected(daemon, tmp_path):
    daemon[1]["joints"] = [0] * 14
    robot = robot_for(daemon, tmp_path)
    with pytest.raises(ValueError, match="shape"):
        robot.connect()
    assert not robot.is_connected


def test_factory(tmp_path):
    @dataclass
    class Config:
        robot: RobotConfig

    parsed = draccus.parse(Config, args=["--robot.type=microduck", f"--robot.calibration_dir={tmp_path}"])
    assert isinstance(make_robot_from_config(parsed.robot), MicroDuck)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"socket_path": ""},
        {"state_hz": 0},
        {"max_state_age_s": 0},
        {"max_linear_velocity": -1},
        {"max_angular_velocity": float("nan")},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        MicroDuckConfig(**kwargs)


@pytest.fixture(scope="module")
def certificates(tmp_path_factory):
    if shutil.which("openssl") is None:
        pytest.skip("TLS integration tests require openssl")
    output = tmp_path_factory.mktemp("certificates") / "bundle"
    script = Path(__file__).resolve().parents[2] / "examples/microduck/create_network_certificates.py"
    subprocess.run(
        [sys.executable, str(script), "--output", str(output), "--server-name", "duck-test"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return output


@pytest.fixture
def network(daemon, certificates):
    ready = queue.Queue()

    async def serve():
        loop = asyncio.get_running_loop()
        stopped = asyncio.Event()
        bridge = RobotdBridge(daemon[0])
        server = await asyncio.start_server(
            bridge.handle,
            "127.0.0.1",
            0,
            ssl=server_context(
                str(certificates / "server/ca.crt"),
                str(certificates / "server/server.crt"),
                str(certificates / "server/server.key"),
            ),
        )
        ready.put((server.sockets[0].getsockname()[1], loop, stopped))
        await stopped.wait()
        server.close()
        await server.wait_closed()
        tasks = asyncio.all_tasks() - {asyncio.current_task()}
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    thread = threading.Thread(target=lambda: asyncio.run(serve()), daemon=True)
    thread.start()
    port, loop, stopped = ready.get(timeout=5)
    yield port
    loop.call_soon_threadsafe(stopped.set)
    thread.join(timeout=5)
    assert not thread.is_alive()


def network_config(port, certificates, tmp_path, **kwargs):
    return MicroDuckConfig(
        host="127.0.0.1",
        port=port,
        tls_ca_file=str(certificates / "client/ca.crt"),
        tls_cert_file=str(certificates / "client/client.crt"),
        tls_key_file=str(certificates / "client/client.key"),
        tls_server_name="duck-test",
        calibration_dir=tmp_path,
        connect_timeout_s=1,
        max_state_age_s=0.2,
        **kwargs,
    )


def test_network_handshake_motion_and_abrupt_loss(network, certificates, daemon, tmp_path):
    robot = MicroDuck(network_config(network, certificates, tmp_path))
    robot.connect()
    assert set(robot.get_observation()) == set(robot.observation_features)
    robot.send_action({"x.vel": 0.05})
    assert next_move(daemon)["params"]["vx"] == 0.05
    # Simulate a disappearing controller without the adapter's normal final stop.
    robot._socket.close()
    robot._socket = None
    assert next_move(daemon)["params"] == {"vx": 0, "vy": 0, "vyaw": 0}


def test_network_wrong_server_identity_rejected(network, certificates, daemon, tmp_path):
    config = network_config(network, certificates, tmp_path)
    config.tls_server_name = "wrong-duck"
    robot = MicroDuck(config)
    with pytest.raises(ssl.SSLCertVerificationError):
        robot.connect()
    assert not robot.is_connected
    assert daemon[3].empty()


def test_network_requires_client_certificate(network, certificates, daemon):
    context = ssl.create_default_context(cafile=str(certificates / "client/ca.crt"))
    with (
        socket.create_connection(("127.0.0.1", network), timeout=1) as connection,
        pytest.raises((ssl.SSLError, ConnectionError)),
        context.wrap_socket(connection, server_hostname="duck-test") as client,
    ):
        client.sendall(b'{"jsonrpc":"2.0","method":"hello","params":{}}\n')
        if not client.recv(4096):
            raise ConnectionError("TLS peer rejected client without a certificate")
    assert daemon[3].empty()


def test_network_rejects_other_robot_methods(network, certificates, daemon, tmp_path):
    robot = MicroDuck(network_config(network, certificates, tmp_path))
    robot.connect()
    robot._send({"jsonrpc": "2.0", "method": "robot.enable", "params": {"on": True}})
    with pytest.raises(ConnectionError):
        for _ in range(10):
            robot.get_observation()
    robot.disconnect()
    assert all(message["method"] != "robot.enable" for message in list(daemon[3].queue))


def test_network_read_only_disconnect_sends_no_motion(network, certificates, daemon, tmp_path):
    with MicroDuck(network_config(network, certificates, tmp_path)) as robot:
        robot.get_observation()
    # Wait for bridge teardown to finish processing the EOF.
    time.sleep(0.1)
    assert [message["method"] for message in list(daemon[3].queue)] == [
        "hello",
        "robot.model",
        "robot.subscribe",
    ]


def test_network_second_controller_refused(network, certificates, tmp_path):
    with MicroDuck(network_config(network, certificates, tmp_path)) as first:
        second = MicroDuck(network_config(network, certificates, tmp_path))
        with pytest.raises((ConnectionError, ssl.SSLError)):
            second.connect()
        assert not second.is_connected
        first.get_observation()


@pytest.mark.parametrize("kwargs", [{"host": "duck"}, {"tls_ca_file": "ca.crt"}, {"port": 0}])
def test_network_config_requires_complete_tls(kwargs):
    with pytest.raises(ValueError):
        MicroDuckConfig(**kwargs)
