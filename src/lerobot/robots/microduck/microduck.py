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

"""MicroDuck locomotion over robotd's newline-delimited JSON-RPC socket."""

import json
import logging
import select
import socket
import ssl
import time
from math import degrees, isfinite, radians
from typing import Any

from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from ..base_velocity import BASE_AXES, bounded_base_action
from ..robot import Robot
from .config_microduck import MicroDuckConfig

logger = logging.getLogger(__name__)
JOINT_NAMES = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "mouth",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)
# v60 added the client name. The adapter uses robot.model, robot.subscribe and robot.move.
API_VERSION = 60
MAX_MESSAGE_BYTES = 1_048_576


class MicroDuck(Robot):
    """Send bounded locomotion intents; robotd retains balance and motor ownership."""

    config_class = MicroDuckConfig
    name = "microduck"
    record_sent_action = True

    def __init__(self, config: MicroDuckConfig) -> None:
        super().__init__(config)
        self.config = config
        self._socket: socket.socket | None = None
        self._buffer = bytearray()
        self._request_id = 0
        self._state: dict[str, Any] = {}
        self._observation: RobotObservation = {}
        self._state_at = 0.0
        self._state_tick = -1.0
        self._command_sent = False
        self._motion_requested = False
        self._warned_sources: set[str] = set()

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(BASE_AXES, float)

    @property
    def observation_features(self) -> dict[str, type]:
        return dict.fromkeys(
            (*(f"{joint}.pos" for joint in JOINT_NAMES), *BASE_AXES, "fallen", "limp"), float
        )

    @property
    def is_connected(self) -> bool:
        return self._socket is not None

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self._buffer.clear()
        self._state = {}
        self._observation = {}
        self._state_tick = -1.0
        self._state_at = 0.0
        self._motion_requested = False
        self._warned_sources.clear()
        try:
            if self.config.host is not None:
                context = ssl.create_default_context(cafile=self.config.tls_ca_file)
                context.minimum_version = ssl.TLSVersion.TLSv1_2
                assert self.config.tls_cert_file is not None and self.config.tls_key_file is not None
                context.load_cert_chain(self.config.tls_cert_file, self.config.tls_key_file)
                self._socket = socket.create_connection(
                    (self.config.host, self.config.port), timeout=self.config.connect_timeout_s
                )
                self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._socket = context.wrap_socket(
                    self._socket, server_hostname=self.config.tls_server_name or self.config.host
                )
            else:
                self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self._socket.settimeout(self.config.connect_timeout_s)
                self._socket.connect(self.config.socket_path)
            hello = self._call("hello", {"api_version": API_VERSION, "client": "lerobot"})
            if not isinstance(hello.get("api_version"), int) or hello["api_version"] < API_VERSION:
                raise ValueError("MicroDuck requires robotd API v60 or newer.")
            model = self._call("robot.model", {})
            if model.get("joint_names") != list(JOINT_NAMES):
                raise ValueError("Unexpected MicroDuck joint names/order.")
            self._call("robot.subscribe", {"hz": self.config.state_hz})
            self._wait_for_state(self.config.connect_timeout_s)
            self._socket.settimeout(self.config.max_state_age_s)
        except Exception:
            self.disconnect()
            raise

    def _send(self, message: dict[str, Any]) -> None:
        assert self._socket is not None
        self._socket.sendall((json.dumps(message, allow_nan=False) + "\n").encode())

    def _read_message(self, deadline: float) -> dict[str, Any]:
        assert self._socket is not None
        while b"\n" not in self._buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._readable(remaining):
                raise TimeoutError("MicroDuck robotd stopped responding.")
            data = self._socket.recv(65536)
            if not data:
                raise ConnectionError("MicroDuck robotd closed the connection.")
            self._buffer.extend(data)
            if len(self._buffer) > MAX_MESSAGE_BYTES:
                raise ValueError("MicroDuck response exceeded the message size limit.")
        line, _, tail = self._buffer.partition(b"\n")
        self._buffer = bytearray(tail)
        message = json.loads(line)
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            raise ValueError("Invalid MicroDuck JSON-RPC response.")
        if message.get("method") == "robot.state":
            self._accept_state(message["params"])
        return message

    def _readable(self, timeout: float) -> bool:
        assert self._socket is not None
        # TLS may already have decrypted data even when the underlying fd is not readable.
        if isinstance(self._socket, ssl.SSLSocket) and self._socket.pending():
            return True
        return bool(select.select([self._socket], [], [], timeout)[0])

    def _call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._request_id += 1
        request_id = self._request_id
        self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        deadline = time.monotonic() + self.config.connect_timeout_s
        while time.monotonic() < deadline:
            message = self._read_message(deadline)
            if message.get("id") != request_id:
                continue
            if "error" in message:
                raise RuntimeError(f"MicroDuck {method} failed: {message['error']}")
            result = message.get("result")
            if not isinstance(result, dict):
                raise ValueError(f"MicroDuck {method} returned an invalid result.")
            if result.get("accepted") is False:
                raise RuntimeError(f"MicroDuck {method} refused: {result.get('reason')}")
            return result
        raise TimeoutError(f"MicroDuck {method} timed out.")

    def _accept_state(self, state: dict[str, Any]) -> None:
        tick = float(state["t"])
        if not isfinite(tick) or tick < self._state_tick:
            raise ValueError("MicroDuck state clock changed; reconnect to robotd.")
        if tick == self._state_tick:
            return  # A repeated frame must not make stale state look fresh.
        joints = state["joints"]
        applied = state["move"]["applied"]
        if len(joints) != len(JOINT_NAMES) or len(applied) != 3:
            raise ValueError("MicroDuck telemetry has an unexpected shape.")
        obs = {f"{joint}.pos": float(value) for joint, value in zip(JOINT_NAMES, joints, strict=True)}
        obs.update(
            dict(zip(BASE_AXES, (float(applied[0]), float(applied[1]), degrees(applied[2])), strict=True))
        )
        for flag in ("fallen", "limp"):
            if not isinstance(state["safety"][flag], bool):
                raise ValueError(f"MicroDuck safety.{flag} must be boolean.")
            obs[flag] = float(state["safety"][flag])
        if any(not isfinite(value) for value in obs.values()):
            raise ValueError("MicroDuck telemetry contains non-finite values.")
        self._state = state
        self._observation = obs
        self._state_at = time.monotonic()
        self._state_tick = tick
        source = state["move"].get("source")
        if (
            self._motion_requested
            and isinstance(source, str)
            and source
            and source != "lerobot"
            and source not in self._warned_sources
        ):
            logger.warning(
                "MicroDuck telemetry reports movement source %r while LeRobot requests motion. "
                "Another controller may be overwriting commands; pause that input source "
                "before testing. Leave robotd running to maintain balance.",
                source,
            )
            self._warned_sources.add(source)

    def _wait_for_state(self, timeout: float) -> None:
        previous_tick = self._state_tick
        deadline = time.monotonic() + timeout
        while self._state_tick == previous_tick and time.monotonic() < deadline:
            self._read_message(deadline)
        if self._state_tick == previous_tick:
            raise TimeoutError("No new MicroDuck telemetry.")
        # Drain a bounded backlog, keeping the latest complete state.
        assert self._socket is not None
        for _ in range(100):
            if time.monotonic() >= deadline:
                break
            if b"\n" not in self._buffer and not self._readable(0):
                break
            self._read_message(deadline)

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        self._wait_for_state(self.config.max_state_age_s)
        return dict(self._observation)

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        unknown = action.keys() - self.action_features.keys()
        if unknown:
            raise ValueError(f"Unknown MicroDuck action keys: {sorted(unknown)}")
        sent = bounded_base_action(
            action,
            (
                self.config.max_linear_velocity,
                self.config.max_lateral_velocity,
                self.config.max_angular_velocity,
            ),
        )
        if time.monotonic() - self._state_at > self.config.max_state_age_s:
            self._wait_for_state(self.config.max_state_age_s)
        if any(sent.values()) and (
            self._observation["fallen"]
            or self._observation["limp"]
            or self._state.get("policy") not in {"walk", "stand"}
        ):
            raise RuntimeError(
                "MicroDuck is not ready to walk; prepare it using robotctl or its own controls."
            )
        self._send(
            {
                "jsonrpc": "2.0",
                "method": "robot.move",
                "params": {"vx": sent["x.vel"], "vy": sent["y.vel"], "vyaw": radians(sent["theta.vel"])},
            }
        )
        self._command_sent = True
        self._motion_requested = any(sent.values())
        # This is the bounded intent sent, not an acknowledgement of physical motion.
        # robotd's applied twist is recorded separately in observations.
        return sent

    def stop(self) -> None:
        if self._socket is not None and self._command_sent:
            self._send(
                {"jsonrpc": "2.0", "method": "robot.move", "params": {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}}
            )
            self._command_sent = False
            self._motion_requested = False

    def disconnect(self) -> None:
        try:
            self.stop()
        except Exception:
            logger.warning(
                "Could not send MicroDuck's final zero; robotd's deadman must stop motion.", exc_info=True
            )
        finally:
            if self._socket is not None:
                self._socket.close()
                self._socket = None
            self._buffer.clear()
            self._state = {}
            self._observation = {}
            self._command_sent = False
            self._motion_requested = False
