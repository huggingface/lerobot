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

"""LeKiwi's client in a sim env: it reaches a LeKiwi host run in-process, whose robot class runs on the env."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from ..sim_robot import register_twin
from .config_lekiwi import LeKiwiConfig
from .lekiwi import LeKiwi

if TYPE_CHECKING:
    from ..robot import Robot
    from ..sim_robot import SimPort


class _SimZmqSocket:
    def __init__(self, host: SimLeKiwiHost, kind: int):
        self._host = host
        self._kind = kind

    def connect(self, address: str) -> None:
        pass

    def setsockopt(self, *_: Any) -> None:
        pass

    def send_string(self, message: str, *_: Any) -> None:
        self._host.command(json.loads(message))

    def recv_multipart(self, *_: Any) -> list[bytes]:
        return self._host.receive()

    def close(self) -> None:
        pass


class _SimZmqContext:
    def __init__(self, host: SimLeKiwiHost):
        self._host = host
        host.start()

    def socket(self, kind: int) -> _SimZmqSocket:
        return _SimZmqSocket(self._host, kind)

    def term(self) -> None:
        self._host.stop()


class _SimZmqPoller:
    def __init__(self) -> None:
        self._sockets: list[_SimZmqSocket] = []

    def register(self, socket: _SimZmqSocket, *_: Any) -> None:
        self._sockets.append(socket)

    def poll(self, *_: Any) -> list[tuple[_SimZmqSocket, int]]:
        for socket in self._sockets:
            socket._host.stream()
        return [(socket, SimLeKiwiHost.POLLIN) for socket in self._sockets]


class SimLeKiwiHost:
    """LeKiwi's host, as `lekiwi_client` reaches it over ZMQ, run in-process on a sim env.

    The client's JSON actions drive a LeKiwi robot class in the env, as `lekiwi_host` does on the robot, and each
    observation is that robot's, encoded as the host sends it. The env is a LeKiwi env: the same robot type, motor
    names and units as for `--robot.type=lekiwi`.
    """

    PUSH, PULL, CONFLATE, RCVHWM, POLLIN, NOBLOCK = 8, 7, 54, 24, 1, 1

    class ZMQError(Exception):
        pass

    class Again(ZMQError):  # noqa: N818 (zmq's name, which the client catches)
        pass

    def __init__(self, robot: Robot):
        self._robot = robot
        # Whether an observation waits to be received: the host streams them, one per poll here.
        self._waiting = False

    def Context(self) -> _SimZmqContext:  # noqa: N802
        return _SimZmqContext(self)

    def Poller(self) -> _SimZmqPoller:  # noqa: N802
        return _SimZmqPoller()

    def start(self) -> None:
        self._robot.connect(calibrate=False)

    def stop(self) -> None:
        if self._robot.is_connected:
            self._robot.disconnect()

    def command(self, action: dict[str, float]) -> None:
        self._robot.send_action(action)

    def stream(self) -> None:
        self._waiting = True

    def receive(self) -> list[bytes]:
        if not self._waiting:
            raise self.Again()
        self._waiting = False
        return [json.dumps({"_cams": [], **self._robot.get_observation()}, default=float).encode()]


def _host(_: Any, port: SimPort, client: Any) -> SimLeKiwiHost:
    """The host `lekiwi_client` reaches: a LeKiwi robot class on the env, with its transports swapped too."""
    # The env provides the cameras, as for every simulated robot.
    host = LeKiwi(LeKiwiConfig(id=client.id, cameras={}))
    port.swap(host)
    return SimLeKiwiHost(host)


register_twin("lerobot.robots.lekiwi.lekiwi_client.LeKiwiClient._zmq", _host, robot_type="lekiwi")
