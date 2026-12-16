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

"""The EarthRover in a sim env: the HTTP calls it makes to its SDK server read the env's state and write its action."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from ..sim_robot import register_twin

if TYPE_CHECKING:
    from ..sim_robot import SimPort


# The EarthRover SDK's `/data` fields, and its sensor arrays with their number of values.
_EARTHROVER_DATA = (
    "speed",
    "battery",
    "orientation",
    "latitude",
    "longitude",
    "gps_signal",
    "signal_level",
    "vibration",
    "lamp",
)
_EARTHROVER_SENSORS = {"accels": 3, "gyros": 3, "mags": 3, "rpms": 4}
_EARTHROVER_COMMAND = ("linear", "angular", "lamp")


class _Response:
    def __init__(self, status_code: int, data: dict[str, Any] | None = None):
        self.status_code = status_code
        self._data = data or {}

    def json(self) -> dict[str, Any]:
        return self._data


class SimEarthRoverHttp:
    """The EarthRover's Frodobots SDK server in a sim env, as the robot calls it over HTTP.

    `/data` reports the env's state under the SDK's field names (`speed`, `battery`, ...), and each sensor array
    (`accels`, `gyros`, `mags`, `rpms`) as one reading of `<array>.<i>`. A field the env doesn't model reads as
    the SDK's default, zero or an empty array. `/control` sets the env's `linear`, `angular` and `lamp`. The camera
    endpoints have no frame: the env provides the cameras, `front` and `rear` as the robot names them.
    """

    def __init__(self, port: SimPort):
        self._port = port

    def get(self, url: str, **_: Any) -> _Response:
        if urlparse(url).path != "/data":
            return _Response(404)
        state = self._port.read_state()
        data: dict[str, Any] = {field: state.get(field, 0) for field in _EARTHROVER_DATA}
        for array, size in _EARTHROVER_SENSORS.items():
            reading = [state.get(f"{array}.{i}") for i in range(size)]
            data[array] = [] if None in reading else [[*reading, time.time()]]
        return _Response(200, data)

    def post(self, url: str, json: dict[str, Any] | None = None, **_: Any) -> _Response:
        if urlparse(url).path != "/control" or json is None:
            return _Response(404)
        command = json["command"]
        self._port.write_command({field: float(command[field]) for field in _EARTHROVER_COMMAND})
        return _Response(200)


register_twin(
    "lerobot.robots.earthrover_mini_plus.robot_earthrover_mini_plus.EarthRoverMiniPlus._http",
    lambda _, port, __: SimEarthRoverHttp(port),
)
