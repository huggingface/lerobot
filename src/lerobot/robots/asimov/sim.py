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

"""Asimov in a sim env: the Menlo SDK's robot client runs on a link that reads the env's state and writes its action."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any

from ..sim_robot import register_twin
from .constants import ASIMOV_JOINTS

if TYPE_CHECKING:
    from ..sim_robot import SimPort


# Asimov Edge zeroes the velocity this long after the last command packet.
_ASIMOV_COMMAND_TIMEOUT_S = 2.0


class SimAsimovTransport:
    """Asimov's UDP link (a Menlo SDK `Transport`) in a sim env, under the SDK's own robot client.

    The robot's firmware runs on its own clock: from `open()` to `close()`, the env steps at its rate and each
    state is published as telemetry, as Asimov Edge streams it. The state is `<joint>.pos` for the 25 joints,
    `<joint>.vel` if the env has it, `imu.gravity.<x|y|z>`, `imu.gyro.<x|y|z>` and `imu.quat.<w|x|y|z>`; `mode`
    is MOVE unless the env reports one (Menlo's numbering). A velocity command sets the env's `vx`, `vy` (m/s) and
    `vyaw` (rad/s), until the next one or for at most 2 s, after which Edge stops the robot.
    """

    kind = "udp"
    endpoint = "sim"
    capabilities = frozenset({"drive", "state"})
    default_outcome_timeout = 0.5

    def __init__(self, port: SimPort):
        self._port = port
        self._callbacks: list[Any] = []
        self._sequence = 0
        self._last_command = time.monotonic()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def open(self) -> None:
        self._stop.clear()
        self._last_command = time.monotonic()
        self._publish()
        self._thread = threading.Thread(target=self._run, name="sim-asimov-firmware", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join()
        self._thread = None

    def send(self, command: Any) -> int:
        import menlo.asimov as menlo

        if not isinstance(command, menlo.Velocity):
            raise NotImplementedError(f"{type(command).__name__} is not simulated: the env takes velocities")
        self._port.write_command({"vx": command.vx, "vy": command.vy, "vyaw": command.vyaw})
        self._last_command = time.monotonic()
        self._sequence = (self._sequence + 1) % 2**32
        return self._sequence

    def subscribe_state(self, callback: Any) -> None:
        self._callbacks.append(callback)

    def subscribe_outcome(self, callback: Any) -> None:
        pass

    subscribe_controller_change = subscribe_outcome

    def subscribe_frames(self, callback: Any) -> None:
        import menlo.asimov as menlo

        raise menlo.UnsupportedError("camera", self.kind)

    def subscribe_audio(self, callback: Any) -> None:
        import menlo.asimov as menlo

        raise menlo.UnsupportedError("microphone", self.kind)

    def play_audio(self, chunk: Any) -> None:
        import menlo.asimov as menlo

        raise menlo.UnsupportedError("speaker", self.kind)

    def _run(self) -> None:
        period = 1 / self._port.fps
        while not self._stop.is_set():
            start = time.monotonic()
            if start - self._last_command > _ASIMOV_COMMAND_TIMEOUT_S:
                self._port.write_command({"vx": 0.0, "vy": 0.0, "vyaw": 0.0})
            self._port.step()
            self._publish()
            self._stop.wait(max(0.0, period - (time.monotonic() - start)))

    def _publish(self) -> None:
        import menlo.asimov as menlo
        from menlo.asimov.robots import PROTOCOL_VERSION

        state = self._port.read_state()
        self._sequence = (self._sequence + 1) % 2**32
        sample = menlo.State(
            mode=menlo.Mode(int(state.get("mode", menlo.Mode.MOVE))),
            joints=tuple(
                menlo.Joint(name, state[f"{name}.pos"], state.get(f"{name}.vel"), None, None)
                for name in ASIMOV_JOINTS
            ),
            gravity=tuple(state[f"imu.gravity.{axis}"] for axis in "xyz"),
            gyro=tuple(state[f"imu.gyro.{axis}"] for axis in "xyz"),
            quat=tuple(state[f"imu.quat.{axis}"] for axis in "wxyz"),
            error_flags=0,
            alerts=(),
            sequence=self._sequence,
            fw_timestamp_us=int(time.monotonic() * 1e6),
            protocol_version=PROTOCOL_VERSION,
        )
        for callback in self._callbacks:
            callback(sample)


def sim_menlo_robot(robot_class: type, port: SimPort) -> Any:
    """Asimov's Menlo SDK robot client class, bound to a `SimAsimovTransport`: `connect()` opens the sim link."""

    class SimMenloRobot(robot_class):
        def __init__(self, connection: Any = None, **kwargs: Any):
            super().__init__(SimAsimovTransport(port), **kwargs)

        def connect(self, mode: Any = None, *, timeout: float = 5.0, **_: Any) -> Any:
            self.open(timeout=timeout)
            return self

    return SimMenloRobot


register_twin(
    "menlo.asimov.robot.Robot",
    lambda robot_class, port, _: sim_menlo_robot(robot_class, port),
    steps_on_action=False,
)
