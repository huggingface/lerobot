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

"""The G1 in a sim env: its socket bridge's message channels read the env's state and write its action."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from ..sim_robot import register_twin

if TYPE_CHECKING:
    from ..sim_robot import SimPort


# The G1's 29 body motors, in DDS slot order, and its socket bridge's message fields.
_G1_MOTORS = 29
_G1_COMMAND = ("q", "dq", "kp", "kd", "tau")
_G1_MOTOR_STATE = ("q", "dq", "tau_est")
_G1_IMU = {"quaternion": 4, "gyroscope": 3, "accelerometer": 3}


class SimG1Publisher:
    """The G1's lowcmd channel in a sim env: each command becomes the env's action, `motor_cmd.<slot>.<field>`."""

    def __init__(self, port: SimPort, topic: str, msg_type: type):
        self._port = port

    def Init(self) -> None:  # noqa: N802
        pass

    def Write(self, msg: Any) -> None:  # noqa: N802
        self._port.write_command(
            {
                f"motor_cmd.{slot}.{field}": float(getattr(msg.motor_cmd[slot], field))
                for slot in range(_G1_MOTORS)
                for field in _G1_COMMAND
            }
        )


class SimG1Subscriber:
    """The G1's lowstate channel in a sim env: each read steps the env, as the robot's state loop polls the robot.

    It returns the state after the step, `motor_state.<slot>.<field>` and `imu_state.<field>.<i>`, as the socket
    bridge's message.
    """

    def __init__(self, port: SimPort, topic: str, msg_type: type):
        self._port = port

    def Init(self) -> None:  # noqa: N802
        pass

    def Read(self) -> Any:  # noqa: N802
        from .unitree_sdk2_socket import LowStateMsg

        self._port.step()
        state = self._port.read_state()
        motors = [
            {field: state[f"motor_state.{slot}.{field}"] for field in _G1_MOTOR_STATE}
            for slot in range(_G1_MOTORS)
        ]
        imu = {
            field: [state[f"imu_state.{field}.{i}"] for i in range(size)] for field, size in _G1_IMU.items()
        }
        return LowStateMsg({"motor_state": motors, "imu_state": imu})


def _no_op(*_: Any, **__: Any) -> None:
    pass


_SOCKET = "lerobot.robots.unitree_g1.unitree_sdk2_socket"
register_twin(f"{_SOCKET}.ChannelFactoryInitialize", lambda *_: _no_op, steps_on_action=False)
register_twin(
    f"{_SOCKET}.ChannelPublisher", lambda _, port, __: partial(SimG1Publisher, port), steps_on_action=False
)
register_twin(
    f"{_SOCKET}.ChannelSubscriber", lambda _, port, __: partial(SimG1Subscriber, port), steps_on_action=False
)
