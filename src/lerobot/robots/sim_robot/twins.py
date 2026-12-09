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

"""Run a robot class in a sim env by swapping its transports for twins.

A twin has the interface of one hardware transport (a motor bus, a robot's message channels) and reads the env's
state and writes its action instead. The robot class keeps its own code: features, unit conversions, limits and
controllers run as on hardware. The env must declare the robot's type and speak its transport: the same names, units
and rate.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from types import FunctionType
from typing import TYPE_CHECKING, Any

from ..config import RobotConfig
from ..robot import Robot

if TYPE_CHECKING:
    from lerobot.motors import Motor

    from .sim_robot import SimRobot


# Bus registers and the env component suffix they map to, e.g. `shoulder_pan.pos`.
_REGISTERS = {
    "Present_Position": "pos",
    "Goal_Position": "pos",
    "Present_Velocity": "vel",
    "Goal_Velocity": "vel",
}


class SimMotorsBus:
    """A `SerialMotorsBus` in a sim env: the same motors, in the bus's normalized units, with no calibration.

    Position and velocity reads come from the env's state, goal writes go to its action (`<motor>.pos`,
    `<motor>.vel`). Other writes configure the servo firmware, which the env models itself, and are ignored.
    Anything else a hardware bus does (calibration, setup) doesn't exist in simulation and fails.
    """

    is_calibrated = True

    def __init__(self, bus: Any, sim: SimRobot):
        self.motors: dict[str, Motor] = bus.motors
        self._sim = sim
        self.is_connected = False

    def connect(self, handshake: bool = True) -> None:
        self.is_connected = True

    def disconnect(self, disable_torque: bool = True) -> None:
        self.is_connected = False

    def sync_read(self, data_name: str, motors: str | list[str] | None = None, **_: Any) -> dict[str, float]:
        names = list(self.motors) if motors is None else [motors] if isinstance(motors, str) else motors
        state = self._sim.read_state()
        return {motor: state[f"{motor}.{_register(data_name)}"] for motor in names}

    def read(self, data_name: str, motor: str, **_: Any) -> float:
        return self.sync_read(data_name, motor)[motor]

    def sync_write(self, data_name: str, values: dict[str, float], **_: Any) -> None:
        if data_name.startswith("Goal_"):
            self._sim.write_command({f"{motor}.{_register(data_name)}": v for motor, v in values.items()})

    def write(self, data_name: str, motor: str, value: float, **_: Any) -> None:
        self.sync_write(data_name, {motor: value})

    def enable_torque(self, *_: Any, **__: Any) -> None:
        pass

    disable_torque = configure_motors = set_operating_mode = enable_torque

    @contextmanager
    def torque_disabled(self, *_: Any, **__: Any) -> Iterator[None]:
        yield


def _register(data_name: str) -> str:
    if data_name not in _REGISTERS:
        raise NotImplementedError(f"{data_name} is not simulated: the env has only {sorted(_REGISTERS)}")
    return _REGISTERS[data_name]


# The G1's 29 body motors, in DDS slot order, and its socket bridge's message fields.
_G1_MOTORS = 29
_G1_COMMAND = ("q", "dq", "kp", "kd", "tau")
_G1_MOTOR_STATE = ("q", "dq", "tau_est")
_G1_IMU = {"quaternion": 4, "gyroscope": 3, "accelerometer": 3}


class SimG1Publisher:
    """The G1's lowcmd channel in a sim env: each command becomes the env's action, `motor_cmd.<slot>.<field>`."""

    def __init__(self, sim: SimRobot, topic: str, msg_type: type):
        self._sim = sim

    def Init(self) -> None:  # noqa: N802
        pass

    def Write(self, msg: Any) -> None:  # noqa: N802
        self._sim.write_command(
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

    def __init__(self, sim: SimRobot, topic: str, msg_type: type):
        self._sim = sim

    def Init(self) -> None:  # noqa: N802
        pass

    def Read(self) -> Any:  # noqa: N802
        from lerobot.robots.unitree_g1.unitree_sdk2_socket import LowStateMsg

        self._sim.step()
        state = self._sim.read_state()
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


@dataclass(frozen=True)
class _Twin:
    make: Callable[[Any, SimRobot], Any]
    # Whether the env steps once per `send_action`. Otherwise the robot's own control loop steps it, from the twin.
    steps_on_action: bool


# Hardware transports, by qualified name so that no robot SDK is imported, and their twins. A transport is an object
# (a bus), or the classes and functions a robot builds its channels with.
_G1_SOCKET = "lerobot.robots.unitree_g1.unitree_sdk2_socket"
TWINS: dict[str, _Twin] = {
    "lerobot.motors.motors_bus.SerialMotorsBus": _Twin(SimMotorsBus, steps_on_action=True),
    f"{_G1_SOCKET}.ChannelFactoryInitialize": _Twin(lambda _, sim: _no_op, steps_on_action=False),
    f"{_G1_SOCKET}.ChannelPublisher": _Twin(
        lambda _, sim: partial(SimG1Publisher, sim), steps_on_action=False
    ),
    f"{_G1_SOCKET}.ChannelSubscriber": _Twin(
        lambda _, sim: partial(SimG1Subscriber, sim), steps_on_action=False
    ),
}
_MOTORS_BUS = "lerobot.motors.motors_bus.MotorsBusBase"


def _qualnames(value: Any) -> list[str]:
    named = [value] if isinstance(value, (type, FunctionType)) else type(value).__mro__
    return [f"{c.__module__}.{c.__qualname__}" for c in named]


def _swap(obj: Any, sim: SimRobot, twins: dict[int, tuple[Any, _Twin]], seen: set[int]) -> None:
    """Replace every hardware transport held by `obj`, its containers and its LeRobot objects, by its twin.

    One twin per transport, so that every holder of a bus (a robot and its controller) gets the same twin.
    """
    seen.add(id(obj))
    if isinstance(obj, dict):
        items = list(obj.items())
    elif isinstance(obj, list):
        items = list(enumerate(obj))
    else:
        items = list(vars(obj).items())
    for key, value in items:
        names = _qualnames(value)
        twin = next((TWINS[name] for name in names if name in TWINS), None)
        if twin is not None:
            if id(value) not in twins:
                twins[id(value)] = (twin.make(value, sim), twin)
            if isinstance(obj, (dict, list)):
                obj[key] = twins[id(value)][0]
            else:
                setattr(obj, key, twins[id(value)][0])
        elif _MOTORS_BUS in names:
            raise NotImplementedError(f"{type(value).__name__} doesn't run in simulation yet")
        elif id(value) not in seen and (
            isinstance(value, (dict, list))
            or (type(value).__module__.startswith("lerobot.") and hasattr(value, "__dict__"))
        ):
            _swap(value, sim, twins, seen)


def simulate(config: RobotConfig, sim: SimRobot) -> tuple[Robot, bool]:
    """Build the robot of `config` on `sim`'s env, and return it with whether the env steps on `send_action`."""
    from ..utils import make_robot_from_config

    if getattr(config, "cameras", None):
        raise ValueError(
            f"The env provides the cameras of a simulated {config.type}: leave --robot.cameras empty"
        )
    robot = make_robot_from_config(config)
    if sim.robot_type != robot.robot_type:
        raise ValueError(
            f"The env simulates {sim.robot_type!r}, not {robot.robot_type!r}. An env without a LeRobot robot class "
            "runs with --robot.type=sim."
        )
    twins: dict[int, tuple[Any, _Twin]] = {}
    try:
        _swap(robot, sim, twins, set())
        if not twins:
            raise NotImplementedError("no transport has a twin")
    except NotImplementedError as e:
        raise NotImplementedError(
            f"{config.type} doesn't run in simulation yet ({e}); use --robot.type=sim"
        ) from e
    return robot, all(twin.steps_on_action for _, twin in twins.values())
