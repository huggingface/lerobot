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

import numpy as np

from ..config import RobotConfig
from ..robot import Robot

if TYPE_CHECKING:
    from lerobot.motors import Motor

    from .sim_robot import SimRobot


class SimPort:
    """What the twins of one robot see of the env.

    A robot held by another, such as each arm of a bimanual robot, has its names under the prefix its holder gives
    them: the left arm's `shoulder_pan.pos` is the env's `left_shoulder_pan.pos`. `step` advances the env only for
    the one robot whose control loop drives it, so that two arms with their own loops don't step it twice.
    """

    def __init__(self, sim: SimRobot, prefix: str):
        self._sim = sim
        self._prefix = prefix
        self.steps = False

    def read_state(self) -> dict[str, float]:
        state = self._sim.read_state()
        return {
            name.removeprefix(self._prefix): v for name, v in state.items() if name.startswith(self._prefix)
        }

    def write_command(self, values: dict[str, float]) -> None:
        self._sim.write_command({f"{self._prefix}{name}": value for name, value in values.items()})

    def step(self) -> None:
        if self.steps:
            self._sim.step()


class SimMotorsBus:
    """A `SerialMotorsBus` in a sim env: the same motors, in the bus's normalized units, with no calibration.

    Position and velocity reads come from the env's state, goal writes go to its action (`<motor>.pos`,
    `<motor>.vel`). Other writes configure the servo firmware, which the env models itself, and are ignored.
    Anything else a hardware bus does (calibration, setup) doesn't exist in simulation and fails.
    """

    is_calibrated = True
    # Bus registers and the env component suffix they map to, e.g. `shoulder_pan.pos`.
    registers = {
        "Present_Position": "pos",
        "Goal_Position": "pos",
        "Present_Velocity": "vel",
        "Goal_Velocity": "vel",
    }

    def __init__(self, bus: Any, port: SimPort):
        self.motors: dict[str, Motor] = bus.motors
        self._port = port
        self.is_connected = False

    def connect(self, handshake: bool = True) -> None:
        self.is_connected = True

    def disconnect(self, disable_torque: bool = True) -> None:
        self.is_connected = False

    def sync_read(self, data_name: str, motors: str | list[str] | None = None, **_: Any) -> dict[str, float]:
        state = self._port.read_state()
        return {motor: state[f"{motor}.{self._register(data_name)}"] for motor in self._names(motors)}

    def read(self, data_name: str, motor: str, **_: Any) -> float:
        return self.sync_read(data_name, motor)[motor]

    def sync_write(self, data_name: str, values: dict[str, float], **_: Any) -> None:
        if data_name.startswith("Goal_"):
            self._port.write_command(
                {f"{motor}.{self._register(data_name)}": value for motor, value in values.items()}
            )

    def write(self, data_name: str, motor: str, value: float, **_: Any) -> None:
        self.sync_write(data_name, {motor: value})

    def enable_torque(self, *_: Any, **__: Any) -> None:
        pass

    disable_torque = configure_motors = set_operating_mode = enable_torque

    @contextmanager
    def torque_disabled(self, *_: Any, **__: Any) -> Iterator[None]:
        yield

    def _names(self, motors: str | list[str] | None) -> list[str]:
        return list(self.motors) if motors is None else [motors] if isinstance(motors, str) else motors

    def _register(self, data_name: str) -> str:
        if data_name not in self.registers:
            raise NotImplementedError(
                f"{data_name} is not simulated: the env has only {sorted(self.registers)}"
            )
        return self.registers[data_name]


class SimDamiaoMotorsBus(SimMotorsBus):
    """A `DamiaoMotorsBus` in a sim env: its motors in MIT mode, in degrees as the bus speaks.

    The state is `<motor>.pos`, `.vel` and `.torque`. Each MIT command sets `<motor>.pos`, `.vel`, `.kp`, `.kd` and
    `.tau`, the feedforward torque: the env's motor applies `tau + kp * (pos - q) + kd * (vel - dq)` until the next
    command, as the motor's driver does.
    """

    registers = {
        "Present_Position": "pos",
        "Present_Velocity": "vel",
        "Present_Torque": "torque",
    }

    def __init__(self, bus: Any, port: SimPort):
        super().__init__(bus, port)
        self._gains: dict[str, dict[str, float]] = {motor: dict(gains) for motor, gains in bus._gains.items()}

    def sync_read_all_states(
        self, motors: str | list[str] | None = None, **_: Any
    ) -> dict[str, dict[str, float]]:
        state = self._port.read_state()
        return {
            motor: {
                key: state[f"{motor}.{suffix}"]
                for key, suffix in (("position", "pos"), ("velocity", "vel"), ("torque", "torque"))
            }
            for motor in self._names(motors)
        }

    def _mit_control_batch(self, commands: dict[str, tuple[float, float, float, float, float]]) -> None:
        self._port.write_command(
            {
                f"{motor}.{field}": float(value)
                for motor, command in commands.items()
                for field, value in zip(("kp", "kd", "pos", "vel", "tau"), command, strict=True)
            }
        )

    def sync_write(self, data_name: str, values: dict[str, float], **_: Any) -> None:
        if data_name in ("Kp", "Kd"):
            for motor, value in values.items():
                self._gains[motor][data_name.lower()] = float(value)
        elif data_name == "Goal_Position":
            gains = self._gains
            self._mit_control_batch(
                {
                    motor: (gains[motor]["kp"], gains[motor]["kd"], value, 0.0, 0.0)
                    for motor, value in values.items()
                }
            )
        else:
            raise NotImplementedError(f"{data_name} is not simulated: the env has MIT commands only")


# YAM's I2RT CAN timeout, in register ticks, which the robot requires its motors to have.
_YAM_CAN_TIMEOUT_TICKS = 8000


class SimMitMotorsBus:
    """YAM's CAN bus (`MitMotorsBus`) in a sim env: motor space, in radians, as the bus speaks.

    Each read of the motor states steps the env, as the arm's control loop polls the motors. The state is
    `<motor>.pos`, `.vel` and `.torque`. Each MIT command sets `<motor>.pos`, `.vel`, `.kp`, `.kd` and `.tau`, the
    feedforward torque: the env's motor applies `tau + kp * (pos - q) + kd * (vel - dq)` until the next command, as
    the motor's driver does. With torque off, the gains and torque are zero.
    """

    def __init__(self, bus: Any, port: SimPort):
        self.motor_names: tuple[str, ...] = bus.motor_names
        self._port = port
        self.enabled = False

    def connect(self) -> None:
        self.enabled = False

    def disconnect(self) -> None:
        self.disable_torque()

    def set_mit_mode(self) -> None:
        pass

    def can_timeouts(self) -> dict[str, int]:
        return dict.fromkeys(self.motor_names, _YAM_CAN_TIMEOUT_TICKS)

    def read_states(self) -> Any:
        from lerobot.robots.yam_follower.mit_control import MotorStates

        self._port.step()
        state = self._port.read_state()
        return MotorStates(
            *(
                np.asarray([state[f"{motor}.{suffix}"] for motor in self.motor_names], dtype=float)
                for suffix in ("pos", "vel", "torque")
            )
        )

    def enable_torque_at(self, hold: np.ndarray) -> None:
        self._limp(hold)
        self.enabled = True

    def send_mit(self, motor: str, command: Any) -> None:
        self._port.write_command(
            {
                f"{motor}.pos": command.position,
                f"{motor}.vel": command.velocity,
                f"{motor}.kp": command.kp,
                f"{motor}.kd": command.kd,
                f"{motor}.tau": command.torque,
            }
        )

    def disable_torque(self) -> None:
        if self.enabled:
            self._limp(np.zeros(len(self.motor_names)))
            self.enabled = False

    def _limp(self, position: np.ndarray) -> None:
        """Command zero gains and torque, as the bus does around enabling and disabling torque."""
        from lerobot.robots.yam_follower.mit_control import MitCommand

        for motor, value in zip(self.motor_names, position, strict=True):
            self.send_mit(motor, MitCommand(float(value), 0.0, 0.0, 0.0, 0.0))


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
        from lerobot.robots.unitree_g1.unitree_sdk2_socket import LowStateMsg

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


@dataclass(frozen=True)
class _Twin:
    make: Callable[[Any, SimPort], Any]
    # Whether the env steps once per `send_action`. Otherwise the robot's own control loop steps it, from the twin.
    steps_on_action: bool


# Hardware transports, by qualified name so that no robot SDK is imported, and their twins. A transport is an object
# (a bus), or the classes and functions a robot builds its channels with.
_G1_SOCKET = "lerobot.robots.unitree_g1.unitree_sdk2_socket"
TWINS: dict[str, _Twin] = {
    "lerobot.motors.motors_bus.SerialMotorsBus": _Twin(SimMotorsBus, steps_on_action=True),
    "lerobot.motors.damiao.damiao.DamiaoMotorsBus": _Twin(SimDamiaoMotorsBus, steps_on_action=True),
    "lerobot.robots.yam_follower.yam_follower._YamMotorsBus": _Twin(SimMitMotorsBus, steps_on_action=False),
    f"{_G1_SOCKET}.ChannelFactoryInitialize": _Twin(lambda _, port: _no_op, steps_on_action=False),
    f"{_G1_SOCKET}.ChannelPublisher": _Twin(
        lambda _, port: partial(SimG1Publisher, port), steps_on_action=False
    ),
    f"{_G1_SOCKET}.ChannelSubscriber": _Twin(
        lambda _, port: partial(SimG1Subscriber, port), steps_on_action=False
    ),
}
_MOTORS_BUS = "lerobot.motors.motors_bus.MotorsBusBase"


def _qualnames(value: Any) -> list[str]:
    named = [value] if isinstance(value, (type, FunctionType)) else type(value).__mro__
    return [f"{c.__module__}.{c.__qualname__}" for c in named]


def _prefix(holder: Robot, key: Any, robot: Robot) -> str:
    """The prefix `holder` puts on the names of `robot`, which it holds at `key`: `left_` for its `left_arm`.

    A robot whose names `holder` doesn't carry under a prefix, such as a robot wrapped by a controller, keeps the
    names of `holder`.
    """
    names = set(holder.action_features)
    own = list(robot.action_features)
    prefixes = {name[: -len(feature)] for feature in own for name in names if name.endswith(feature)}
    found = [
        prefix
        for prefix in prefixes
        if str(key).startswith(prefix.rstrip("_")) and all(f"{prefix}{feature}" in names for feature in own)
    ]
    if len(found) > 1:
        raise NotImplementedError(
            f"the names of {type(holder).__name__}.{key} are ambiguous: {sorted(found)}"
        )
    return found[0] if found else ""


class _Swap:
    """Replace every hardware transport held by a robot, its containers and its LeRobot objects, by its twin.

    One twin per transport, so that every holder of a bus (a robot and its controller) gets the same twin, and one
    port per robot.
    """

    def __init__(self, sim: SimRobot):
        self.sim = sim
        self.twins: dict[int, tuple[Any, _Twin]] = {}
        self.ports: dict[str, SimPort] = {}
        self.seen: set[int] = set()

    def __call__(self, obj: Any, robot: Robot, prefix: str = "") -> None:
        self.seen.add(id(obj))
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
                if id(value) not in self.twins:
                    self.twins[id(value)] = (twin.make(value, self._port(prefix, twin)), twin)
                if isinstance(obj, (dict, list)):
                    obj[key] = self.twins[id(value)][0]
                else:
                    setattr(obj, key, self.twins[id(value)][0])
            elif _MOTORS_BUS in names:
                raise NotImplementedError(f"{type(value).__name__} doesn't run in simulation yet")
            elif id(value) in self.seen:
                continue
            elif isinstance(value, Robot):
                self(value, value, prefix + _prefix(robot, key, value))
            elif isinstance(value, (dict, list)) or (
                type(value).__module__.startswith("lerobot.") and hasattr(value, "__dict__")
            ):
                self(value, robot, prefix)

    def _port(self, prefix: str, twin: _Twin) -> SimPort:
        port = self.ports.setdefault(prefix, SimPort(self.sim, prefix))
        # The first robot whose own loop reads the env steps it.
        if not twin.steps_on_action and not any(p.steps for p in self.ports.values()):
            port.steps = True
        return port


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
    swap = _Swap(sim)
    try:
        swap(robot, robot)
        if not swap.twins:
            raise NotImplementedError("no transport has a twin")
    except NotImplementedError as e:
        raise NotImplementedError(
            f"{config.type} doesn't run in simulation yet ({e}); use --robot.type=sim"
        ) from e
    if not robot.is_calibrated:
        raise ValueError(
            f"{config.type} reads its calibration in simulation too, as on hardware: none at "
            f"{robot.calibration_fpath}"
        )
    return robot, all(twin.steps_on_action for _, twin in swap.twins.values())
