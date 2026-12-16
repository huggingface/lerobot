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

"""Twins of the motor buses and CAN controllers several robots use: the motors' state comes from the env, their
commands go to it."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lerobot.motors import Motor

    from .twins import SimPort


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


@dataclass(frozen=True)
class _MotorBridgeState:
    """The fields of MotorBridge's `MotorState` a robot reads: radians, radians per second, newton-metres."""

    pos: float
    vel: float
    torq: float
    status_code: int
    fault_code: int = 0


class SimMotorBridgeMotor:
    """One MotorBridge motor handle in a sim env, in the motor's own frame and units (radians).

    The state is `<motor>.pos`, `.vel` and `.torque`. `<motor>.mode` is the motor's control mode as MotorBridge
    numbers it (1 MIT, 2 POS_VEL, 4 FORCE_POS), or 0 with torque off. MIT commands set `.pos`, `.vel`, `.kp`, `.kd`
    and `.tau`; POS_VEL commands `.pos` and `.vlim`, the speed limit; FORCE_POS commands `.pos`, `.vlim` and
    `.ratio`, the torque limit as a fraction of the motor's maximum. An env declares the commands of the modes the
    robot uses.
    """

    def __init__(self, name: str, controller: SimMotorBridgeController):
        self.name = name
        self._controller = controller
        self._mode = 0

    def ensure_mode(self, mode: Any, timeout_ms: int = 1000) -> None:
        self._mode = int(mode)
        self._write({})

    def request_feedback(self) -> None:
        pass

    def get_state(self) -> _MotorBridgeState:
        state = self._controller.port.read_state()
        name = self.name
        enabled = self._controller.enabled
        return _MotorBridgeState(
            state[f"{name}.pos"], state[f"{name}.vel"], state[f"{name}.torque"], status_code=int(enabled)
        )

    def send_mit(self, pos: float, vel: float, kp: float, kd: float, tau: float) -> None:
        self._write({"pos": pos, "vel": vel, "kp": kp, "kd": kd, "tau": tau})

    def send_pos_vel(self, pos: float, vlim: float) -> None:
        self._write({"pos": pos, "vlim": vlim})

    def send_force_pos(self, pos: float, vlim: float, ratio: float) -> None:
        self._write({"pos": pos, "vlim": vlim, "ratio": ratio})

    def enable(self) -> None:
        self._write({})

    def disable(self) -> None:
        self._write({}, enabled=False)

    def set_zero_position(self) -> None:
        raise NotImplementedError(
            "Calibration doesn't exist in simulation: give the robot a calibration file"
        )

    def clear_error(self) -> None:
        pass

    def close(self) -> None:
        pass

    def _write(self, fields: dict[str, float], enabled: bool | None = None) -> None:
        on = self._controller.enabled if enabled is None else enabled
        values = {f"{self.name}.{field}": float(value) for field, value in fields.items()}
        self._controller.port.write_command({**values, f"{self.name}.mode": float(self._mode if on else 0)})


class SimMotorBridgeController:
    """A MotorBridge `Controller` in a sim env. Its motors take the names of the robot that adds them, in order."""

    def __init__(self, port: SimPort, names: list[str]):
        self.port = port
        self._names = names
        self.motors: list[SimMotorBridgeMotor] = []
        self.enabled = False

    def _add(self, *_: Any) -> SimMotorBridgeMotor:
        motor = SimMotorBridgeMotor(self._names[len(self.motors)], self)
        self.motors.append(motor)
        return motor

    add_damiao_motor = add_robstride_motor = _add

    def poll_feedback_once(self) -> None:
        pass

    def enable_all(self) -> None:
        self.enabled = True
        for motor in self.motors:
            motor.enable()

    def disable_all(self) -> None:
        self.enabled = False
        for motor in self.motors:
            motor.disable()

    def close(self) -> None:
        pass

    shutdown = close


class SimMotorBridge:
    """The MotorBridge `Controller` class a robot opens its CAN controller with, on any adapter, in a sim env."""

    def __init__(self, port: SimPort, holder: Any):
        self._port = port
        self._names: list[str] = list(holder.motor_names)

    def __call__(self, *_: Any, **__: Any) -> SimMotorBridgeController:
        return SimMotorBridgeController(self._port, self._names)

    from_dm_serial = from_socketcanfd = from_dm_device = __call__
