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

"""`MitMotorsBus` of the Maker Arm's seven motors, over MotorBridge."""

import logging
import math
import threading
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from lerobot.utils.import_utils import _motorbridge_available

from ..yam_follower.mit_control import MitCommand, MotorStates
from .config_maker_follower import MOTOR_NAMES, RS02_POSITION_RANGES_RAD

if TYPE_CHECKING or _motorbridge_available:
    from motorbridge import Controller as MotorBridgeController

logger = logging.getLogger(__name__)

# Send IDs 1 to 7. Every motor answers on the host ID, with its own ID in the first byte.
MOTOR_IDS = range(1, len(MOTOR_NAMES) + 1)
HOST_ID = 0xFD
# shoulder_lift and elbow_flex are RS02 motors, the others RS00.
RS02_MOTORS = MOTOR_NAMES[1:3]
# MotorBridge's RS02 model by the position range, in radians, the motor's firmware maps: firmware up to 0.2.2.11
# uses ±12.5, later firmware ±12.57. The protocol has no firmware version query.
RS02_MODELS = dict(zip(RS02_POSITION_RANGES_RAD, ("rs-02-p12.5", "rs-02"), strict=True))
_RS00_MODEL = "rs-00"
# Firmware that answers the run mode read is 0.2.3.32 or later.
_RS02_RANGE_WITH_PARAMETERS = RS02_POSITION_RANGES_RAD[1]
_RUN_MODE_MIT = 0
# Status code of a motor's feedback, on firmware that reports it: RS00 >= 0.0.3.27 and RS02 >= 0.2.3.32.
_STATUS_DISABLED = 0
_STATUS_ENABLED = 2
_FAULT_POLL_S = 0.25
# Two motors answering at once collide, since both answer on the host ID. With torque on, each command or fault
# query waits this long at most for its motor's reply before the next frame; a reply takes about 0.5 ms.
_REPLY_WAIT_S = 0.002
_REPLY_TIMEOUT_S = 0.02
_RUN_MODE_TIMEOUT_MS = 120
# Silence that marks the end of the replies to earlier frames.
_QUIET_S = 0.003
_ATTEMPTS = 3
# MotorBridge's receiver thread can hold one frame it took off the socket before a drain ended and publish it
# afterwards, so one new frame from a motor doesn't prove a reply: a confirmation needs two in a row.
_CONFIRMATIONS = 2
_POLL_S = 0.0002
# Damping of a gripper command whose closing torque is capped, from the maker-arm SDK.
_CAPPED_CLOSING_KD = 0.02
# Bits of a feedback snapshot's fault code.
_FAULT_FLAG = 0x1
_WARNING_FLAG = 0x2
# The gripper motor's winding temperatures, from the maker-arm SDK's v1 profile: torque goes on only below
# the first, and control stops at the second. A warning flag stops its control too.
_GRIPPER_ENABLE_TEMPERATURE_C = 45.0
_GRIPPER_MAX_TEMPERATURE_C = 55.0


def require_robstride_mit() -> None:
    """Raise if the installed MotorBridge can't drive RobStride motors on the MIT protocol."""
    if not hasattr(MotorBridgeController, "add_robstride_mit_motor"):
        raise ImportError(
            "The Maker Arm needs a MotorBridge with RobStride MIT motors (`Controller.add_robstride_mit_motor`), "
            "which MotorBridge 0.6.1 and earlier don't have. See the Maker Arm guide (docs/source/maker.mdx)."
        )


def _sequence(snapshot: Any) -> int:
    """Number of feedback frames received from a motor, from its MotorBridge snapshot."""
    return 0 if snapshot is None else int(snapshot.feedback_sequence)


def _status(snapshot: Any) -> int | None:
    return None if snapshot is None else int(snapshot.state.status_code)


def _has_fault(snapshot: Any) -> bool:
    return bool(int(snapshot.state.fault_code) & _FAULT_FLAG)


class MakerMotorsBus:
    """CAN interface of one Maker Arm for `MitController`, in radians.

    MotorBridge sends the frames, decodes motor states and fault words, and reports how long ago each arrived
    and how many each motor has sent. The motors answer commands only, so with torque on the replies to the
    last MIT commands are the feedback of the next `read_states`, which also asks one motor per call for its
    fault word; with torque off, `read_states` asks every motor for its fault word, then its feedback. That
    second request clears faults, so it only follows a fault word of zero. Motors on firmware without
    parameter access report neither their run mode nor whether torque is on, so their torque off is never
    confirmed: `torque_unknown` lists them. A motor counts as such only if it also answers the fault query in
    that firmware's five-byte format. The gripper motor also stops control on a warning flag or at
    `_GRIPPER_MAX_TEMPERATURE_C`. One lock serializes every bus access.

    Args:
        port (`str`):
            SocketCAN interface.
        feedback_timeout_s (`float`):
            Maximum age of each motor's feedback.
        gripper_torque_limit_nm (`float`):
            Cap on the gripper's closing torque when each command is sent.
        gripper_closing_direction (`int`):
            Sign of the gripper motor's motion when it closes.
        hold_kp (`Sequence[float]`):
            Position gains, in bus order, of the command each motor gets before torque is enabled.
        hold_kd (`Sequence[float]`):
            Damping gains, in bus order, of that command.
        control_frequency (`float`, *optional*, defaults to 100.0):
            Control loop rate, in hertz: one motor's fault word is asked per tick, which sets how old one may be.
        rs02_position_range_rad (`float | None`, *optional*):
            Position range, a key of `RS02_MODELS`, of the RS02 motors on firmware without parameter access,
            which can't report it; `None` refuses them. RS02 motors on later firmware always use 12.57.
        fault_event (`threading.Event | None`, *optional*):
            Fault signal shared with the controller and, on a bimanual robot, with the other arm.
            `enable_torque_at` checks it before each hold, enable and retry.
    """

    motor_names: tuple[str, ...] = MOTOR_NAMES

    def __init__(
        self,
        port: str,
        feedback_timeout_s: float,
        gripper_torque_limit_nm: float,
        gripper_closing_direction: int,
        hold_kp: Sequence[float],
        hold_kd: Sequence[float],
        control_frequency: float = 100.0,
        rs02_position_range_rad: float | None = None,
        fault_event: threading.Event | None = None,
    ) -> None:
        if rs02_position_range_rad is not None and rs02_position_range_rad not in RS02_MODELS:
            raise ValueError(
                f"rs02_position_range_rad must be one of {sorted(RS02_MODELS)} or None; got "
                f"{rs02_position_range_rad}"
            )
        self.port = port
        self.fault_event = fault_event or threading.Event()
        self.rs02_position_range_rad = rs02_position_range_rad
        self.feedback_timeout_s = feedback_timeout_s
        self.gripper_torque_limit_nm = gripper_torque_limit_nm
        self.gripper_closing_direction = gripper_closing_direction
        self.hold_kp, self.hold_kd = list(hold_kp), list(hold_kd)
        # One fault query per control tick, so each motor's comes every `_FAULT_POLL_S` or every len(motors) ticks;
        # a fault word may be missing for one round before it counts as stale.
        self._fault_timeout_s = (
            2 * max(_FAULT_POLL_S, len(MOTOR_NAMES) / control_frequency) + feedback_timeout_s
        )
        self.motor_ids = dict(zip(MOTOR_NAMES, MOTOR_IDS, strict=True))
        self.motorbridge_controller: MotorBridgeController | None = None
        self.motors: dict[str, Any] = {}
        self.enabled = False
        # Motors whose firmware has parameter access and reports whether torque is on.
        self.has_parameters: dict[str, bool] = {}
        # Motors sent a torque off that their firmware can't confirm.
        self.torque_unknown: list[str] = []
        self._polled_at = dict.fromkeys(MOTOR_NAMES, -math.inf)
        self._lock = threading.RLock()

    @property
    def legacy_motors(self) -> list[str]:
        """Motors whose firmware reports neither its run mode nor whether torque is on."""
        return [name for name, supported in self.has_parameters.items() if not supported]

    def connect(self) -> None:
        """Open the MotorBridge devices, then check every motor without clearing its faults or commanding it.

        Raises:
            ConnectionError: If a motor doesn't answer, reports a fault, isn't in MIT mode, reports torque on,
                doesn't report its run mode without being on firmware that can't, or is an RS02 on such
                firmware while `rs02_position_range_rad` is `None`.
        """
        with self._lock:
            self.has_parameters = {}
            try:
                # Which firmware each RS02 runs, and so its model, is only known once it has answered. The second
                # pass doesn't wait again for the run mode of the motors that didn't report it in the first.
                for _ in range(2):
                    models = self._models()
                    self._open(models)
                    self._check_motors()
                    if self._models() == models:
                        return
                raise ConnectionError(f"{self.port}: the motors answered the run mode read differently twice")
            except BaseException:
                self.disconnect(release=False)
                raise

    def _models(self) -> tuple[str, ...]:
        """MotorBridge's model of each motor, in motor order; an RS02 not known to be on firmware without
        parameter access gets the model of current firmware."""
        models = []
        for name, motor_id in self.motor_ids.items():
            if name not in RS02_MOTORS:
                models.append(_RS00_MODEL)
            elif self.has_parameters.get(name, True):
                models.append(RS02_MODELS[_RS02_RANGE_WITH_PARAMETERS])
            elif self.rs02_position_range_rad is None:
                raise ConnectionError(
                    f"{self.port}: motor {motor_id} is an RS02 on firmware older than 0.2.3.32, which doesn't "
                    "report its version. Read it in RobStride's tool and set rs02_position_range_rad: 12.5 up to "
                    "0.2.2.11, 12.57 after."
                )
            else:
                models.append(RS02_MODELS[self.rs02_position_range_rad])
        return tuple(models)

    def _open(self, models: Sequence[str]) -> None:
        # MotorBridge frees a device only when it is closed, so an earlier connection is closed first; that
        # sends nothing.
        self.disconnect(release=False)
        self.enabled = False
        self.torque_unknown = []
        self._polled_at = dict.fromkeys(MOTOR_NAMES, -math.inf)
        self.motorbridge_controller = MotorBridgeController(channel=self.port)
        for (name, motor_id), model in zip(self.motor_ids.items(), models, strict=True):
            self.motors[name] = self.motorbridge_controller.add_robstride_mit_motor(motor_id, HOST_ID, model)

    def _check_motors(self) -> None:
        run_modes = {
            name: None if self.has_parameters.get(name) is False else self._read_run_mode(name)
            for name in self.motor_names
        }
        self.has_parameters = {name: mode is not None for name, mode in run_modes.items()}
        for name, motor_id in self.motor_ids.items():
            if run_modes[name] not in (None, _RUN_MODE_MIT):
                raise ConnectionError(
                    f"{self.port}: motor {motor_id} is in run mode {run_modes[name]}, not MIT"
                )
            snapshot = self._read_motor(name)
            if snapshot is None:
                raise ConnectionError(f"{self.port}: motor {motor_id} did not answer")
            if not self.has_parameters[name]:
                self._require_legacy_firmware(name, snapshot)
            elif _status(snapshot) != _STATUS_DISABLED:
                raise ConnectionError(
                    f"{self.port}: motor {motor_id} already has torque on; support the arm and cut motor power"
                )

    def read_states(self) -> MotorStates:
        """Return the states of the seven motors.

        Raises:
            ConnectionError: If a motor reports a fault, lost torque, or its feedback or fault word is missing
                or too old.
        """
        with self._lock:
            if self.enabled:
                self._poll_one_fault_word()
                snapshots = self._snapshots()
                check_faults = True
            else:
                for name in self.motor_names:
                    self._read_motor(name)
                snapshots = self._snapshots()
                check_faults = False
            self._check_ages(
                {name: None if s is None else s.feedback_age_s for name, s in snapshots.items()},
                self.feedback_timeout_s,
                "motor feedback",
            )
            if check_faults:
                self._raise_on_fault(snapshots)
            return self._states(snapshots)

    def read_each(self) -> tuple[MotorStates, np.ndarray]:
        """Ask each motor for its fault word, then its feedback, without raising.

        Returns:
            `tuple[MotorStates, np.ndarray]`: The latest states, and a mask of the motors that just answered
            without a fault and, where their firmware reports it, with torque on.
        """
        with self._lock:
            fresh = []
            for name in self.motor_names:
                try:
                    snapshot = self._read_motor(name)
                except Exception:
                    snapshot = None
                fresh.append(
                    snapshot is not None
                    and (not self.has_parameters[name] or _status(snapshot) == _STATUS_ENABLED)
                )
            return self._states(self._snapshots()), np.array(fresh)

    def sample(self) -> tuple[MotorStates, np.ndarray, dict[str, int]]:
        """Return one consistent snapshot of what the motors last sent, without asking them.

        Returns:
            `tuple[MotorStates, np.ndarray, dict[str, int]]`: The latest states, a mask of the motors whose feedback
            is within `feedback_timeout_s`, without a fault and, where their firmware reports it, with torque on,
            and the number of feedback frames received from each motor, to tell new feedback from the cached one.
        """
        with self._lock:
            snapshots = self._snapshots()
            fresh = np.array(
                [
                    self._unfit(name, snapshots[name], None) is None
                    and (
                        not self.has_parameters.get(name, False)
                        or _status(snapshots[name]) == _STATUS_ENABLED
                    )
                    for name in self.motor_names
                ]
            )
            counts = {name: _sequence(snapshots[name]) for name in self.motor_names}
            return self._states(snapshots), fresh, counts

    def enable_torque_at(self, hold: np.ndarray) -> None:
        """Command every motor to hold `hold` with the hold gains, then enable each.

        The commands come first, so a motor left on by another session keeps holding instead of going limp, and
        no motor is enabled unless every motor's reply passes `_require_fit`. Every hold and enable frame, a
        retry included, follows feedback that passes it, and so does the feedback that confirms torque on.
        The shared fault event is checked before each startup hold, enable and retry.

        Raises:
            ValueError: If a hold position is not finite.
            ConnectionError: If a motor doesn't answer or confirm torque on, its feedback isn't fit for torque,
                or `fault_event` is set.
        """
        if not np.all(np.isfinite(hold)):
            raise ValueError(f"Hold positions must be finite, got {hold}")
        with self._lock:
            self._require_connected()
            # Set before enabling, so disable_torque also turns off motors enabled before a failure.
            self.enabled = True
            self.torque_unknown = []
            self._drain()
            commands = {
                name: MitCommand(float(value), 0.0, self.hold_kp[i], self.hold_kd[i], 0.0)
                for i, (name, value) in enumerate(zip(self.motor_names, hold, strict=True))
            }
            for name, command in commands.items():
                if not any(self._send_hold(name, command) for _ in range(_ATTEMPTS)):
                    raise ConnectionError(f"{self.port}: motor {self.motor_ids[name]} did not answer")
                self._require_fit(name, self._snapshot(name), _GRIPPER_ENABLE_TEMPERATURE_C)
            for name, command in commands.items():
                motor_id = self.motor_ids[name]
                snapshot = self._enable(name, command)
                if snapshot is None:
                    raise ConnectionError(f"{self.port}: motor {motor_id} did not confirm torque on")
                if not self.has_parameters[name] and _status(snapshot) != _STATUS_DISABLED:
                    raise ConnectionError(
                        f"{self.port}: motor {motor_id} reports its mode but did not answer the run mode read"
                    )

    def send_mit(self, motor: str, command: MitCommand) -> None:
        """Send one MIT command to a motor and wait, at most `_REPLY_WAIT_S`, for its reply; a gripper command
        is capped to the closing torque limit.

        Raises:
            ValueError: If the command has a NaN or infinite value; it is not sent.
            ConnectionError: If torque is on and the motor's feedback isn't fit for torque; it is not sent.
        """
        with self._lock:
            if self.enabled:
                self._require_fit(motor, self._snapshot(motor), _GRIPPER_MAX_TEMPERATURE_C)
            if motor == self.motor_names[-1]:
                position, kd = self._cap_closing_torque(command)
                command = MitCommand(position, command.velocity, command.kp, kd, command.torque)
            self._send_and_await(motor, command, _REPLY_WAIT_S)

    def send_confirmed(self, commands: dict[str, MitCommand]) -> list[str]:
        """Send each motor its command as it is, even if another motor fails, and return the motors that didn't
        confirm it.

        Each frame goes out only while the motor's feedback is within `feedback_timeout_s`, since the command was
        built from it, and reports no fault. The gripper's warning flag and temperature hold back its command
        unless it has no stiffness, damping or torque: after a fault that command is the one that frees it. A
        motor confirms with replies to this command, not to an earlier frame, that report no fault and, where
        its firmware reports it, torque on.
        """
        with self._lock:
            try:
                self._drain()
            except Exception:
                logger.exception("%s: the bus didn't go quiet before a confirmed command", self.port)
            unconfirmed = []
            for name, command in commands.items():
                try:
                    confirmed = self._confirm(name, command)
                except Exception:
                    logger.exception("%s: could not command %s", self.port, name)
                    confirmed = False
                if not confirmed:
                    unconfirmed.append(name)
            return unconfirmed

    def disable_torque(self) -> None:
        """Send every motor a torque off, even if one fails, and mark torque off once every motor whose firmware
        reports it has confirmed it; the others are listed in `torque_unknown`.

        Raises:
            ConnectionError: If a motor that reports torque state doesn't confirm, or a motor can't be sent the
                torque off; `enabled` then stays `True`.
        """
        with self._lock:
            if not self.enabled or self.motorbridge_controller is None:
                return
            try:
                self._drain()
            except Exception:
                logger.exception("%s: the bus didn't go quiet before torque off", self.port)
            unconfirmed, unknown = [], []
            for name, motor_id in self.motor_ids.items():
                if not self._disable(name):
                    unconfirmed.append(motor_id)
                elif not self.has_parameters[name]:
                    unknown.append(name)
            if unconfirmed:
                raise ConnectionError(f"{self.port}: motors {unconfirmed} did not confirm torque off")
            self.enabled = False
            self.torque_unknown = unknown
            if unknown:
                logger.warning(
                    "%s: sent torque off to %s, whose firmware can't confirm it; check they are limp",
                    self.port,
                    ", ".join(unknown),
                )

    def disconnect(self, release: bool = True) -> None:
        """Close the CAN interface, first disabling torque if `release`; CAN closes even if disabling fails.

        Args:
            release (`bool`, *optional*, defaults to `True`):
                Disable torque first. `False` leaves the motors on their last command.
        """
        with self._lock:
            try:
                if release:
                    self.disable_torque()
            finally:
                for name, motor in self.motors.items():
                    try:
                        motor.close()
                    except Exception:
                        logger.exception("Failed to close Maker Arm motor %s", name)
                self.motors.clear()
                if self.motorbridge_controller is not None:
                    try:
                        # Closing frees the devices without sending anything, so held motors keep holding.
                        self.motorbridge_controller.close()
                    except Exception:
                        logger.exception("Failed to close the Maker Arm's MotorBridge")
                    finally:
                        self.motorbridge_controller = None

    def _require_connected(self) -> "MotorBridgeController":
        if self.motorbridge_controller is None:
            raise RuntimeError(f"{self.port} bus is not connected")
        return self.motorbridge_controller

    def _snapshot(self, name: str) -> Any:
        """The motor's latest feedback, or `None` before its first."""
        self._require_connected().poll_feedback_once()
        return self.motors[name].get_state_snapshot()

    def _snapshots(self) -> dict[str, Any]:
        self._require_connected().poll_feedback_once()
        return {name: self.motors[name].get_state_snapshot() for name in self.motor_names}

    def _fault(self, name: str) -> Any:
        """The motor's latest fault word, or `None` before its first."""
        self._require_connected().poll_feedback_once()
        return self.motors[name].robstride_mit_get_fault()

    def _feedback_count(self, name: str) -> int:
        return _sequence(self._snapshot(name))

    def _fault_count(self, name: str) -> int:
        fault = self._fault(name)
        return 0 if fault is None else int(fault.sequence)

    def _await(self, count: Callable[[str], int], name: str, since: int, timeout_s: float) -> bool:
        """Whether `count(name)` passes `since` within `timeout_s`."""
        deadline = time.monotonic() + timeout_s
        while True:
            if count(name) > since:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(_POLL_S)

    def _counts(self) -> list[int]:
        return [
            count(name) for name in self.motor_names for count in (self._feedback_count, self._fault_count)
        ]

    def _drain(self) -> None:
        """Wait until no frame arrives for `_QUIET_S`: frames counted afterwards answer frames sent afterwards.

        Raises:
            ConnectionError: If the bus doesn't go quiet within `feedback_timeout_s`.
        """
        deadline = time.monotonic() + self.feedback_timeout_s
        counts = self._counts()
        while True:
            time.sleep(_QUIET_S)
            latest = self._counts()
            if latest == counts:
                return
            if time.monotonic() >= deadline:
                raise ConnectionError(f"{self.port}: the bus didn't go quiet; is another program sending?")
            counts = latest

    def _read_run_mode(self, name: str) -> int | None:
        """The motor's run mode, or `None` for firmware without parameter access, which doesn't answer."""
        for _ in range(2):
            mode = self.motors[name].robstride_mit_get_run_mode(_RUN_MODE_TIMEOUT_MS)
            if mode is not None:
                return int(mode)
        return None

    def _read_motor(self, name: str) -> Any:
        """Ask a motor for its fault word without clearing it, then, if it has none, for its feedback.

        Returns:
            The feedback snapshot, or `None` if the motor didn't send any.

        Raises:
            ConnectionError: If the motor doesn't answer the fault query, or reports a fault.
        """
        motor, motor_id = self.motors[name], self.motor_ids[name]
        answered = False
        # The feedback request clears faults, so every try of it comes right after a fault word of zero that
        # answers a query sent after that try's drain.
        for _ in range(_ATTEMPTS):
            self._drain()
            since = self._fault_count(name)
            motor.robstride_mit_request_fault()
            if not self._await(self._fault_count, name, since, _REPLY_TIMEOUT_S):
                continue
            answered = True
            word = int(self._fault(name).fault_word)
            if word:
                raise ConnectionError(f"{self.port}: motor {motor_id} reports fault {word:#010x}")
            since = self._feedback_count(name)
            motor.clear_error()
            if self._await(self._feedback_count, name, since, _REPLY_TIMEOUT_S):
                snapshot = self._snapshot(name)
                if _has_fault(snapshot):
                    raise ConnectionError(f"{self.port}: motor {motor_id} reports a fault")
                return snapshot
        if not answered:
            raise ConnectionError(f"{self.port}: motor {motor_id} did not answer the fault query")
        return None

    def _require_legacy_firmware(self, name: str, snapshot: Any) -> None:
        """Raise unless a motor that didn't report its run mode answers like the firmware that can't: a
        five-byte fault word, and feedback without a status. Otherwise its parameter replies were lost, and
        its torque state would go unchecked."""
        fault, motor_id = self._fault(name), self.motor_ids[name]
        if not getattr(fault, "legacy_format", False) or _status(snapshot) != _STATUS_DISABLED:
            raise ConnectionError(
                f"{self.port}: motor {motor_id} did not answer the run mode read, but its other replies are not "
                "those of firmware without parameter access; check the CAN wiring and that nothing else sends "
                "on this interface"
            )

    def _unfit(self, name: str, snapshot: Any, gripper_temperature_c: float | None) -> str | None:
        """Why a motor's feedback forbids a frame that makes it produce torque, or `None` if it allows one.

        Feedback is unfit if it is missing, older than `feedback_timeout_s` or flags a fault. The gripper motor's
        is also unfit with a warning flag, or a winding at `gripper_temperature_c` or hotter; `None` skips both.
        """
        if snapshot is None:
            return "has sent no feedback"
        if snapshot.feedback_age_s > self.feedback_timeout_s:
            return f"last sent feedback {snapshot.feedback_age_s * 1000:.1f} ms ago"
        if _has_fault(snapshot):
            return "reports a fault"
        if name == self.motor_names[-1] and gripper_temperature_c is not None:
            if int(snapshot.state.fault_code) & _WARNING_FLAG:
                return "(gripper) reports a warning"
            temperature = float(snapshot.state.t_rotor)
            if temperature >= gripper_temperature_c:
                return (
                    f"(gripper) is at {temperature:.1f} °C; it must be below {gripper_temperature_c:.0f} °C"
                )
        return None

    def _require_fit(self, name: str, snapshot: Any, gripper_temperature_c: float | None) -> None:
        """Raise a `ConnectionError` with the reason if `_unfit` gives one."""
        reason = self._unfit(name, snapshot, gripper_temperature_c)
        if reason is not None:
            raise ConnectionError(f"{self.port}: motor {self.motor_ids[name]} {reason}")

    def _require_torque_on_allowed(self, name: str) -> None:
        """Raise unless a frame that turns torque on may go to a motor: no fault is signalled, on this arm or
        the other, and the motor's latest feedback passes `_require_fit` for enabling."""
        if self.fault_event.is_set():
            raise ConnectionError(f"{self.port}: a fault was signalled while turning torque on")
        self._require_fit(name, self._snapshot(name), _GRIPPER_ENABLE_TEMPERATURE_C)

    def _poll_one_fault_word(self) -> None:
        """Ask the motor polled longest ago for its fault word, once it is due."""
        name = min(self.motor_names, key=self._polled_at.__getitem__)
        now = time.monotonic()
        if now - self._polled_at[name] < _FAULT_POLL_S:
            return
        self._polled_at[name] = now
        since = self._fault_count(name)
        self.motors[name].robstride_mit_request_fault()
        self._await(self._fault_count, name, since, _REPLY_WAIT_S)

    def _raise_on_fault(self, snapshots: dict[str, Any]) -> None:
        """Raise if, with torque on, a motor flags a fault, reports a fault word, lost torque, or hasn't reported
        its fault word in time, or if the gripper motor flags a warning or is too hot."""
        fault_ages: dict[str, float | None] = {}
        for name, motor_id in self.motor_ids.items():
            snapshot, fault = snapshots[name], self._fault(name)
            self._require_fit(name, snapshot, _GRIPPER_MAX_TEMPERATURE_C)
            if fault is not None and fault.fault_word:
                raise ConnectionError(f"{self.port}: motor {motor_id} reports fault {fault.fault_word:#010x}")
            if self.has_parameters[name] and _status(snapshot) == _STATUS_DISABLED:
                raise ConnectionError(f"{self.port}: motor {motor_id} unexpectedly has torque off")
            fault_ages[name] = None if fault is None else fault.age_s
        self._check_ages(fault_ages, self._fault_timeout_s, "fault status")

    def _check_ages(self, ages: dict[str, float | None], timeout_s: float, what: str) -> None:
        if any(age is None or age > timeout_s for age in ages.values()):
            details = ", ".join(
                f"{self.motor_ids[name]}: missing"
                if age is None
                else f"{self.motor_ids[name]}: {age * 1000:.1f} ms"
                for name, age in ages.items()
            )
            raise ConnectionError(f"{self.port}: missing or stale {what} ({details})")

    def _send_and_await(self, name: str, command: MitCommand, timeout_s: float) -> bool:
        """Send an MIT command and return whether the motor replied within `timeout_s`.

        Raises:
            ValueError: If the command has a NaN or infinite value; it is not sent.
        """
        fields = (command.position, command.velocity, command.kp, command.kd, command.torque)
        if not all(math.isfinite(value) for value in fields):
            raise ValueError(f"{self.port}: non-finite MIT command for {name}: {command}")
        since = self._feedback_count(name)
        self.motors[name].send_mit(*fields)
        return self._await(self._feedback_count, name, since, timeout_s)

    def _confirm(self, name: str, command: MitCommand) -> bool:
        """Send a command until the motor answers it `_CONFIRMATIONS` times in a row, trying `_ATTEMPTS` times
        more at most; the last reply must report no fault and, where the firmware reports it, torque on. No
        frame goes out once the motor's feedback is unfit; only a command without stiffness, damping and torque
        still goes to a gripper that is hot or flags a warning."""
        frees = command.kp == 0 and command.kd == 0 and command.torque == 0
        gripper_temperature_c = None if frees else _GRIPPER_MAX_TEMPERATURE_C
        confirmations = 0
        for _ in range(_CONFIRMATIONS + _ATTEMPTS):
            if self._unfit(name, self._snapshot(name), gripper_temperature_c) is not None:
                return False
            confirmations = confirmations + 1 if self._send_and_await(name, command, _REPLY_TIMEOUT_S) else 0
            if confirmations == _CONFIRMATIONS:
                snapshot = self._snapshot(name)
                return not _has_fault(snapshot) and (
                    not self.has_parameters[name] or _status(snapshot) == _STATUS_ENABLED
                )
        return False

    def _send_hold(self, name: str, hold: MitCommand) -> bool:
        """Send a hold command to a motor whose latest feedback passes `_require_fit`, and return whether it
        replied.

        Raises:
            ConnectionError: If the motor's feedback isn't fit for torque or `fault_event` is set; the command is
                not sent.
        """
        self._require_torque_on_allowed(name)
        return self._send_and_await(name, hold, _REPLY_TIMEOUT_S)

    def _enable(self, name: str, hold: MitCommand) -> Any:
        """Enable a motor, trying up to `_ATTEMPTS` times, and return the feedback that confirms it, or `None`.

        Every enable frame follows feedback that passes `_require_fit`: the reply to the hold command for the
        first, the reply to the enable before it for a retry. An enable without a reply (MotorBridge's raises)
        leaves nothing to go by, so `hold` is sent again for one; without it the motor gets no further enable.
        The feedback that confirms has to pass too. Firmware that doesn't report torque state confirms with any
        feedback.

        Raises:
            ConnectionError: If the motor's feedback isn't fit for torque or `fault_event` is set.
        """
        for _ in range(_ATTEMPTS):
            self._require_torque_on_allowed(name)
            answered = True
            try:
                self.motors[name].enable()
            except Exception:
                logger.debug("%s: %s did not answer the enable", self.port, name, exc_info=True)
                answered = False
                if not self._send_hold(name, hold):
                    return None
            snapshot = self._snapshot(name)
            self._require_fit(name, snapshot, _GRIPPER_ENABLE_TEMPERATURE_C)
            if _status(snapshot) == _STATUS_ENABLED if self.has_parameters[name] else answered:
                return snapshot
        return None

    def _disable(self, name: str) -> bool:
        """Send a motor torque off, up to `_ATTEMPTS` times, until its feedback reports it; firmware that doesn't
        report torque state confirms with any feedback."""
        for _ in range(_ATTEMPTS):
            try:
                self.motors[name].disable()
                if _status(self._snapshot(name)) == _STATUS_DISABLED:
                    return True
            except Exception:
                logger.debug("%s: %s did not confirm the torque off", self.port, name, exc_info=True)
        return False

    def _cap_closing_torque(self, command: MitCommand) -> tuple[float, float]:
        """Position and damping gain that keep the gripper's closing torque within the limit when the command is
        sent, at the measured position and velocity. Until the next command, the torque rises by kp for each
        radian the gripper is pushed open.

        The motor applies `kp * (position - measured) + kd * (velocity - measured_velocity) + torque`.
        """
        snapshot = self._snapshot(self.motor_names[-1])
        if snapshot is None:
            raise ConnectionError(f"{self.port}: no gripper feedback to cap its closing torque with")
        measured, measured_velocity = float(snapshot.state.pos), float(snapshot.state.vel)
        sign, limit = self.gripper_closing_direction, self.gripper_torque_limit_nm
        position, kp, kd = command.position, command.kp, command.kd
        if sign * kp * (position - measured) > limit:
            kd = _CAPPED_CLOSING_KD  # closing freely, as in the maker-arm SDK
        other = sign * (kd * (command.velocity - measured_velocity) + command.torque)
        if other > limit:
            kd *= limit / other
            other = limit
        if kp > 0 and sign * (position - measured) > (limit - other) / kp:
            position = measured + sign * (limit - other) / kp
        return position, kd

    def _states(self, snapshots: dict[str, Any]) -> MotorStates:
        raw = np.array(
            [
                (0.0, 0.0, 0.0)
                if snapshots[name] is None
                else (snapshots[name].state.pos, snapshots[name].state.vel, snapshots[name].state.torq)
                for name in self.motor_names
            ],
            dtype=float,
        )
        position, velocity, torque = raw.T
        return MotorStates(position=position, velocity=velocity, torque=torque)
