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

"""`MitMotorsBus` of one Maker Arm, over LeRobot's python-can `RobstrideMotorsBus`."""

import logging
import math
import struct
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.robstride import RobstrideMotorsBus
from lerobot.utils.import_utils import _can_available

from ..yam_follower.mit_control import MitCommand, MotorStates

if TYPE_CHECKING or _can_available:
    import can

logger = logging.getLogger(__name__)

# LeRobot RobStride types of motors 1 to 7: O0 is the RS00, O1 the RS02 of shoulder_lift and elbow_flex.
_MOTOR_TYPES = ("O0", "O1", "O1", "O0", "O0", "O0", "O0")
# Motors answer commands on the host ID, and parameter reads on 0x300 + motor ID. Parameter access, mode
# bits and flags need firmware RS00 >= 0.0.3.27 or RS02 >= 0.2.3.32.
_HOST_ID = 0xFD
_PARAM_READ = 0x300
_RUN_MODE_PARAM = 0x7005  # 0 is MIT control
# Commands: six 0xFF bytes, an argument, then the opcode.
_ENABLE = bytes([0xFF] * 7 + [0xFC])
_DISABLE = bytes([0xFF] * 7 + [0xFD])
_FAULT_QUERY = bytes([0xFF] * 6 + [0x00, 0xFB])  # answers the fault word, clears nothing
_STATE_QUERY = bytes([0xFF] * 7 + [0xFB])  # answers feedback, and clears faults
# Feedback byte 6: mode in bits 7-6 and the fault flag in bit 5.
_MODE_DISABLED, _MODE_ENABLED = 0, 2
_FAULT_FLAG = 0x20
_FAULT_POLL_S = 0.25
# Old RobStride firmware garbles back-to-back frames (bit-stuffing errors, the bus goes error-passive): leave at
# least this between any two frames, so each motor's reply fits between requests.
_FRAME_SPACING_S = 200e-6
# All motors answer on the host ID, so two replies on the bus at once collide in their data (bit and stuffing errors).
# With torque on, each command or fault query waits this long at most for its motor's reply before the next frame;
# a reply takes about 0.5 ms.
_REPLY_WAIT_S = 0.002
# Bounds a stalled write; slcan writes over a serial line can take tens of ms under load.
_SEND_TIMEOUT_S = 0.05
_REPLY_TIMEOUT_S = 0.02
_PARAM_TIMEOUT_S = 0.12
_QUIET_S = 0.003
_ATTEMPTS = 3
_DRAIN_TIMEOUT_S = 0.001
# Damping of a gripper command whose closing torque is capped, from the maker-arm SDK.
_CAPPED_CLOSING_KD = 0.02


def _status_word(data: bytes) -> int | None:
    """Fault word of a fault-status reply: five bytes on old firmware, zero-padded to eight on newer firmware;
    `None` for anything else."""
    if len(data) == 5 or (len(data) == 8 and data[5:8] == bytes(3)):
        return int.from_bytes(data[1:5], "little")
    return None


def _is_feedback(data: bytes) -> bool:
    return len(data) == 8 and _status_word(data) is None


def _mode(data: bytes) -> int:
    return data[6] >> 6


def _forget_before(pending: deque[float], oldest: float) -> None:
    while pending and pending[0] < oldest:
        pending.popleft()


class MakerMotorsBus:
    """CAN interface of one Maker Arm, with motor IDs 1 to 7 in `motor_names` order.

    A reply counts as feedback from the time its request was sent. With torque on, the replies to the last
    MIT commands are the feedback of the next `read_states`, and every motor's fault word is polled; with
    torque off, `read_states` asks every motor for its fault word, then its feedback. Before each confirmation
    the bus is drained, and a reply pairs with the oldest unanswered request of its kind; replies carry no tag, so
    one delayed longer than `feedback_timeout_s` can still pass for a newer one. Motors on firmware
    without parameter access report neither their run mode nor whether torque is on, so their torque off is
    never confirmed: `torque_unknown` lists them. The gripper's closing torque is capped when each
    command is sent. One lock serializes every bus access.

    Args:
        port (`str`):
            SocketCAN interface or SLCAN serial port.
        can_interface (`str`):
            python-can interface: `auto`, `socketcan` or `slcan`.
        motor_names (`tuple[str, ...]`):
            Arm joints, then the gripper.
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
    """

    def __init__(
        self,
        port: str,
        can_interface: str,
        motor_names: tuple[str, ...],
        feedback_timeout_s: float,
        gripper_torque_limit_nm: float,
        gripper_closing_direction: int,
        hold_kp: Sequence[float],
        hold_kd: Sequence[float],
        control_frequency: float = 100.0,
    ) -> None:
        self.port = port
        self.can_interface = can_interface
        self.motor_names = motor_names
        self.feedback_timeout_s = feedback_timeout_s
        self.gripper_torque_limit_nm = gripper_torque_limit_nm
        self.gripper_closing_direction = gripper_closing_direction
        self.hold_kp = list(hold_kp)
        self.hold_kd = list(hold_kd)
        # One fault query per control tick, so each motor's comes every `_FAULT_POLL_S` or every len(motors) ticks;
        # a fault word may be missing for one round before it counts as stale.
        self._status_timeout_s = (
            2 * max(_FAULT_POLL_S, len(motor_names) / control_frequency) + feedback_timeout_s
        )
        self.motor_ids = dict(zip(motor_names, range(1, len(motor_names) + 1), strict=True))
        self.robstride_bus: RobstrideMotorsBus | None = None
        self.enabled = False
        # Motors whose firmware has parameter access and reports its mode.
        self.has_parameters: dict[str, bool] = {}
        # Motors sent a torque off that their firmware can't confirm.
        self.torque_unknown: list[str] = []
        self._lock = threading.RLock()
        self._reset_state()

    @property
    def legacy_motors(self) -> list[str]:
        """Motors whose firmware reports neither its run mode nor whether torque is on."""
        return [name for name, supported in self.has_parameters.items() if not supported]

    def _reset_state(self) -> None:
        self._feedback_at: dict[str, float] = {}
        self._fault_checked_at: dict[str, float] = {}
        self._modes: dict[str, int] = {}
        self._replies = dict.fromkeys(self.motor_names, 0)
        # Send time of the request each motor's last feedback answered.
        self._answered_at = dict.fromkeys(self.motor_names, -math.inf)
        # Send times of requests not yet answered: feedback requests, and fault queries.
        self._pending = {name: deque[float]() for name in self.motor_names}
        self._pending_status = {name: deque[float]() for name in self.motor_names}
        self._polled_at = dict.fromkeys(self.motor_names, -math.inf)
        self._status_replies = dict.fromkeys(self.motor_names, 0)
        # A fault reported while waiting for a reply, raised by the next read_states.
        self._deferred_fault: ConnectionError | None = None
        self._last_send = -math.inf
        # CAN error frames received since connect (SocketCAN delivers them).
        self.error_frames = 0

    def connect(self) -> None:
        """Open the CAN interface, then check every motor without clearing its faults.

        Raises:
            ConnectionError: If a motor doesn't answer, reports a fault, isn't in MIT mode, or reports torque on.
        """
        with self._lock:
            self.enabled = False
            self.torque_unknown = []
            self._reset_state()
            motors = {
                name: Motor(motor_id, model, MotorNormMode.DEGREES, motor_type_str=model, recv_id=motor_id)
                for (name, motor_id), model in zip(self.motor_ids.items(), _MOTOR_TYPES, strict=True)
            }
            bus = RobstrideMotorsBus(
                self.port, motors, can_interface=self.can_interface, use_can_fd=False, data_bitrate=None
            )
            try:
                # The bus's handshake would clear the motors' faults.
                bus.connect(handshake=False)
                self.robstride_bus = bus
                run_modes = self._read_run_modes()
                self.has_parameters = {name: mode is not None for name, mode in run_modes.items()}
                for name, motor_id in self.motor_ids.items():
                    if run_modes[name] not in (None, 0):
                        raise ConnectionError(
                            f"{self.port}: motor {motor_id} is in run mode {run_modes[name]}, not MIT"
                        )
                    reply = self._read_motor(name)
                    if reply is None:
                        raise ConnectionError(f"{self.port}: motor {motor_id} did not answer")
                    if self.has_parameters[name] and _mode(reply) != _MODE_DISABLED:
                        raise ConnectionError(
                            f"{self.port}: motor {motor_id} already has torque on; support the arm and cut motor "
                            "power"
                        )
            except BaseException:
                self._close_interface(bus)
                raise

    def read_states(self) -> MotorStates:
        """Return the raw states of the seven motors.

        Raises:
            ConnectionError: If a motor reports a fault, or its feedback or fault word is missing or too old.
        """
        with self._lock:
            if self.enabled:
                if self._deferred_fault is not None:
                    fault, self._deferred_fault = self._deferred_fault, None
                    raise fault
                self._drop_lost_requests()
                self._drain()
                now = time.monotonic()
                name = min(self.motor_names, key=self._polled_at.__getitem__)
                if now - self._polled_at[name] >= _FAULT_POLL_S:
                    self._polled_at[name] = now
                    self._send(self.motor_ids[name], _FAULT_QUERY)
                    self._pending_status[name].append(now)
                    self._await_reply(self._status_replies, name)
            else:
                for name in self.motor_names:
                    self._read_motor(name)
            self._drop_lost_requests()
            self._check_age(self._feedback_at, self.feedback_timeout_s, "motor feedback")
            self._check_age(self._fault_checked_at, self._status_timeout_s, "fault status")
            return self._states()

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
                    reply = self._read_motor(name)
                except Exception:
                    reply = None
                fresh.append(
                    reply is not None and (not self.has_parameters[name] or _mode(reply) == _MODE_ENABLED)
                )
            return self._states(), np.array(fresh)

    def enable_torque_at(self, hold: np.ndarray) -> None:
        """Command each motor to hold `hold` with the hold gains, then enable it.

        The command comes first, so a motor left on by another session keeps holding instead of going limp.

        Raises:
            ValueError: If a hold position is not finite.
            ConnectionError: If a motor doesn't confirm torque on, or reports a fault.
        """
        if not np.all(np.isfinite(hold)):
            raise ValueError(f"Hold positions must be finite, got {hold}")
        with self._lock:
            # Set before enabling, so disable_torque also turns off motors enabled before a failure.
            self.enabled = True
            self.torque_unknown = []
            for i, ((name, motor_id), value) in enumerate(zip(self.motor_ids.items(), hold, strict=True)):
                hold_command = MitCommand(float(value), 0.0, self.hold_kp[i], self.hold_kd[i], 0.0)
                if self._request_feedback(name, self._frame(name, hold_command)) is None:
                    raise ConnectionError(f"{self.port}: motor {motor_id} did not answer")
                for _ in range(_ATTEMPTS):
                    reply = self._request_feedback(name, _ENABLE)
                    if reply is not None and (_mode(reply) == _MODE_ENABLED or not self.has_parameters[name]):
                        break
                else:
                    raise ConnectionError(f"{self.port}: motor {motor_id} did not confirm torque on")
                if not self.has_parameters[name] and _mode(reply) != _MODE_DISABLED:
                    raise ConnectionError(
                        f"{self.port}: motor {motor_id} reports its mode but did not answer the run mode read"
                    )

    def send_mit(self, motor: str, command: MitCommand) -> None:
        """Send one MIT command to a motor; a gripper command is capped to the closing torque limit.

        Raises:
            ValueError: If the command has a NaN or infinite value.
        """
        with self._lock:
            if motor == self.motor_names[-1]:
                position, kd = self._cap_closing_torque(command)
                command = MitCommand(position, command.velocity, command.kp, kd, command.torque)
            self._send(self.motor_ids[motor], self._frame(motor, command))
            self._pending[motor].append(time.monotonic())
            self._await_reply(self._replies, motor)

    def send_confirmed(self, commands: dict[str, MitCommand]) -> list[str]:
        """Send each motor its command as it is, even if another motor fails, and return the motors that didn't
        confirm it.

        A motor is skipped if its feedback is older than `feedback_timeout_s` by then, since the command was built
        from it. It confirms with feedback answering this command, not an earlier request, and, where its
        firmware reports it, with torque on.
        """
        with self._lock:
            unconfirmed = []
            for name, command in commands.items():
                try:
                    self._quiet()
                    self._drop_lost_requests()
                    fresh = (
                        time.monotonic() - self._feedback_at.get(name, -math.inf) <= self.feedback_timeout_s
                    )
                    confirmed = fresh and self._confirm(name, self._frame(name, command))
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
            ConnectionError: If a motor with mode reporting doesn't confirm, or a motor can't be sent the torque
                off; `enabled` then stays `True`.
        """
        with self._lock:
            if not self.enabled or self.robstride_bus is None:
                return
            unconfirmed, unknown = [], []
            for name, motor_id in self.motor_ids.items():
                try:
                    self._quiet()
                    confirmed = False
                    for _ in range(_ATTEMPTS):
                        reply = self._request(motor_id, _DISABLE, self._pending[name])
                        if reply is not None and _is_feedback(reply) and _mode(reply) == _MODE_DISABLED:
                            confirmed = True
                            break
                except Exception:
                    logger.exception("%s: could not send torque off to motor %s", self.port, motor_id)
                    unconfirmed.append(motor_id)
                    continue
                if not self.has_parameters[name]:
                    unknown.append(name)
                elif not confirmed:
                    unconfirmed.append(motor_id)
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

    def confirm_torque_off(self) -> bool:
        """Whether every motor answers, without a fault, that its torque is off; never for firmware that doesn't
        report it."""
        with self._lock:
            for name in self.motor_names:
                reply = self._read_motor(name)
                if reply is None or not self.has_parameters[name] or _mode(reply) != _MODE_DISABLED:
                    return False
            return True

    def sample(self) -> tuple[MotorStates, np.ndarray, dict[str, int]]:
        """Return one consistent snapshot of what the motors last sent, without asking them.

        Returns:
            `tuple[MotorStates, np.ndarray, dict[str, int]]`: The latest states, a mask of the motors whose feedback
            is within `feedback_timeout_s` and, where their firmware reports it, with torque on, and the number of
            replies each motor has sent to requests, to tell a new reply from the cached one.
        """
        with self._lock:
            now = time.monotonic()
            fresh = np.array(
                [
                    now - self._feedback_at.get(name, -math.inf) <= self.feedback_timeout_s
                    and (not self.has_parameters.get(name, False) or self._modes.get(name) == _MODE_ENABLED)
                    for name in self.motor_names
                ]
            )
            return self._states(), fresh, dict(self._replies)

    def set_zero_position(self) -> None:
        """Make the present position every motor's zero; the motors store it."""
        with self._lock:
            self._require_connected().set_zero_position()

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
                if self.robstride_bus is not None:
                    self._close_interface(self.robstride_bus)

    def _close_interface(self, bus: RobstrideMotorsBus) -> None:
        try:
            if bus.canbus is not None:
                bus.canbus.shutdown()
        except Exception:
            logger.exception("Failed to close the Maker Arm CAN interface %s", self.port)
        finally:
            bus.canbus = None
            bus._is_connected = False
            self.robstride_bus = None

    def _require_connected(self) -> RobstrideMotorsBus:
        if self.robstride_bus is None:
            raise RuntimeError(f"{self.port} bus is not connected")
        return self.robstride_bus

    def _states(self) -> MotorStates:
        states = [self._require_connected()._last_known_states[name] for name in self.motor_names]
        return MotorStates(
            position=np.radians([state["position"] for state in states]),
            velocity=np.radians([state["velocity"] for state in states]),
            torque=np.asarray([state["torque"] for state in states], dtype=float),
        )

    def _drain(self, raise_faults: bool = True) -> None:
        for msg in self._require_connected()._recv_all_messages_until_quiet(timeout=_DRAIN_TIMEOUT_S):
            if self._is_error_frame(msg):
                continue
            if msg.arbitration_id == _HOST_ID:
                self._accept(bytes(msg.data), raise_faults)

    def _quiet(self) -> None:
        """Read and store every reply in flight, until the bus has been quiet for `_QUIET_S`, so a late reply
        can't answer the next request."""
        for msg in self._require_connected()._recv_all_messages_until_quiet(timeout=_QUIET_S):
            if self._is_error_frame(msg):
                continue
            if msg.arbitration_id == _HOST_ID:
                self._accept(bytes(msg.data), raise_faults=False)

    def _await_reply(self, counts: dict[str, int], name: str) -> None:
        """Store replies until `counts[name]` grows or `_REPLY_WAIT_S` passes; a fault waits for read_states."""
        # Pair replies only with requests still in time, as read_states does.
        self._drop_lost_requests()
        before = counts[name]
        canbus = self._require_connected()._bus()
        deadline = time.monotonic() + _REPLY_WAIT_S
        while counts[name] == before and (remaining := deadline - time.monotonic()) > 0:
            msg = canbus.recv(timeout=min(remaining, 0.0005))
            if msg is None or self._is_error_frame(msg) or msg.arbitration_id != _HOST_ID:
                continue
            try:
                self._accept(bytes(msg.data))
            except ConnectionError as fault:
                if self._deferred_fault is None:
                    self._deferred_fault = fault

    def _is_error_frame(self, msg: Any) -> bool:
        if getattr(msg, "is_error_frame", False):
            self.error_frames += 1
            return True
        return False

    def _drop_lost_requests(self) -> None:
        """Forget requests unanswered for longer than the feedback timeout."""
        now = time.monotonic()
        for pending in (*self._pending.values(), *self._pending_status.values()):
            _forget_before(pending, now - self.feedback_timeout_s)

    def _check_age(self, times: dict[str, float], timeout_s: float, what: str) -> None:
        now = time.monotonic()
        ages = {name: now - times.get(name, -math.inf) for name in self.motor_names}
        if any(age > timeout_s for age in ages.values()):
            details = ", ".join(
                f"{self.motor_ids[name]}: missing"
                if math.isinf(age)
                else f"{self.motor_ids[name]}: {age * 1000:.1f} ms"
                for name, age in ages.items()
            )
            errors = f"; {self.error_frames} CAN error frames since connect" if self.error_frames else ""
            raise ConnectionError(f"{self.port}: missing or stale {what} ({details}){errors}")

    def _frame(self, motor: str, command: MitCommand) -> bytes:
        """Encode an MIT command for a motor; raise `ValueError` if it has a NaN or infinite value."""
        fields = (command.position, command.velocity, command.kp, command.kd, command.torque)
        if not all(math.isfinite(value) for value in fields):
            raise ValueError(f"MIT commands must be finite, got {command}")
        bus = self._require_connected()
        return bytes(
            bus._encode_mit_packet(
                bus._motor_types[motor],
                command.kp,
                command.kd,
                math.degrees(command.position),
                math.degrees(command.velocity),
                command.torque,
            )
        )

    def _cap_closing_torque(self, command: MitCommand) -> tuple[float, float]:
        """Position and damping gain that keep the gripper's closing torque within the limit when the command is
        sent, at the measured position and velocity. Until the next command, the torque rises by kp for each
        radian the gripper is pushed open.

        The motor applies `kp * (position - measured) + kd * (velocity - measured_velocity) + torque`.
        """
        state = self._require_connected()._last_known_states[self.motor_names[-1]]
        measured, measured_velocity = math.radians(state["position"]), math.radians(state["velocity"])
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

    def _send(self, arbitration_id: int, data: bytes) -> None:
        message = can.Message(arbitration_id=arbitration_id, data=list(data), is_extended_id=False)
        while time.perf_counter() - self._last_send < _FRAME_SPACING_S:
            pass
        try:
            self._require_connected()._bus().send(message, timeout=_SEND_TIMEOUT_S)
        finally:
            self._last_send = time.perf_counter()

    def _receive(self, match: Callable[[Any], bool], timeout_s: float) -> bytes | None:
        """Return the data of the first received frame that `match` accepts, or `None` after the timeout."""
        canbus = self._require_connected()._bus()
        deadline = time.monotonic() + timeout_s
        while (remaining := deadline - time.monotonic()) > 0:
            msg = canbus.recv(timeout=min(remaining, 0.001))
            if msg is not None and not self._is_error_frame(msg) and match(msg):
                return bytes(msg.data)
        return None

    def _request(
        self, motor_id: int, frame: bytes, pending: deque[float], attempts: int = _ATTEMPTS
    ) -> bytes | None:
        """Send a command to a motor and return its reply, trying up to `attempts` times."""
        _forget_before(pending, time.monotonic() - self.feedback_timeout_s)
        for _ in range(attempts):
            self._send(motor_id, frame)
            pending.append(time.monotonic())
            reply = self._receive(
                lambda msg: msg.arbitration_id == _HOST_ID and len(msg.data) > 0 and msg.data[0] == motor_id,
                _REPLY_TIMEOUT_S,
            )
            if reply is not None:
                return reply
        return None

    def _confirm(self, name: str, frame: bytes) -> bool:
        """Send a command until the motor answers it with feedback, trying up to `_ATTEMPTS` times.

        Replies pair with requests in order, so a late reply to an earlier request answers that request instead;
        requests older than `feedback_timeout_s` count as lost.
        """
        motor_id = self.motor_ids[name]
        _forget_before(self._pending[name], time.monotonic() - self.feedback_timeout_s)
        first_sent_at = None
        for _ in range(_ATTEMPTS):
            sent_at = time.monotonic()
            first_sent_at = first_sent_at or sent_at
            self._send(motor_id, frame)
            self._pending[name].append(sent_at)
            deadline = sent_at + _REPLY_TIMEOUT_S
            while (
                reply := self._receive(
                    lambda msg: msg.arbitration_id == _HOST_ID
                    and len(msg.data) > 0
                    and msg.data[0] == motor_id,
                    deadline - time.monotonic(),
                )
            ) is not None:
                if self._accept(reply, raise_faults=False) and self._answered_at[name] >= first_sent_at:
                    return not self.has_parameters[name] or _mode(reply) == _MODE_ENABLED
        return False

    def _request_feedback(self, name: str, frame: bytes) -> bytes | None:
        """Send a command and return the motor's feedback in reply; raise if it reports a fault."""
        reply = self._request(self.motor_ids[name], frame, self._pending[name])
        if reply is None or not self._accept(reply):
            return None
        return reply

    def _read_motor(self, name: str) -> bytes | None:
        """Ask a motor for its fault word without clearing it, then, if it has none, for its feedback.

        Returns:
            `bytes | None`: The feedback, or `None` if the motor didn't send any.

        Raises:
            ConnectionError: If the motor doesn't answer the fault query, or reports a fault.
        """
        motor_id = self.motor_ids[name]
        answered = False
        # The state query clears faults, so every try of it comes right after a fault word answering a query sent
        # after that try's drain.
        for _ in range(_ATTEMPTS):
            self._quiet()
            drained_at = time.monotonic()
            _forget_before(self._pending_status[name], drained_at)
            status = self._request(motor_id, _FAULT_QUERY, self._pending_status[name])
            if status is None or _status_word(status) is None:
                continue
            self._accept(status)
            if self._fault_checked_at.get(name, -math.inf) < drained_at:
                continue
            answered = True
            reply = self._request(motor_id, _STATE_QUERY, self._pending[name], attempts=1)
            if reply is not None and self._accept(reply):
                return reply
        if not answered:
            raise ConnectionError(f"{self.port}: motor {motor_id} did not answer the fault query")
        return None

    def _read_run_modes(self) -> dict[str, int | None]:
        """Read every motor's run mode at once; `None` for firmware without parameter access, which doesn't
        answer."""
        modes: dict[str, int | None] = dict.fromkeys(self.motor_names)
        canbus = self._require_connected()._bus()
        for _ in range(2):
            missing = {self.motor_ids[name]: name for name, mode in modes.items() if mode is None}
            for motor_id in missing:
                self._send(_PARAM_READ | motor_id, struct.pack("<H6x", _RUN_MODE_PARAM))
            deadline = time.monotonic() + _PARAM_TIMEOUT_S
            while missing and (remaining := deadline - time.monotonic()) > 0:
                msg = canbus.recv(timeout=min(remaining, 0.001))
                if msg is None or self._is_error_frame(msg) or len(msg.data) != 8:
                    continue
                if msg.arbitration_id & 0xF00 != _PARAM_READ:
                    continue
                data = bytes(msg.data)
                name = missing.get(msg.arbitration_id & 0xFF)
                if name is not None and struct.unpack_from("<H", data)[0] == _RUN_MODE_PARAM:
                    modes[name] = data[4]
                    del missing[msg.arbitration_id & 0xFF]
        return modes

    def _accept(self, data: bytes, raise_faults: bool = True) -> bool:
        """Store a reply, and whether it is feedback without a fault; a fault raises unless `raise_faults` is
        `False`. Replies in neither format are ignored."""
        names = {motor_id: name for name, motor_id in self.motor_ids.items()}
        if not data or data[0] not in names:
            return False
        name, motor_id = names[data[0]], data[0]
        word = _status_word(data)
        if word is not None:
            self._status_replies[name] += 1
            # A fault answers too: it pairs with its request either way.
            asked_at = self._pending_status[name].popleft() if self._pending_status[name] else None
            if word and raise_faults:
                raise ConnectionError(f"{self.port}: motor {motor_id} reports fault {word:#010x}")
            if not word and asked_at is not None:
                self._fault_checked_at[name] = asked_at
            return False
        if not _is_feedback(data):
            return False
        asked_at = self._pending[name].popleft() if self._pending[name] else None
        if data[6] & _FAULT_FLAG:
            if raise_faults:
                raise ConnectionError(f"{self.port}: motor {motor_id} reports a fault")
            return False
        self._require_connected()._decode_motor_state(data)
        self._modes[name] = _mode(data)
        if asked_at is not None:
            self._answered_at[name] = self._feedback_at[name] = asked_at
            self._replies[name] += 1
        return True
