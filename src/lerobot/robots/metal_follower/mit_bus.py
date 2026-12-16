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

"""`MitMotorsBus` of the Metal arm's seven motors, over MotorBridge."""

import logging
import math
import threading
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from lerobot.utils.import_utils import _motorbridge_available

from ..yam_follower.mit_control import MitCommand, MotorStates
from .config_metal_follower import MOTOR_NAMES

if TYPE_CHECKING or _motorbridge_available:
    from motorbridge import Controller as MotorBridgeController

logger = logging.getLogger(__name__)

# Send IDs 1 to 7; each motor answers on its ID + 0x10.
MOTOR_IDS = range(1, len(MOTOR_NAMES) + 1)
FEEDBACK_ID_OFFSET = 0x10
# MIT ranges of Metal's motors, in motor order: position in radians, velocity in radians per second and torque
# in newton-metres.
_JLO, _J2, _JHI = (6.28, 10.0, 30.0), (6.28, 10.0, 120.0), (6.28, 30.0, 20.0)
MOTOR_RANGES = (_JLO, _J2, _JLO, _JLO, _JHI, _JHI, _JHI)
# MotorBridge's Damiao catalog has no model with Metal's ranges, so every motor is added as this stock model.
# MIT values map linearly onto a model's ranges, so scaling them by the ratio of the ranges gives Metal's frames.
MOTORBRIDGE_MODEL = "4340"
_MOTORBRIDGE_RANGES = (12.5, 10.0, 28.0)
_SCALE = np.array(MOTOR_RANGES) / _MOTORBRIDGE_RANGES
# Damiao status code of a motor's feedback: 0 disabled, 1 enabled, 8 to 14 a fault.
_STATUS_DISABLED = 0
_STATUS_ENABLED = 1
_STATUS_OK = (_STATUS_DISABLED, _STATUS_ENABLED)
_STATUS_KNOWN = (*_STATUS_OK, *range(0x8, 0xF))
# Silence that marks the end of the replies to earlier frames, before a command whose reply must be told apart
# from them.
_QUIET_S = 0.003
# MotorBridge's receiver thread can hold one frame it took off the socket before a drain ended and publish it
# afterwards, so one new frame from a motor doesn't prove a reply: a confirmation needs two in a row.
_CONFIRMATIONS = 2
# Longest wait for the replies to one round of frames.
_REPLY_WAIT_S = 0.01
_POLL_S = 0.0005


def _sequence(snapshot: Any) -> int:
    """Number of feedback frames received from a motor, from its MotorBridge snapshot."""
    return 0 if snapshot is None else int(snapshot.feedback_sequence)


def _status(snapshot: Any) -> int | None:
    return None if snapshot is None else int(snapshot.state.status_code)


class MetalMotorsBus:
    """CAN interface of one Metal arm for `MitController`, in radians.

    MotorBridge sends the frames, decodes motor states and reports how long ago each motor's feedback arrived
    and how many feedback frames it has sent. `read_states` raises if a motor reports a fault or hasn't answered
    within `feedback_timeout_s`. Enabling and disabling torque wait until every motor's status confirms it, in
    feedback that arrived after the replies to earlier frames. Commands are buffered and sent together when the
    gripper's, the last of each control cycle, arrives. One lock serializes every bus access.

    Args:
        port (`str`):
            SocketCAN interface.
        feedback_timeout_s (`float`):
            Maximum age of each motor's feedback.
        hold_kp (`np.ndarray`):
            Position gains of the arm joints' hold sent before enabling torque.
        hold_kd (`np.ndarray`):
            Damping gains of that hold.
    """

    motor_names: tuple[str, ...] = MOTOR_NAMES

    def __init__(
        self, port: str | None, feedback_timeout_s: float, hold_kp: np.ndarray, hold_kd: np.ndarray
    ) -> None:
        self.port = port
        self.feedback_timeout_s = feedback_timeout_s
        self.hold_kp, self.hold_kd = hold_kp, hold_kd
        self.motorbridge_controller: MotorBridgeController | None = None
        self.motors: dict[str, Any] = {}
        self.enabled = False
        self._pending: dict[str, MitCommand] = {}
        self._received = dict.fromkeys(MOTOR_NAMES, 0)
        self._enabled_at = 0.0
        self._lock = threading.RLock()

    def connect(self) -> None:
        """Open the MotorBridge devices and check that torque is off; only feedback requests are sent.

        Raises:
            ConnectionError: If a motor doesn't answer, reports a fault or already has torque on.
        """
        with self._lock:
            # MotorBridge frees a device only when it is closed, so an earlier connection is closed first and a
            # failed one before raising; neither sends anything.
            self.disconnect(release=False)
            self.enabled = False
            self._pending.clear()
            try:
                self.motorbridge_controller = MotorBridgeController(channel=self.port)
                for motor_id, name in zip(MOTOR_IDS, self.motor_names, strict=True):
                    self.motors[name] = self.motorbridge_controller.add_damiao_motor(
                        motor_id, motor_id + FEEDBACK_ID_OFFSET, MOTORBRIDGE_MODEL
                    )
                snapshots = self._refresh_until_fresh()
                holding = [
                    motor_id
                    for motor_id, name in zip(MOTOR_IDS, self.motor_names, strict=True)
                    if _status(snapshots[name]) == _STATUS_ENABLED
                ]
                if holding:
                    raise ConnectionError(
                        f"{self.port}: motors {holding} already have torque on; nothing was sent to them. Support "
                        "the arm and cut motor power"
                    )
            except BaseException:
                self.disconnect(release=False)
                raise

    def read_states(self) -> MotorStates:
        """Refresh every motor's state, retrying until all are fresh or `feedback_timeout_s` passes.

        Raises:
            ConnectionError: If a motor reports a fault, has no fresh feedback or was disabled unexpectedly.
        """
        with self._lock:
            snapshots = self._refresh_until_fresh()
            if self.enabled and time.monotonic() - self._enabled_at > self.feedback_timeout_s:
                for motor_id, name in zip(MOTOR_IDS, self.motor_names, strict=True):
                    if _status(snapshots[name]) == _STATUS_DISABLED:
                        raise ConnectionError(f"{self.port}: motor {motor_id} unexpectedly disabled")
            return self._states(snapshots)

    def read_fresh(self) -> tuple[MotorStates, np.ndarray, np.ndarray]:
        """Refresh once, without raising on stale feedback or a fault.

        Returns:
            `tuple[MotorStates, np.ndarray, np.ndarray]`: The latest states, a mask of the motors that answered
            within `feedback_timeout_s` without a fault, and a mask of those with torque on.
        """
        with self._lock:
            snapshots = self._refresh()
            fresh = self._fresh(snapshots)
            enabled = fresh & np.array(
                [_status(snapshots[name]) == _STATUS_ENABLED for name in self.motor_names]
            )
            return self._states(snapshots), fresh, enabled

    def sample(self) -> tuple[MotorStates, np.ndarray, dict[str, int]]:
        """Refresh once, without raising on stale feedback or a fault, and return one consistent snapshot.

        Returns:
            `tuple[MotorStates, np.ndarray, dict[str, int]]`: The latest states, a mask of the motors that answered
            within `feedback_timeout_s` without a fault, and the number of feedback frames received from each
            motor, to tell new feedback from the cached one.
        """
        with self._lock:
            snapshots = self._refresh()
            counts = {name: _sequence(snapshots[name]) for name in self.motor_names}
            return self._states(snapshots), self._fresh(snapshots), counts

    def enable_torque_at(self, hold: np.ndarray) -> None:
        """`preload` the `hold` motor positions, then `enable`."""
        with self._lock:
            self.preload(hold)
            self.enable()

    def preload(self, hold: np.ndarray) -> None:
        """Command, with torque still off, a stiff hold of the arm joints at the `hold` motor positions and a limp
        gripper; every motor must confirm. A link lost during the enable then leaves the arm holding.

        Raises:
            ConnectionError: If a motor doesn't confirm.
        """
        with self._lock:
            commands = {
                name: MitCommand(float(value), 0.0, float(kp), float(kd), 0.0)
                for name, value, kp, kd in zip(
                    self.motor_names[:-1], hold[:-1], self.hold_kp, self.hold_kd, strict=True
                )
            }
            commands[self.motor_names[-1]] = MitCommand(float(hold[-1]), 0.0, 0.0, 0.0, 0.0)
            if unconfirmed := self.send_confirmed(commands, enabled=False):
                raise ConnectionError(
                    f"{self.port}: {', '.join(unconfirmed)} did not confirm the hold before enabling"
                )

    def enable(self) -> None:
        """Enable torque and wait for every motor to confirm.

        Raises:
            ConnectionError: If a motor doesn't confirm.
        """
        with self._lock:
            motorbridge_controller = self._require_connected()
            since = self._drain()
            # Set before enabling, so disable_torque also turns off motors enabled by a failed enable.
            self.enabled = True
            motorbridge_controller.enable_all()
            self._confirm_torque(True, since)
            self._enabled_at = time.monotonic()

    def send_mit(self, motor: str, command: MitCommand) -> None:
        """Buffer one MIT command, and send the cycle's commands once the gripper's arrives.

        Raises:
            ValueError: If a field of a buffered command is NaN or infinite; nothing is sent then.
        """
        with self._lock:
            self._require_connected()
            self._pending[motor] = command
            if motor != self.motor_names[-1]:
                return
            commands, self._pending = self._pending, {}
            self._send_all(commands)

    def send_confirmed(self, commands: dict[str, MitCommand], enabled: bool) -> list[str]:
        """Send commands and return the motors that didn't reply to them with torque `enabled`.

        Raises:
            ValueError: If a field of a command is NaN or infinite; nothing is sent then.
        """
        with self._lock:
            self._require_connected()
            self._pending.clear()
            expected = _STATUS_ENABLED if enabled else _STATUS_DISABLED
            since = self._drain()
            unconfirmed: set[str] = set()
            for _ in range(_CONFIRMATIONS):
                self._send_all(commands)
                snapshots = self._await_feedback(list(commands), since)
                unconfirmed.update(
                    name
                    for name in commands
                    if _sequence(snapshots[name]) <= since[name] or _status(snapshots[name]) != expected
                )
                since = dict(self._received)
            return [name for name in commands if name in unconfirmed]

    def disable_torque(self) -> None:
        """Disable torque if enabled, once every motor confirms it. Callers decide whether the arm may drop.

        Raises:
            ConnectionError: If a motor doesn't confirm; `enabled` then stays `True`.
        """
        with self._lock:
            if not self.enabled or self.motorbridge_controller is None:
                return
            self._pending.clear()
            since = self._drain()
            self.motorbridge_controller.disable_all()
            self._confirm_torque(False, since)
            self.enabled = False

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
                        logger.exception("Failed to close Metal motor %s", name)
                self.motors.clear()
                if self.motorbridge_controller is not None:
                    try:
                        # Closing frees the devices without sending anything, so held motors keep holding.
                        self.motorbridge_controller.close()
                    except Exception:
                        logger.exception("Failed to close Metal MotorBridge")
                    finally:
                        self.motorbridge_controller = None

    def _require_connected(self) -> "MotorBridgeController":
        if self.motorbridge_controller is None:
            raise RuntimeError(f"{self.port} bus is not connected")
        return self.motorbridge_controller

    def _send_all(self, commands: dict[str, MitCommand]) -> None:
        """Send MIT commands, after checking that every field of every one is finite."""
        for name, command in commands.items():
            fields = (command.position, command.velocity, command.kp, command.kd, command.torque)
            if not all(math.isfinite(value) for value in fields):
                raise ValueError(f"{self.port}: non-finite MIT command for {name}: {command}")
        for name, command in commands.items():
            position, velocity, torque = _SCALE[self.motor_names.index(name)]
            self.motors[name].send_mit(
                command.position / position,
                command.velocity / velocity,
                command.kp,
                command.kd,
                command.torque / torque,
            )

    def _snapshots(self) -> dict[str, Any]:
        """Each motor's latest feedback, or `None` for a motor without a state frame of its own."""
        self._require_connected().poll_feedback_once()
        snapshots = {}
        for motor_id, name in zip(MOTOR_IDS, self.motor_names, strict=True):
            snapshot = self.motors[name].get_state_snapshot()
            self._received[name] = _sequence(snapshot)
            # MotorBridge gives a motor any frame with either its feedback ID or its ID in the payload, so a
            # frame of another sender can replace the motor's state.
            if snapshot is not None and (
                snapshot.state.arbitration_id != motor_id + FEEDBACK_ID_OFFSET
                or snapshot.state.can_id != motor_id
                or snapshot.state.status_code not in _STATUS_KNOWN
            ):
                snapshot = None
            snapshots[name] = snapshot
        return snapshots

    def _sequences(self) -> dict[str, int]:
        """Number of frames MotorBridge has taken as each motor's feedback, the motor's own or not."""
        self._snapshots()
        return dict(self._received)

    def _await_feedback(self, names: list[str], since: dict[str, int]) -> dict[str, Any]:
        """Poll until every motor in `names` has sent feedback after `since`, or `_REPLY_WAIT_S` passes."""
        deadline = time.monotonic() + _REPLY_WAIT_S
        while True:
            snapshots = self._snapshots()
            if all(_sequence(snapshots[name]) > since[name] for name in names):
                return snapshots
            if time.monotonic() >= deadline:
                return snapshots
            time.sleep(_POLL_S)

    def _refresh(self) -> dict[str, Any]:
        """Request feedback from every motor and wait for it, at most `_REPLY_WAIT_S`."""
        since = self._sequences()
        for motor in self.motors.values():
            motor.request_feedback()
        return self._await_feedback(list(self.motor_names), since)

    def _refresh_until_fresh(self) -> dict[str, Any]:
        """Refresh until every motor answered within `feedback_timeout_s`, without a fault."""
        deadline = time.monotonic() + self.feedback_timeout_s
        while True:
            snapshots = self._refresh()
            for motor_id, name in zip(MOTOR_IDS, self.motor_names, strict=True):
                status = _status(snapshots[name])
                if status is not None and status not in _STATUS_OK:
                    raise ConnectionError(f"{self.port}: motor {motor_id} fault {status:#x}")
            if all(
                snapshot is not None and snapshot.feedback_age_s <= self.feedback_timeout_s
                for snapshot in snapshots.values()
            ):
                return snapshots
            if time.monotonic() >= deadline:
                details = ", ".join(
                    f"{motor_id}: missing"
                    if snapshots[name] is None
                    else f"{motor_id}: {snapshots[name].feedback_age_s * 1000:.1f} ms"
                    for motor_id, name in zip(MOTOR_IDS, self.motor_names, strict=True)
                )
                raise ConnectionError(f"{self.port}: missing or stale motor feedback ({details})")

    def _drain(self) -> dict[str, int]:
        """Wait until no feedback arrives for `_QUIET_S`, and return each motor's feedback count: feedback
        counted after it answers frames sent after it.

        Raises:
            ConnectionError: If the bus doesn't go quiet within `feedback_timeout_s`.
        """
        deadline = time.monotonic() + self.feedback_timeout_s
        sequences = self._sequences()
        while True:
            time.sleep(_QUIET_S)
            latest = self._sequences()
            if latest == sequences:
                return latest
            if time.monotonic() >= deadline:
                raise ConnectionError(f"{self.port}: the bus didn't go quiet; is another program sending?")
            sequences = latest

    def _confirm_torque(self, enabled: bool, since: dict[str, int]) -> None:
        """Refresh until every motor has sent feedback after `since` with torque `enabled`; a fault counts as off.

        Raises:
            ConnectionError: If a motor doesn't confirm within `feedback_timeout_s`.
        """
        deadline = time.monotonic() + self.feedback_timeout_s
        confirmations = 0
        while True:
            snapshots = self._refresh()
            pending = [
                motor_id
                for motor_id, name in zip(MOTOR_IDS, self.motor_names, strict=True)
                if _sequence(snapshots[name]) <= since[name]
                or (_status(snapshots[name]) == _STATUS_ENABLED) != enabled
            ]
            confirmations = 0 if pending else confirmations + 1
            if time.monotonic() >= deadline:
                raise ConnectionError(
                    f"{self.port}: motors {pending or list(MOTOR_IDS)} did not confirm torque "
                    f"{'on' if enabled else 'off'}"
                )
            if confirmations == _CONFIRMATIONS:
                return
            since = dict(self._received)

    def _fresh(self, snapshots: dict[str, Any]) -> np.ndarray:
        return np.array(
            [
                snapshots[name] is not None
                and snapshots[name].feedback_age_s <= self.feedback_timeout_s
                and _status(snapshots[name]) in _STATUS_OK
                for name in self.motor_names
            ]
        )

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
        position, velocity, torque = (raw * _SCALE).T
        return MotorStates(position=position, velocity=velocity, torque=torque)
