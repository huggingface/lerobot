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

"""A robot whose joints a controller drives from its own thread."""

import logging
import math
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cached_property
from typing import Any, Protocol, runtime_checkable

import numpy as np

from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.robots import Robot, RobotConfig
from lerobot.utils.errors import DeviceNotConnectedError

from ._joint_map import JointMap
from .controller import Controller, LowLevelState

logger = logging.getLogger(__name__)

# How often the controller thread logs the rate it achieves.
_RATE_LOG_PERIOD_S = 5.0


@runtime_checkable
class LowLevelControl(Protocol):
    """What a robot exposes for a controller to drive its joints.

    Joint targets are keyed by joint name; arrays (gains, poses) align index-for-index with
    ``read_state().q``, the robot's canonical joint order. A simulated robot exposing the same
    interface can feed the same controllers.
    """

    config: RobotConfig

    @property
    def state_joint_names(self) -> tuple[str, ...]:
        """Joint keys in read_state().q/dq and hardware gain/home array order."""
        ...

    @property
    def writable_joint_names(self) -> tuple[str, ...]:
        """Joint keys accepted by write_joint_targets on this embodiment (not all telemetry slots)."""
        ...

    @property
    def control_lock(self) -> threading.RLock:
        """Reentrant lock deciding who drives the joints over a span of time: one controller tick, or a
        whole reset sweep."""
        ...

    @property
    def passthrough_features(self) -> dict[str, type]:
        """The joint targets callers can still send while a controller runs (the G1's arms)."""
        ...

    def prepare_direct_action(self, action: RobotAction) -> Callable[[], RobotAction]:
        """Prepare a direct command without writing it. The returned function publishes it under `control_lock`."""
        ...

    def read_state(self) -> LowLevelState | None:
        """The latest low-level state, decoded into arrays, or None before the first one.

        Its `received_at` is the `time.monotonic()` at which the transport delivered it.
        """
        ...

    def write_joint_targets(
        self, targets: dict[str, float], kp: np.ndarray | None = None, kd: np.ndarray | None = None
    ) -> None:
        """Write absolute joint targets, with these PD gains instead of the robot's when given."""
        ...

    def set_gains(self, kp: np.ndarray, kd: np.ndarray) -> None:
        """Set the PD gains the robot holds its joints with, from connect on."""
        ...

    def stop(self) -> None:
        """Stop actuation after a controller failure, without disconnecting the transport."""
        ...

    def reset(
        self,
        control_dt: float | None = None,
        default_positions: np.ndarray | None = None,
        *,
        feedback_timeout_s: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        """Check cancellation and feedback before each homing write under `control_lock`."""
        ...


class ControlledRobot(Robot):
    """A robot whose joints a controller drives from its own thread, at the controller's rate.

    `make_robot_from_config` builds one when the robot's config names a controller
    (`--robot.controller.type=...`), so teleoperation, recording and rollout see a robot whose actions
    are the controller's commands. Every `control_dt`, the thread hands the controller the robot's
    latest low-level state and the last command, and writes the joint targets it returns.

    Every joint has one owner. The controller owns the joints it targets. When it sets
    `allow_passthrough`, the caller owns the rest of the robot's `passthrough_features` (the G1's arms
    under a locomotion controller) and commands them directly. `action_features` is exactly the
    controller's commands plus those direct joints, and `send_action` rejects an action holding any
    other key before it writes anything: a whole-body controller (SONIC) takes no joint targets at all.

    The controller computes outside the robot's `control_lock`, which only authorizes writes: a slow
    step never holds off the commands that stop the robot. Its result is published only if the joints
    did not change hands meanwhile, so `disconnect()`, `reset()` and a failure are final: a step still
    in flight when they run is dropped when it returns, even long after.

    What reaches the motors when something goes wrong:

    - Lost input. A command value not sent again within the controller's `command_timeout_s` is
      dropped, and the controller falls back to its neutral command (zero velocity, SONIC's neutral
      token). Direct joint targets never extend a walking command. A step whose command ran out while it was
      computing is not published.
    - Late input. If an action expires before dispatch, `send_action` rejects the entire action,
      including direct targets, and raises `TimeoutError`.
    - Lost driver. When the driver reports a disconnect, the wrapper discards buffered inputs,
      queued actions and predictions in flight. Control resumes with neutral input until the caller
      sends a fresh action.
    - Lost feedback. Stale motor feedback blocks controller steps, direct targets and homing.
      The session fails and the wrapper calls `robot.stop()`.
    - Stuck step. When the feedback a step runs on goes stale before the step returns, a watchdog
      thread fails the session the same way, without waiting for the step.
    - Controller failure. An exception during preparation, or nonfinite or incomplete targets, fail
      the session the same way, before any of that step's targets is written.
    - Direct write or reset failure. The wrapper requests a stop and propagates the error.
      A reset that times out waiting for a step raises `RuntimeError` from `TimeoutError`.
    - Invalid input. `send_action` rejects unknown keys and values that are not finite numbers, as a
      whole: the last valid command and its deadline stay as they were.

    After a session failure, commands and observations raise `RuntimeError` with the original error
    as the cause until `disconnect()`.

    The wrapper holds no robot state of its own: name, id, calibration and any attribute this class does
    not define (cameras, embodiment, ...) resolve to the robot's, so calibrating through the wrapper is
    calibrating the robot.

    Args:
        robot (`Robot`):
            The robot to drive. It must implement `LowLevelControl`.
        controller (`Controller`):
            The controller driving it.
        step_timeout_s (`float`, *optional*, defaults to 2.0):
            How long `disconnect()` and `reset()` wait for a controller step in flight to return.
            `reset()` waits no longer than the step's feedback stays valid.
        clock (`Callable[[], float]`, *optional*, defaults to `time.monotonic`):
            The clock commands and feedback are aged with. It must be the one the robot stamps
            `LowLevelState.received_at` with.
    """

    config_class = RobotConfig

    def __init__(
        self,
        robot: Robot,
        controller: Controller,
        step_timeout_s: float = 2.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(robot, LowLevelControl):
            raise TypeError(f"{robot.name} does not expose the low-level control a controller needs")
        timeouts = (controller.command_timeout_s, controller.feedback_timeout_s, step_timeout_s)
        if not all(math.isfinite(value) and value > 0 for value in timeouts):
            raise ValueError("Controller command, feedback and step timeouts must be positive and finite")
        self._joints = JointMap(robot.state_joint_names, robot.writable_joint_names, controller)
        # Robot.__init__ is deliberately not called: it would give the wrapper its own calibration
        # state, drifting from the robot's once calibrate() runs. __getattr__ delegates instead.
        self.robot = robot
        self.controller = controller
        self.config = robot.config
        commands = dict(controller.action_features)
        # The controller owns its targets, so a joint it drives is never open to direct commands.
        direct = (
            {
                key: kind
                for key, kind in robot.passthrough_features.items()
                if key not in controller.target_joint_names
            }
            if controller.allow_passthrough
            else {}
        )
        if shared := direct.keys() & commands.keys():
            raise ValueError(f"Controller commands and direct joints share keys: {sorted(shared)}")
        self._command_keys = frozenset(commands)
        self._direct_keys = frozenset(direct)
        # The one set of keys that both action_features advertises and send_action dispatches on.
        self._action_features: dict[str, type] = {**direct, **commands}
        # The last value of each command key in this session, and the time at which it is dropped.
        # The thread reads a snapshot of the values still in force every tick.
        self._command: dict[str, float] = {}
        self._command_expiry: dict[str, float] = {}
        self._clock = clock
        self._last_feedback_at = 0.0
        # What the controller reports as its state (SONIC's token), as of the last published step.
        self._controller_state: dict[str, float] = controller.observation_state()
        # Steps and actions are valid only in the generation in which they started.
        self._generation = 0
        self._resetting = False
        # True from connect() to disconnect(): commands are only accepted in between.
        self._session_open = False
        self._controller_error: BaseException | None = None
        self._step_timeout_s = step_timeout_s
        # Held while the controller computes, so reset() can wait for a step in flight.
        self._stepping = threading.Lock()
        # Keep calls in order while a direct target is prepared outside the motor write lock.
        self._sending = threading.Lock()
        # A deadline exists only while a step is using the sample, never during homing.
        self._inference_deadline: float | None = None
        self._lifecycle = threading.Lock()
        self._connecting_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._watchdog: threading.Thread | None = None

    def __str__(self) -> str:
        return f"{self.robot} with {type(self.controller).__name__}"

    def __getattr__(self, name: str) -> Any:
        # Only called for attributes this instance lacks. `robot` itself is checked first, since
        # __getattr__ also runs while __init__ has not set it yet.
        robot = self.__dict__.get("robot")
        if robot is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(robot, name)

    # Robot defines the three hold and recording attributes below, so __getattr__ never forwards
    # them: under a controller they are the session's to answer, not the driver's.

    @property
    def supports_position_hold(self) -> bool:  # type: ignore[override]
        """Whether sending the last command again holds the robot, which is the controller's to say.

        Rollout then holds by re-sending it through `send_action`, which also keeps it from timing
        out. It requires every action feature to be a `.pos` key (SONIC's token).
        """
        return self.controller.supports_position_hold

    @property
    def supports_position_interpolation(self) -> bool:  # type: ignore[override]
        """Only direct joints may participate in a position ramp."""
        return self.robot.supports_position_interpolation and not any(
            key.endswith((".pos", ".q")) for key in self._command_keys
        )

    @property
    def supports_command_hold(self) -> bool:  # type: ignore[override]
        """False, whatever the driver supports: its own `hold()` would command joints the controller drives."""
        return False

    def hold(self) -> None:
        raise NotImplementedError(
            f"{self} has no hold() of its own. It is held by sending its last command again, which "
            f"{type(self.controller).__name__} "
            + ("supports" if self.supports_position_hold else "does not support")
            + " (supports_position_hold)."
        )

    @property
    def record_sent_action(self) -> bool:  # type: ignore[override]
        """False: recording keeps the action as requested, in the units of `action_features`.

        `send_action` returns only the keys of one update, with the direct joint targets as the driver
        applied them (eased in on the G1), which is not a complete action in dataset units.
        """
        return False

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        robot_ft = self.robot.observation_features
        controller_features = self.controller.observation_features
        if controller_features is None:
            return robot_ft
        # The controller's state replaces the robot's proprioception; camera frames (shape tuples) stay.
        cameras = {key: value for key, value in robot_ft.items() if isinstance(value, tuple)}
        return {**controller_features, **cameras}

    @property
    def action_features(self) -> dict[str, type]:
        return dict(self._action_features)

    @property
    def is_connected(self) -> bool:
        """True from `connect()` to `disconnect()`, while the robot itself is connected.

        It stays True after a controller failure: the robot is still connected and has to be
        disconnected. The failure shows in every other call, `connect()` included.

        Observing a driver loss here revokes the commands and predictions that predate it.
        """
        return self._session_open and self._driver_ready()

    @property
    def is_calibrated(self) -> bool:
        return self.robot.is_calibrated

    def calibrate(self) -> None:
        self.robot.calibrate()

    def configure(self) -> None:
        self.robot.configure()

    def _gains(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        return (
            self._joints.robot_parameter(self.controller.kp, "kp"),
            self._joints.robot_parameter(self.controller.kd, "kd"),
        )

    def connect(self, calibrate: bool = True) -> None:
        """Connect the robot with the controller's gains, ease into its home pose, then start the thread.

        Every session starts from the controller's neutral command and an empty history: nothing sent
        before this call, in this session or an earlier one, is replayed.

        A second call does nothing while the driver is connected. If startup fails, the wrapper
        disconnects the robot before the error propagates.

        Raises:
            RuntimeError: If the driver is unavailable, the controller has failed or the previous
                session's thread is still inside a step.
        """
        if not self._lifecycle.acquire(blocking=False):
            raise RuntimeError("Controller is already connecting or disconnecting")
        try:
            self._connect(calibrate)
        finally:
            self._lifecycle.release()

    def _connect(self, calibrate: bool) -> None:
        # The lifecycle lock serializes sessions. Let stop() cancel even the wait for the driver.
        if not self._session_open:
            self._stop = threading.Event()
        with self.robot.control_lock:
            if self._session_open:
                self._require_session()
                return
            if self.robot._controller_owner is not None:
                raise RuntimeError("A controller already owns this driver")
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError(
                    f"The controller thread of the previous session of {self} is still inside a step. "
                    "Nothing it computes is published, but a new session cannot start before it returns."
                )
            if self._stop.is_set():
                raise RuntimeError("Controller stopped during connection")
            self._thread = None
            self.robot._controller_owner = self
        try:
            self._start_session(calibrate)
        except BaseException as connect_error:
            connect_error.add_note(f"while connecting {self}")
            try:
                self._disconnect()
            except BaseException as disconnect_error:
                disconnect_error.add_note(f"while rolling back the connection of {self}")
                raise BaseExceptionGroup(
                    f"Failed to connect {self} and to fully roll back", [connect_error, disconnect_error]
                ) from None
            raise

    def _start_session(self, calibrate: bool) -> None:
        kp, kd = self._gains()
        home = self._joints.robot_parameter(self.controller.default_angles, "default_angles")
        if kp is not None and kd is not None:
            self.robot.set_gains(kp, kd)
        self._connecting_thread = threading.current_thread()
        try:
            self.robot.connect(calibrate)
        finally:
            self._connecting_thread = None
        with self.robot.control_lock:
            if self._stop.is_set():
                raise RuntimeError("Controller stopped during connection")
            self._require_driver()
            if home is not None:
                self._require_feedback()
                self.robot.reset(
                    default_positions=home,
                    feedback_timeout_s=self.controller.feedback_timeout_s,
                    stop_event=self._stop,
                )
            self._reset_controller()
            self._controller_error = None
            self._generation += 1
            self._session_open = True
        self._watchdog = threading.Thread(
            target=self._watch_inference, args=(self._stop,), name=f"{self.name}-watchdog", daemon=True
        )
        self._watchdog.start()
        self._thread = threading.Thread(
            target=self._loop, args=(self._stop,), name=f"{self.name}-controller", daemon=True
        )
        self._thread.start()
        logger.info(f"Controller thread started ({1.0 / self.controller.control_dt:.0f} Hz)")

    def _raise_if_failed(self) -> None:
        if self._controller_error is not None:
            raise RuntimeError("Controller stopped; disconnect before restarting") from self._controller_error

    def _reset_controller(self) -> None:
        self._clear_command()
        self.controller.reset()
        self._controller_state = dict(self.controller.observation_state())
        # Allow one feedback interval for the first sample after homing.
        self._last_feedback_at = self._clock()

    def _clear_command(self) -> None:
        self._command.clear()
        self._command_expiry.clear()

    def _command_in_force(self) -> tuple[dict[str, float], float]:
        """The command values not yet timed out, and when the first of them will. Call with `control_lock` held."""
        # A direct action can be in preparation even while the balance command is neutral.
        if self._command or self._sending.locked():
            self._cameras_ready()
        now = self._clock()
        if expired := [key for key, expiry in self._command_expiry.items() if now >= expiry]:
            for key in expired:
                del self._command[key], self._command_expiry[key]
            logger.warning(
                f"No {type(self.controller).__name__} command for {self.controller.command_timeout_s} s: "
                f"dropped {len(expired)} value(s)"
                + ("" if self._command else ", falling back to the neutral command")
            )
        return dict(self._command), min(self._command_expiry.values(), default=math.inf)

    def _check_feedback(self, received_at: float) -> None:
        now = self._clock()
        if not math.isfinite(received_at) or received_at > now:
            raise TimeoutError(f"Invalid motor feedback timestamp: {received_at}")
        if now >= received_at + self.controller.feedback_timeout_s:
            age = now - received_at
            raise TimeoutError(
                f"Robot feedback is {age:.3f} s old, past the {self.controller.feedback_timeout_s} s "
                f"{type(self.controller).__name__} tolerates"
            )

    def _driver_ready(self) -> bool:
        """Invalidate pending work on any observed loss, even between ticks."""
        generation = self._generation
        if self.robot.is_connected:
            return True
        with self.robot.control_lock:
            # A status check may have waited for a reset or reconnect. Preserve newer commands.
            if generation == self._generation:
                self._clear_command()
                self._generation += 1
        return False

    def _require_driver(self) -> None:
        if not self._driver_ready():
            raise RuntimeError("Robot driver is not ready. Retry after it reconnects.")

    def _require_session(self) -> None:
        """Raise unless the controller is running on a connected driver. Requires `control_lock`."""
        self._raise_if_failed()
        if not self._session_open:
            raise DeviceNotConnectedError(f"{self} is not connected")
        if self._stop.is_set():
            raise RuntimeError("Controller stopped by caller")
        self._require_driver()

    def _require_feedback(self) -> None:
        """Check feedback before direct writes and homing, which bypass the controller loop."""
        with self._stop_on_failure():
            state = self.robot.read_state()
            if state is not None:
                self._check_feedback(state.received_at)
        self._require_driver()
        if state is None:
            raise RuntimeError("Waiting for the first motor state. Retry when feedback is available.")

    def stop(self) -> None:
        """Stop the driver and revoke pending writes until disconnect and reconnect."""
        # Homing owns the writer lock. Wake it before waiting to publish the stop.
        stop = self._stop
        stop.set()
        with self.robot.control_lock:
            if stop is not self._stop or not self._session_open:
                return
            if self._controller_error is None:
                self._latch_failure(RuntimeError("Controller stopped by caller"))
            # Propagate a failed stop so the caller can retry it.
            self.robot.stop()

    def _latch_failure(self, error: BaseException) -> None:
        """Revoke write authority before attempting the stop. Requires `control_lock`."""
        self._controller_error = error
        self._generation += 1
        self._stop.set()

    def _fail(self, error: BaseException) -> None:
        """Keep the original failure even if the automatic stop also fails."""
        self._latch_failure(error)
        try:
            self.robot.stop()
        except Exception:
            logger.exception("Failed to stop the robot after controller failure")

    @contextmanager
    def _stop_on_failure(self, generation: int | None = None) -> Iterator[None]:
        """Fail only the session that started this operation, including slow command preparation."""
        if generation is None:
            generation = self._generation
        try:
            yield
        except BaseException as exc:
            with self.robot.control_lock:
                if self._session_open and self._controller_error is None and generation == self._generation:
                    self._fail(exc)
            raise

    def _watch_inference(self, stop: threading.Event) -> None:
        """Fail the session when a step outlives its feedback. Never waits for the step itself."""
        interval = min(self.controller.control_dt, self.controller.feedback_timeout_s)
        while not stop.is_set():
            with self.robot.control_lock:
                # A disconnect or a failure can end this session while we wait for the lock.
                if stop.is_set():
                    return
                deadline = self._inference_deadline
                now = self._clock()
                if deadline is not None and now >= deadline:
                    error = TimeoutError("Controller inference outlived its motor feedback")
                    self._fail(error)
                    logger.error("%s", error)
                    return
            # A new sample can arrive partially aged, including the first one after homing.
            stop.wait(interval if deadline is None else min(interval, deadline - now))

    def _loop(self, stop: threading.Event) -> None:
        control_dt = self.controller.control_dt
        kp, kd = self._gains()
        ticks, since = 0, time.perf_counter()
        while not stop.is_set():
            start = time.perf_counter()
            try:
                published = self._tick(kp, kd)
            except Exception as exc:
                with self.robot.control_lock:
                    if self._session_open and self._controller_error is None:
                        self._fail(exc)
                        logger.exception("Controller thread stopped")
                    else:
                        # The robot was already stopped: a late failure has nothing left to stop.
                        logger.warning(f"Controller step failed after its session ended: {exc!r}")
                return
            if published:
                ticks += 1
                if start - since >= _RATE_LOG_PERIOD_S:
                    logger.info(
                        f"Controller rate: {ticks / (start - since):.1f} Hz (target {1.0 / control_dt:.1f} Hz)"
                    )
                    ticks, since = 0, start
            stop.wait(max(0.0, control_dt - (time.perf_counter() - start)))

    def _tick(self, kp: np.ndarray | None, kd: np.ndarray | None) -> bool:
        """Run one controller step and publish its targets. Returns False when nothing was published."""
        with self.robot.control_lock:
            if self._controller_error is not None or not self._session_open:
                return False
            if not self._driver_ready():
                # A disconnected driver cannot refresh the feedback deadline.
                self._check_feedback(self._last_feedback_at)
                return False
            command, expires_at = self._command_in_force()
            generation = self._generation
        with self._stepping:
            if self._resetting or generation != self._generation:
                # Reset started or finished while this step was waiting.
                return False
            # A stalled read must not extend the lifetime of the last motor sample.
            self._inference_deadline = self._last_feedback_at + self.controller.feedback_timeout_s
            try:
                state = self.robot.read_state()
                if state is None:
                    self._check_feedback(self._last_feedback_at)
                    return False
                self._check_feedback(state.received_at)
                self._last_feedback_at = state.received_at
                self._inference_deadline = state.received_at + self.controller.feedback_timeout_s
                step = self.controller.prepare_step(command, self._joints.state(state))
                targets = self._joints.targets(step.targets)
                observation = step.observation
                if observation is None:
                    observation = self.controller.observation_state()
                observation = dict(observation)
            finally:
                self._inference_deadline = None
        with self.robot.control_lock:
            # The session or the driver's connection may have changed during inference.
            if generation != self._generation or self._stop.is_set() or not self._driver_ready():
                return False
            # Stale feedback fails the session even when the command has also expired.
            self._check_feedback(state.received_at)
            if self._clock() >= expires_at or (command and not self._cameras_ready()):
                return False
            self.robot.write_joint_targets(targets, kp=kp, kd=kd)
            self._controller_state = observation
            # Reserve the controller before releasing the writer. Reset waits for history,
            # but a stop must still be able to take the motor lock during the update.
            self._inference_deadline = state.received_at + self.controller.feedback_timeout_s
            self._stepping.acquire()
        try:
            step.accept()
            self._check_feedback(state.received_at)
        finally:
            self._inference_deadline = None
            self._stepping.release()
        return True

    def get_observation(self) -> RobotObservation:
        """The robot's observation, or the controller's state and the camera frames when it declares one.

        A controller with `observation_features` replaces the robot's proprioception, so exactly the
        keys of this robot's `observation_features` are returned. The state is the one of the last
        published step (the neutral one after a connect or a reset). Empty until the robot has one.

        Raises:
            DeviceNotConnectedError: Outside a session.
            RuntimeError: If the session has failed or the driver is unavailable.
        """
        with self.robot.control_lock:
            self._require_session()
            generation = self._generation
        obs = self.robot.get_observation()
        with self.robot.control_lock:
            self._require_session()
            if generation != self._generation:
                raise RuntimeError("Robot session changed during observation. Read a fresh observation.")
            controller_state = dict(self._controller_state)
        if not obs or self.controller.observation_features is None:
            return obs
        cameras = {key: obs[key] for key in self.observation_features if key not in controller_state}
        return {**controller_state, **cameras}

    def _split(self, action: RobotAction) -> tuple[RobotAction, RobotAction]:
        """Split `action` into the controller's command and the direct joint targets, or raise."""
        if unknown := [key for key in action if key not in self._action_features]:
            raise ValueError(
                f"{self} does not accept {unknown}: its action features are the commands of "
                f"{type(self.controller).__name__}"
                + (" and the joints it leaves to the caller" if self._direct_keys else "")
            )
        values: dict[str, float] = {}
        invalid = []
        for key, value in action.items():
            if value is None:
                continue
            try:
                values[key] = float(value)
            except (TypeError, ValueError):
                invalid.append(key)
            else:
                if isinstance(value, (str, bytes)) or not math.isfinite(values[key]):
                    invalid.append(key)
        if invalid:
            raise ValueError(f"{self} was sent values that are not finite numbers for {invalid}")
        command = {key: value for key, value in values.items() if key in self._command_keys}
        if self.controller.requires_complete_action and command and len(command) < len(self._command_keys):
            raise ValueError(
                f"{type(self.controller).__name__} takes its {len(self._command_keys)} command values "
                f"together, but this action holds {len(command)} of them"
            )
        direct = {key: value for key, value in values.items() if key in self._direct_keys}
        return command, direct

    def send_action(self, action: RobotAction) -> RobotAction:
        """Update the controller's command, and send the direct joint targets in `action` to the robot.

        The action is checked against `action_features` first: one key outside them rejects the whole
        update, leaving the command and the motors untouched, and so does a partial command for a
        controller that takes its command whole (SONIC's token). Other controllers keep the last value
        of a key the action leaves out. Values must be finite numbers, `None` standing for "no reading".
        Without direct joints nothing is written, which would only repeat the thread's last targets.

        Each command value expires `command_timeout_s` after the call begins. Waiting for the control
        lock counts toward this timeout. Direct joint targets do not extend it.

        Returns:
            The command as accepted, with the direct targets as the robot applied them.

        Raises:
            DeviceNotConnectedError: If the robot is disconnected.
            RuntimeError: If the session has failed, the driver or its first sample is unavailable,
                a reset is in progress, or the action was invalidated while waiting for the lock.
            TimeoutError: If the action expires before dispatch or motor feedback is stale.
                Only stale feedback fails the session.
        """
        # Read the generation first so a reset that finishes before the flag check is still detected.
        generation = self._generation
        expiry = self._clock() + self.controller.command_timeout_s
        if self._resetting:
            self._raise_if_failed()
            raise RuntimeError("Reset in progress. Send a new action after reset() returns.")
        if not self._sending.acquire(timeout=min(self.controller.command_timeout_s, threading.TIMEOUT_MAX)):
            raise TimeoutError("Action expired while waiting for a previous action. Send a new action.")
        try:
            # Converting device scalars can block. Validate before taking the motor lock.
            command, direct = self._split(action)
            with self.robot.control_lock:
                self._check_action_window(generation, expiry)
                if not direct:
                    self._buffer_command(command, expiry)
                    return command

            # A stop or a reset must still be able to take the lock during gravity compensation.
            with self._stop_on_failure(generation):
                write = self.robot.prepare_direct_action(direct)

            with self.robot.control_lock:
                self._check_action_window(generation, expiry, direct=True)
                with self._stop_on_failure():
                    accepted = write()
                    self._buffer_command(command, expiry)
                return {**command, **accepted}
        finally:
            self._sending.release()

    def _buffer_command(self, command: RobotAction, expiry: float) -> None:
        self._command.update(command)
        self._command_expiry.update(dict.fromkeys(command, expiry))

    def _cameras_ready(self) -> bool:
        """Revoke task commands on loss of required vision. IMU balance can continue."""
        for camera in getattr(self.robot, "cameras", {}).values():
            if not camera.is_connected or not getattr(camera, "has_fresh_frame", True):
                self._clear_command()
                self._generation += 1
                return False
        return True

    def _check_action_window(self, generation: int, expiry: float, *, direct: bool = False) -> None:
        """Check authority before preparation and publication. Requires `control_lock`."""
        self._require_session()
        if generation != self._generation:
            raise RuntimeError(
                "Robot was reset or reconnected, or its driver became unavailable. Send a new action."
            )
        if not self._cameras_ready():
            raise RuntimeError("A configured camera has no fresh frame. Retry with a fresh observation.")
        if direct:
            self._require_feedback()
        if self._clock() >= expiry:
            raise TimeoutError("Action expired before it could be sent. Send a new action.")

    def reset(self, control_dt: float | None = None, default_positions: np.ndarray | None = None) -> None:
        """Move to the controller's home pose (or `default_positions`), then start over from its neutral command.

        Wait for any step in progress and discard its result before moving to the home pose.
        Clear the last command and controller history so the next step uses the neutral command.
        Actions submitted during the reset are rejected.

        Raises:
            RuntimeError: If the driver is unavailable, or the current step exceeds `step_timeout_s` or
                outlives its feedback. A step timeout stops the robot and fails the session.
            TimeoutError: If motor feedback is stale. The session fails.
        """
        if default_positions is None:
            default_positions = self._joints.robot_parameter(self.controller.default_angles, "default_angles")
        with self.robot.control_lock:
            self._require_session()
            acquired = False
            try:
                self._resetting = True
                with self._stop_on_failure():
                    # Holding control_lock keeps the watchdog out, so apply its deadline here.
                    deadline = self._inference_deadline
                    time_left = (
                        self.controller.feedback_timeout_s if deadline is None else deadline - self._clock()
                    )
                    timeout_s = min(self._step_timeout_s, max(0.0, time_left))
                    acquired = self._stepping.acquire(timeout=timeout_s)
                    if not acquired:
                        message = f"Controller step still running after {timeout_s:.3f} s"
                        self._fail(TimeoutError(message))
                        self._raise_if_failed()
                # A loss during the wait is recoverable because homing has not started.
                self._require_driver()
                self._require_feedback()
                with self._stop_on_failure():
                    self.robot.reset(
                        control_dt=control_dt,
                        default_positions=default_positions,
                        feedback_timeout_s=self.controller.feedback_timeout_s,
                        stop_event=self._stop,
                    )
                    self._reset_controller()
            finally:
                # Invalidate queued steps and actions before releasing either lock.
                self._generation += 1
                self._resetting = False
                if acquired:
                    self._stepping.release()

    def disconnect(self) -> None:
        """End the session, disconnect the robot, then wait for the controller thread.

        The session ends first, under the lock that authorizes writes: from then on neither a step in
        flight nor a queued `send_action` can reach the motors, so the driver can request a stop
        without waiting for the step, which may be stuck. The thread is then
        given `step_timeout_s` to return.

        Raises:
            TimeoutError: When the thread is still inside a step after the robot is disconnected. The
                thread is kept, and `connect()` refuses to start a new session until it returns.
        """
        self._stop.set()
        with self._lifecycle:
            self._disconnect()

    def _disconnect(self) -> None:
        with self.robot.control_lock:
            if self.robot._controller_owner is not self:
                return
            self._session_open = False
            self._generation += 1
            self._controller_error = None
            # Set under the lock, so the watchdog cannot fail a session that has ended.
            self._stop.set()
        try:
            self.robot.disconnect()
            with self.robot.control_lock:
                self.robot._controller_owner = None
        finally:
            watchdog = self._watchdog
            if watchdog is not None and watchdog.is_alive():
                watchdog.join(timeout=self._step_timeout_s)
            self._watchdog = None
            thread = self._thread
            if thread is not None and thread.is_alive():
                thread.join(timeout=self._step_timeout_s)
            if thread is not None and not thread.is_alive():
                self._thread = None
        if self._thread is not None:
            raise TimeoutError(
                f"The controller thread of {self} did not stop within {self._step_timeout_s} s. "
                "The robot is disconnected and nothing the thread computes will be published."
            )
