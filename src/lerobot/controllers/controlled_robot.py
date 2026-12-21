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
import threading
import time
from functools import cached_property
from typing import Any, Protocol, runtime_checkable

import numpy as np

from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.robots import Robot, RobotConfig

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

    def read_state(self) -> LowLevelState | None:
        """The latest low-level state, decoded into arrays, or None before the first one."""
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

    def reset(self, control_dt: float | None = None, default_positions: np.ndarray | None = None) -> None:
        """Move to `default_positions`, the robot's default pose when None, holding `control_lock`."""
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

    The wrapper holds no robot state of its own: name, id, calibration and any attribute this class does
    not define (cameras, embodiment, ...) resolve to the robot's, so calibrating through the wrapper is
    calibrating the robot.

    Args:
        robot (`Robot`):
            The robot to drive. It must implement `LowLevelControl`.
        controller (`Controller`):
            The controller driving it.
    """

    config_class = RobotConfig

    def __init__(self, robot: Robot, controller: Controller) -> None:
        if not isinstance(robot, LowLevelControl):
            raise TypeError(f"{robot.name} does not expose the low-level control a controller needs")
        self._joints = JointMap(robot.state_joint_names, robot.writable_joint_names, controller)
        # Robot.__init__ is deliberately not called: it would give the wrapper its own calibration
        # state, drifting from the robot's once calibrate() runs. __getattr__ delegates instead.
        self.robot = robot
        self.controller = controller
        self.config = robot.config
        self.supports_position_hold = controller.supports_position_hold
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
        # The last value of each command key in this session; the thread reads a snapshot every tick.
        self._command: dict[str, Any] = {}
        self._controller_error: Exception | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __str__(self) -> str:
        return f"{self.robot} with {type(self.controller).__name__}"

    def __getattr__(self, name: str) -> Any:
        # Only called for attributes this instance lacks. `robot` itself is checked first, since
        # __getattr__ also runs while __init__ has not set it yet.
        robot = self.__dict__.get("robot")
        if robot is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(robot, name)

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
        return self.robot.is_connected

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
        """
        if self._thread is not None:
            self._raise_if_failed()
            raise RuntimeError("Controller is already running")
        kp, kd = self._gains()
        home = self._joints.robot_parameter(self.controller.default_angles, "default_angles")
        if kp is not None and kd is not None:
            self.robot.set_gains(kp, kd)
        self.robot.connect(calibrate)
        with self.robot.control_lock:
            if home is not None:
                self.robot.reset(default_positions=home)
            self._command.clear()
            self.controller.reset()
            self._controller_error = None
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name=f"{self.name}-controller", daemon=True)
        self._thread.start()
        logger.info(f"Controller thread started ({1.0 / self.controller.control_dt:.0f} Hz)")

    def _raise_if_failed(self) -> None:
        if self._controller_error is not None:
            raise RuntimeError("Controller stopped; disconnect before restarting") from self._controller_error

    def _loop(self) -> None:
        try:
            self._run_ticks()
        except Exception as exc:
            with self.robot.control_lock:
                # This also covers failures outside the tick, e.g. in the loop's timing.
                self._controller_error = exc
                try:
                    self.robot.stop()
                except Exception:
                    logger.exception("Failed to stop the robot after controller failure")
            logger.exception("Controller thread stopped")

    def _run_ticks(self) -> None:
        control_dt = self.controller.control_dt
        kp, kd = self._gains()
        ticks, since = 0, time.perf_counter()
        while not self._stop.is_set():
            start = time.perf_counter()
            with self.robot.control_lock:
                try:
                    state = self.robot.read_state()
                    if state is not None:
                        targets = self.controller.run_step(self._command.copy(), self._joints.state(state))
                        self.robot.write_joint_targets(self._joints.targets(targets), kp=kp, kd=kd)
                except Exception as exc:
                    # Latch before releasing control: even an already queued arm write must see the fault.
                    self._controller_error = exc
                    raise
            if state is not None:
                ticks += 1
                if start - since >= _RATE_LOG_PERIOD_S:
                    logger.info(
                        f"Controller rate: {ticks / (start - since):.1f} Hz (target {1.0 / control_dt:.1f} Hz)"
                    )
                    ticks, since = 0, start
            time.sleep(max(0.0, control_dt - (time.perf_counter() - start)))

    def get_observation(self) -> RobotObservation:
        self._raise_if_failed()
        obs = self.robot.get_observation()
        with self.robot.control_lock:
            self._raise_if_failed()
            if obs:
                obs.update(self.controller.observation_state())
        return obs

    def _split(self, action: RobotAction) -> tuple[RobotAction, RobotAction]:
        """Split `action` into the controller's command and the direct joint targets, or raise."""
        if unknown := [key for key in action if key not in self._action_features]:
            raise ValueError(
                f"{self} does not accept {unknown}: its action features are the commands of "
                f"{type(self.controller).__name__}"
                + (" and the joints it leaves to the caller" if self._direct_keys else "")
            )
        values = {key: value for key, value in action.items() if value is not None}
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
        of a key the action leaves out. Without direct joints nothing is written, which would only
        repeat the thread's last targets.

        Returns:
            The command as accepted, with the direct targets as the robot applied them.
        """
        with self.robot.control_lock:
            self._raise_if_failed()
            command, direct = self._split(action)
            accepted = self.robot.send_action(direct) if direct else {}
            self._command.update(command)
            return {**command, **accepted}

    def reset(self, control_dt: float | None = None, default_positions: np.ndarray | None = None) -> None:
        """Move to the controller's home pose (or `default_positions`), then start over from its neutral command.

        The last command and the controller's history are both dropped while the thread is still held
        off, so it cannot half-refill the buffers being cleared: the next tick runs the neutral command,
        not the one sent before the reset.
        """
        if default_positions is None:
            default_positions = self._joints.robot_parameter(self.controller.default_angles, "default_angles")
        with self.robot.control_lock:
            self._raise_if_failed()
            self.robot.reset(control_dt=control_dt, default_positions=default_positions)
            self._command.clear()
            self.controller.reset()

    def disconnect(self) -> None:
        """Stop the controller thread, then disconnect the robot.

        The thread stops first: a tick still in flight would re-stiffen joints the robot is making passive.
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                logger.warning("Controller thread did not stop cleanly")
            self._thread = None
        self.robot.disconnect()
