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

"""The interface of the controllers a ``ControlledRobot`` runs."""

import abc
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, final

import numpy as np

from lerobot.lerobot_types import RobotAction

if TYPE_CHECKING:
    from lerobot.robots import Robot

# The robots a ControlledRobot drives. Kept here rather than next to ControlledRobot so that a robot
# can check it without importing the wrapper, which itself imports lerobot.robots.
_CONTROLLED: "weakref.WeakSet[Robot]" = weakref.WeakSet()


def mark_controlled(robot: "Robot") -> None:
    """Record that a ``ControlledRobot`` drives ``robot``."""
    _CONTROLLED.add(robot)


def require_controlled(robot: "Robot") -> None:
    """Raise when ``robot``'s config selects a controller that nothing runs.

    A robot exposing ``LowLevelControl`` calls this first thing in ``connect()``. Building it
    directly, as in ``UnitreeG1(config)``, builds the driver alone: without this check the
    controller named in its config would be skipped in silence, and the caller would command
    raw joints.

    Raises:
        RuntimeError: When the config of ``robot`` selects a controller and no ``ControlledRobot``
            wraps ``robot``.
    """
    config = getattr(robot, "config", None)
    controller = getattr(config, "controller", None)
    if controller is not None and robot not in _CONTROLLED:
        name = controller if isinstance(controller, str) else controller.type
        raise RuntimeError(
            f"{robot} is configured with the {name!r} controller, but was built without it: "
            f"{type(robot).__name__}(config) builds the driver alone. Build the robot with "
            "make_robot_from_config(config), or set config.controller to None to command its "
            "joints directly."
        )


@dataclass(frozen=True)
class LowLevelState:
    """One proprioceptive sample a robot's ``read_state()`` hands its controller.

    The robot decodes its transport messages into these arrays, so controllers (and the sims and
    tests feeding them) never parse robot-specific messages. Joint arrays are in the robot's
    declared ``state_joint_names`` order. The wrapper presents q and dq in the controller's
    declared order before calling ``prepare_step``.
    """

    q: np.ndarray
    """(num_joints,) joint positions."""
    dq: np.ndarray
    """(num_joints,) joint velocities."""
    quat: np.ndarray
    """(4,) base orientation ``(w, x, y, z)``, as the IMU reports it."""
    ang_vel: np.ndarray
    """(3,) base angular velocity from the gyroscope."""
    gravity: np.ndarray
    """(3,) gravity direction in the base frame."""
    received_at: float
    """``time.monotonic()`` when the robot's transport delivered this sample. The robot stamps it
    on arrival, not when ``read_state()`` is called, so a state read twice keeps aging."""


def _nothing_to_accept() -> None:
    """The default ``PreparedStep.accept``: no state was deferred."""


@dataclass(frozen=True)
class PreparedStep:
    """One prediction, and the state change to apply once its targets are published."""

    targets: dict[str, float]
    """Absolute joint targets, as ``run_step`` returns them."""
    accept: Callable[[], None] = _nothing_to_accept
    """Advances the controller past this step. Call it at most once, before the next step. Dropping
    the step instead leaves the controller as it was. Keep this update local and non-blocking.
    Do all fallible computation during preparation."""
    observation: dict[str, float] | None = None
    """Observation to expose on publication when it depends on the pending state update.
    Otherwise the wrapper samples ``observation_state()`` during preparation."""


class Controller(abc.ABC):
    """A controller driving a robot's joints from its own thread, at its own rate.

    Each tick, ``ControlledRobot`` hands the controller the robot's latest :class:`LowLevelState`
    plus a snapshot of the last command, and writes the joint targets it returns (G1:
    ``<joint>.q``). The class attributes below are defaults; subclasses override the ones they
    use, as class or instance attributes. Joint arrays, including gains and the home pose, are
    in the controller's ``state_joint_names`` order.
    """

    control_dt: float
    """Control period in seconds; sets the rate of the controller thread."""

    @property
    @abc.abstractmethod
    def state_joint_names(self) -> tuple[str, ...]:
        """Joint keys in the order expected for q, dq and per-joint parameters."""
        ...

    @property
    @abc.abstractmethod
    def target_joint_names(self) -> tuple[str, ...]:
        """Joint keys run_step can write, e.g. ``kLeftKnee.q``. Other joints are not its outputs."""
        ...

    optional_target_joint_names: frozenset[str] = frozenset()
    """Declared targets a supported embodiment may lack; only these may be dropped."""

    action_features: dict[str, type] = {}
    """The command features callers send (SONIC's 64-D token, GR00T's joystick)."""

    requires_complete_action: bool = False
    """True when the command is one vector that only means something whole (SONIC's token): an
    update must then carry every action feature, and a partial one is rejected. False lets
    callers update keys independently (one joystick axis at a time)."""

    allow_passthrough: bool = False
    """True when callers keep commanding the joints the controller leaves to them (the G1's arms
    under a locomotion controller); they then join the action features."""

    observation_features: dict[str, type] | None = None
    """A proprioceptive state replacing the robot's own (SONIC echoes its last token), or None."""

    kp: np.ndarray | None = None
    """PD position gains written with the targets, and the robot's gains while the controller
    runs, or None for the robot's own."""

    kd: np.ndarray | None = None
    """PD damping gains, paired with ``kp``."""

    default_angles: np.ndarray | None = None
    """The home pose the robot eases into on connect and reset, or None for the robot's own."""

    command_timeout_s: float = 1.0
    """How long a command value stays in force without being sent again. Past it the value is
    dropped, and a controller handed no command falls back to its neutral one: a caller that
    stops sending cannot leave the robot walking."""

    feedback_timeout_s: float = 0.5
    """The oldest robot state a step may be computed on or published from. Past it the session
    fails and the robot is stopped."""

    supports_position_hold: bool = False
    """True when re-sending the last command holds the robot (SONIC's token keeps the decoder
    balancing; joystick velocities would keep it walking)."""

    def observation_state(self) -> dict[str, float]:
        """The current values of ``observation_features``; empty when the controller declares none."""
        return {}

    @abc.abstractmethod
    def run_step(self, action: RobotAction, state: LowLevelState) -> dict[str, float]:
        """Map one low-level state plus the last command into absolute joint targets.

        ``action`` is empty until the first command of a session arrives, and again after every
        reset: the controller must then fall back to its neutral command (zero velocity, SONIC's
        neutral token) rather than to one it remembers.

        Any per-episode state advances at once, so a caller can step a controller with this alone.
        """
        ...

    def prepare_step(self, action: RobotAction, state: LowLevelState) -> PreparedStep:
        """Compute one step for a caller that may still discard it, as ``ControlledRobot`` does.

        This default runs ``run_step``, which suits a controller without memory. One whose next step
        depends on this one should derive from :class:`StatefulController`.
        """
        return PreparedStep(self.run_step(action, state))

    @abc.abstractmethod
    def reset(self) -> None:
        """Drop per-episode state, e.g. history buffers. Called on every connect and reset."""
        ...


class StatefulController(Controller):
    """Advance model history only after the driver accepts a step.

    Implement ``prepare_step`` to compute targets and return the update to apply on success.
    Standalone callers can use ``run_step`` to accept the result immediately.
    """

    @abc.abstractmethod
    def prepare_step(self, action: RobotAction, state: LowLevelState) -> PreparedStep:
        """Predict targets without changing controller state."""
        ...

    @final
    def run_step(self, action: RobotAction, state: LowLevelState) -> dict[str, float]:
        step = self.prepare_step(action, state)
        step.accept()
        return step.targets
