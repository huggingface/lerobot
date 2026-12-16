"""Run a robot class in a sim env by swapping its transports for twins.

A twin has the interface of one hardware transport (a motor bus, a robot's message channels or SDK client) and
reads the env's state and writes its action instead. The robot class keeps its own code: features, unit
conversions, limits and controllers run as on hardware. The env must declare the robot's type and speak its
transport: the same names, units and rate.

The twins of the motor buses robots share are in `motor_twins.py`. A transport that only one robot uses has its twin
in that robot's package, in a `sim` module that registers it (`register_twin`), in LeRobot or in a plugin. The `sim`
module of a robot's package is imported when the robot runs in simulation, so that hardware runs never import it.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import FunctionType, ModuleType
from typing import TYPE_CHECKING, Any

from ..config import RobotConfig
from ..robot import Robot
from .motor_twins import SimDamiaoMotorsBus, SimMotorBridge, SimMotorsBus

if TYPE_CHECKING:
    from .sim_robot import SimRobot


class _Clock:
    """Which robot's own clock steps the env, when several robots have one (the arms of a bimanual robot).

    One clock steps the env at a time, so that it doesn't advance once per arm. A clock that stops, such as an arm's
    control loop when that arm disconnects first, hands over to the next one that runs.
    """

    def __init__(self) -> None:
        self.owner: SimPort | None = None
        self.last = 0.0


class SimPort:
    """What the twins of one robot see of the env.

    A robot held by another, such as each arm of a bimanual robot, has its names under the prefix its holder gives
    them: the left arm's `shoulder_pan.pos` is the env's `left_shoulder_pan.pos`. Its port reads and writes them
    without the prefix, so a twin uses the names of its own robot.
    """

    def __init__(self, swap: _Swap, prefix: str):
        self.prefix = prefix
        self._swap = swap

    @property
    def fps(self) -> float:
        """The env's rate, for a twin that runs the robot's own clock."""
        return self._swap.sim.descriptor.fps

    def read_state(self) -> dict[str, float]:
        """The env's latest state, `<name>: value`, in the names and units of the robot's transport."""
        state = self._swap.sim.read_state()
        return {
            name.removeprefix(self.prefix): v for name, v in state.items() if name.startswith(self.prefix)
        }

    def write_command(self, values: dict[str, float]) -> None:
        """Set part of the env's action. It holds until written again, as a motor holds its last command."""
        self._swap.sim.write_command({f"{self.prefix}{name}": value for name, value in values.items()})

    def step(self) -> None:
        """Advance the env by one step, from a twin that runs the robot's own clock (its control loop).

        When several robots have a clock (the arms of a bimanual robot), the env advances from one at a time, so
        that it doesn't step once per arm.
        """
        clock, now = self._swap.clock, time.monotonic()
        if clock.owner is self or now - clock.last > 2 / self.fps:
            clock.owner, clock.last = self, now
            self._swap.sim.step()

    def swap(self, robot: Robot) -> None:
        """Swap the transports of another robot this one reaches, such as the host a client drives, on this port."""
        self._swap(robot, robot, self.prefix)


@dataclass(frozen=True)
class _Twin:
    make: Callable[[Any, SimPort, Any], Any]
    steps_on_action: bool
    robot_type: str | None = None


_TWINS: dict[str, _Twin] = {}


def register_twin(
    transport: str,
    make: Callable[[Any, SimPort, Any], Any],
    *,
    steps_on_action: bool = True,
    robot_type: str | None = None,
) -> None:
    """Simulate a hardware transport with a twin, for every robot class that holds it.

    Args:
        transport (`str`): The qualified name of the transport: a class (`mybot_sdk.Client`, which also covers its
            subclasses and their instances), a function or a module the robot holds. For a transport that only means
            something to one robot, such as the `requests` module it calls its server with, the robot class and the
            attribute that holds it: `lerobot_robot_mybot.mybot.MyBot._http`.
        make (`Callable[[Any, SimPort, Any], Any]`): Builds the twin from the transport the robot holds, the robot's
            `SimPort` and the object that holds the transport. The twin replaces the transport in that object.
        steps_on_action (`bool`, *optional*, defaults to `True`): Whether the env steps once per `send_action`.
            Otherwise the robot's own clock (its control loop) steps it, through `SimPort.step`.
        robot_type (`str | None`, *optional*): The robot type the env simulates, when it isn't the robot's own: a
            client of another robot.
    """
    _TWINS[transport] = _Twin(make, steps_on_action, robot_type)


# The motor buses robots share. A robot's own transports are registered by the `sim` module of its package.
register_twin("lerobot.motors.motors_bus.SerialMotorsBus", lambda bus, port, _: SimMotorsBus(bus, port))
register_twin(
    "lerobot.motors.damiao.damiao.DamiaoMotorsBus", lambda bus, port, _: SimDamiaoMotorsBus(bus, port)
)
register_twin("motorbridge.core.Controller", lambda _, port, robot: SimMotorBridge(port, robot))
_MOTORS_BUS = "lerobot.motors.motors_bus.MotorsBusBase"


def _qualnames(value: Any) -> list[str]:
    if isinstance(value, ModuleType):
        return [value.__name__]
    named = [value] if isinstance(value, (type, FunctionType)) else type(value).__mro__
    return [f"{c.__module__}.{c.__qualname__}" for c in named]


def _import_sim_modules(robot: Robot) -> None:
    """Import the `sim` module of the package of `robot`'s class and of the robot classes it derives from."""
    for cls in type(robot).__mro__:
        package = getattr(sys.modules.get(cls.__module__), "__package__", None)
        if issubclass(cls, Robot) and package and importlib.util.find_spec(f"{package}.sim") is not None:
            importlib.import_module(f"{package}.sim")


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
    """Replace every hardware transport held by a robot, its containers and its own objects, by its twin.

    One twin per transport and robot, so that every holder of a bus (a robot and its controller) gets the same twin,
    while robots that open their hardware with the same class or function (two arms) get one each. One port per
    robot.
    """

    def __init__(self, sim: SimRobot):
        self.sim = sim
        self.twins: dict[tuple[int, str], tuple[Any, _Twin]] = {}
        self.ports: dict[str, SimPort] = {}
        self.clock = _Clock()
        self.seen: set[int] = set()
        # The top-level packages whose objects are searched for transports: LeRobot's and each robot's.
        self.packages = {"lerobot"}

    def __call__(self, obj: Any, robot: Robot, prefix: str = "") -> None:
        self.seen.add(id(obj))
        if isinstance(obj, Robot):
            _import_sim_modules(obj)
            self.packages.add(type(obj).__module__.split(".")[0])
        if isinstance(obj, dict):
            items = list(obj.items())
        elif isinstance(obj, list):
            items = list(enumerate(obj))
        else:
            items = list(vars(obj).items())
        holders = [] if isinstance(obj, (dict, list)) else _qualnames(obj)
        for key, value in items:
            names = _qualnames(value) + [f"{holder}.{key}" for holder in holders]
            twin = next((_TWINS[name] for name in names if name in _TWINS), None)
            if twin is not None:
                if (id(value), prefix) not in self.twins:
                    port = self.ports.setdefault(prefix, SimPort(self, prefix))
                    self.twins[id(value), prefix] = (twin.make(value, port, obj), twin)
                    self._calibrate(robot, prefix)
                if isinstance(obj, (dict, list)):
                    obj[key] = self.twins[id(value), prefix][0]
                else:
                    setattr(obj, key, self.twins[id(value), prefix][0])
            elif _MOTORS_BUS in names:
                raise NotImplementedError(f"{type(value).__name__} has no twin")
            elif id(value) in self.seen or isinstance(value, ModuleType):
                continue
            elif isinstance(value, Robot):
                self(value, value, prefix + _prefix(robot, key, value))
            elif isinstance(value, (dict, list)) or (
                type(value).__module__.split(".")[0] in self.packages and hasattr(value, "__dict__")
            ):
                self(value, robot, prefix)

    def _calibrate(self, robot: Robot, prefix: str) -> None:
        """Give `robot` the calibration the env declares for it, in place of the one from its calibration file."""
        calibration = {
            name.removeprefix(prefix): values
            for name, values in self.sim.env_calibration.items()
            if name.startswith(prefix)
        }
        if calibration:
            robot.calibration = calibration


def _check_calibration(robot: Robot, name: str) -> None:
    if not robot.is_calibrated:
        raise ValueError(
            f"{name} needs a calibration in simulation too: the env declares none (`calibration` in its sim "
            f"settings), and there is no calibration file at {robot.calibration_fpath}"
        )


def simulate(config: RobotConfig, sim: SimRobot) -> tuple[Robot, bool]:
    """Build the robot of `config` on `sim`'s env, and return it with whether the env steps on `send_action`."""
    from ..utils import _make_robot

    if getattr(config, "cameras", None):
        raise ValueError(
            f"The env provides the cameras of a simulated {config.type}: leave --robot.cameras empty"
        )
    robot = _make_robot(config)
    swap = _Swap(sim)
    try:
        swap(robot, robot)
        if not swap.twins:
            raise NotImplementedError("no transport has a twin")
    except NotImplementedError as e:
        raise NotImplementedError(
            f"{config.type} doesn't run in simulation ({e}). Register a twin for its transport (see "
            "`register_twin`), or run its env with --robot.type=sim."
        ) from e
    simulated = next(
        (twin.robot_type for _, twin in swap.twins.values() if twin.robot_type), robot.robot_type
    )
    if sim.robot_type != simulated:
        raise ValueError(
            f"The env simulates {sim.robot_type!r}, not {simulated!r}. An env without a LeRobot robot class "
            "runs with --robot.type=sim."
        )
    _check_calibration(robot, config.type)
    return robot, all(twin.steps_on_action for _, twin in swap.twins.values())
