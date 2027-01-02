# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

import abc
import builtins
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import draccus

from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.motors import MotorCalibration, MotorsBusBase
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS

from .config import RobotConfig

if TYPE_CHECKING:
    from lerobot.cameras import Camera

logger = logging.getLogger(__name__)


# TODO(aliberts): action/obs typing such as Generic[ObsType, ActType] similar to gym.Env ?
# https://github.com/Farama-Foundation/Gymnasium/blob/3287c869f9a48d99454306b0d4b4ec537f0f35e3/gymnasium/core.py#L23
class Robot(abc.ABC):
    """
    The base abstract class for all LeRobot-compatible robots.

    This class provides a standardized interface for interacting with physical robots.
    Subclasses must implement all abstract methods and properties to be usable.

    Attributes:
        config_class (RobotConfig): The expected configuration class for this robot.
        name (str): The unique robot name used to identify this robot type.
    """

    # Set these in ALL subclasses
    config_class: builtins.type[RobotConfig]
    name: str
    # Opt-in for a robot-specific hold(), used instead of position hold.
    supports_command_hold: bool = False
    # Opt-in for retaining the last applied position targets (including gripper).
    # Before the first command, a finite measured pose establishes the targets.
    # Mixed velocity/torque robots require their own stop implementation.
    supports_position_hold: bool = False
    # Record driver-clamped commands returned by send_action(), rather than requested actions.
    # Opt in only when the dataset and returned commands use all action_features keys in the same units.
    # These are sent commands, not measured motion.
    record_sent_action: bool = False

    def hold(self) -> None:
        """Retain a safe controller command when command hold is explicitly supported."""
        raise NotImplementedError(f"{self.name} does not implement command hold")

    # Declared here so the shared failed-connect cleanup can resolve them. Subclasses narrow
    # `config` to their own config type, and `bus` covers transports as different as serial
    # motor buses, CAN controllers and SDK handles, so both stay loosely typed. A robot that
    # owns no bus simply leaves it unset.
    config: Any
    bus: Any = None

    def __init__(self, config: RobotConfig):
        self.robot_type = self.name
        self.id = config.id
        self.calibration_dir = (
            config.calibration_dir if config.calibration_dir else HF_LEROBOT_CALIBRATION / ROBOTS / self.name
        )
        self.calibration_fpath = self.calibration_dir / f"{self.id}.json"
        self.calibration: dict[str, MotorCalibration] = {}
        if self.calibration_fpath.is_file():
            self._load_calibration()

    def __str__(self) -> str:
        return f"{self.id} {self.__class__.__name__}"

    def __enter__(self):
        """
        Context manager entry.
        Automatically connects to the camera.
        """
        self.connect()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """
        Context manager exit.
        Automatically disconnects, ensuring resources are released even on error.
        """
        self.disconnect()

    def _release_after_failed_connect(self) -> None:
        """Releases whatever was already acquired when connect() fails partway through.

        A camera left connected keeps its background read thread and its native
        pipeline alive with no owner. Those are only torn down at interpreter
        shutdown, which is too late for backends that must be stopped explicitly
        and can abort the process instead of surfacing the original error.

        Failures here are logged rather than raised so they cannot mask it.
        """
        # Read through getattr: UnitreeG1 exposes `cameras` as a read-only property, which
        # mypy refuses to reconcile with a writeable attribute declared on this base class.
        cameras: dict[str, Camera] = getattr(self, "cameras", {})
        for cam in cameras.values():
            try:
                if cam.is_connected:
                    cam.disconnect()
            except Exception:
                logger.exception(f"Failed to disconnect {cam} after {self} failed to connect.")

        self._release_bus_after_failed_connect()

    def _release_bus_after_failed_connect(self) -> None:
        """Releases the motors bus after a failed connect().

        Override this when the bus does not follow the ``disconnect(disable_torque)``
        shape, as is the case for CAN-backed robots that hold a controller handle.
        """
        bus = self.bus
        if bus is None:
            return

        try:
            if bus.is_connected:
                bus.disconnect(self.config.disable_torque_on_disconnect)
        except Exception:
            logger.exception(f"Failed to disconnect the bus after {self} failed to connect.")

    def __del__(self) -> None:
        """
        Destructor safety net.
        Attempts to disconnect if the object is garbage collected without cleanup.
        """
        try:
            if self.is_connected:
                self.disconnect()
        except Exception:  # nosec B110
            pass

    # TODO(aliberts): create a proper Feature class for this that links with datasets
    @property
    @abc.abstractmethod
    def observation_features(self) -> dict:
        """
        A dictionary describing the structure and types of the observations produced by the robot.
        Its structure (keys) should match the structure of what is returned by :pymeth:`get_observation`.
        Values for the dict should either be:
            - The type of the value if it's a simple value, e.g. `float` for single proprioceptive value (a joint's position/velocity)
            - A tuple representing the shape if it's an array-type value, e.g. `(height, width, channel)` for images

        Note: this property should be able to be called regardless of whether the robot is connected or not.
        """
        pass

    @property
    @abc.abstractmethod
    def action_features(self) -> dict:
        """
        A dictionary describing the structure and types of the actions expected by the robot. Its structure
        (keys) should match the structure of what is passed to :pymeth:`send_action`. Values for the dict
        should be the type of the value if it's a simple value, e.g. `float` for single proprioceptive value
        (a joint's goal position/velocity)

        Note: this property should be able to be called regardless of whether the robot is connected or not.
        """
        pass

    @property
    @abc.abstractmethod
    def is_connected(self) -> bool:
        """
        Whether the robot is currently connected or not. If `False`, calling :pymeth:`get_observation` or
        :pymeth:`send_action` should raise an error.
        """
        pass

    @abc.abstractmethod
    def connect(self, calibrate: bool = True) -> None:
        """
        Establish communication with the robot.

        Args:
            calibrate (bool): If True, automatically calibrate the robot after connecting if it's not
                calibrated or needs calibration (this is hardware-dependant).
        """
        pass

    @property
    @abc.abstractmethod
    def is_calibrated(self) -> bool:
        """Whether the robot is currently calibrated or not. Should be always `True` if not applicable"""
        pass

    @abc.abstractmethod
    def calibrate(self) -> None:
        """
        Calibrate the robot if applicable. If not, this should be a no-op.

        This method should collect any necessary data (e.g., motor offsets) and update the
        :pyattr:`calibration` dictionary accordingly.
        """
        pass

    def _load_calibration(self, fpath: Path | None = None) -> None:
        """
        Helper to load calibration data from the specified file.

        Args:
            fpath (Path | None): Optional path to the calibration file. Defaults to `self.calibration_fpath`.
        """
        fpath = self.calibration_fpath if fpath is None else fpath
        with open(fpath) as f, draccus.config_type("json"):
            self.calibration = draccus.load(dict[str, MotorCalibration], f)

    def _save_calibration(self, fpath: Path | None = None) -> None:
        """
        Helper to save calibration data to the specified file.

        Args:
            fpath (Path | None): Optional path to save the calibration file. Defaults to `self.calibration_fpath`.
        """
        fpath = self.calibration_fpath if fpath is None else fpath
        fpath.parent.mkdir(parents=True, exist_ok=True)
        with open(fpath, "w") as f, draccus.config_type("json"):
            draccus.dump(self.calibration, f, indent=4)

    def _keep_calibration_file(self, bus: MotorsBusBase) -> bool:
        """Offer the calibration file of this id instead of a new calibration. When the user keeps it, write
        it to `bus` with the torque off, so that the motors store it, and return True."""
        if self.calibration:
            user_input = input(
                f"Press ENTER to use provided calibration file associated with the id {self.id}, or type 'c' and press ENTER to run calibration: "
            )
            if user_input.strip().lower() != "c":
                logger.info(f"Writing calibration file associated with the id {self.id} to the motors")
                bus.disable_torque()
                bus.write_calibration(self.calibration)
                return True

        logger.info(f"\nRunning calibration of {self}")
        return False

    @abc.abstractmethod
    def configure(self) -> None:
        """
        Apply any one-time or runtime configuration to the robot.
        This may include setting motor parameters, control modes, or initial state.
        """
        pass

    @abc.abstractmethod
    def get_observation(self) -> RobotObservation:
        """
        Retrieve the current observation from the robot.

        Returns:
            RobotObservation: A flat dictionary representing the robot's current sensory state. Its structure
                should match :pymeth:`observation_features`.
        """

        pass

    @abc.abstractmethod
    def send_action(self, action: RobotAction) -> RobotAction:
        """
        Send an action command to the robot.

        Args:
            action (RobotAction): Dictionary representing the desired action. Its structure should match
                :pymeth:`action_features`.

        Returns:
            RobotAction: The action actually sent to the motors potentially clipped or modified, e.g. by
                safety limits on velocity.
        """
        pass

    @abc.abstractmethod
    def disconnect(self) -> None:
        """Disconnect from the robot and perform any necessary cleanup."""
        pass
