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

"""Single-arm Maker Arm v1 with a gravity-compensated MIT control loop."""

import logging
import math
import sys
import threading
import time
from collections.abc import Callable, Sequence
from functools import cached_property
from typing import Any, cast

import numpy as np
from huggingface_hub import hf_hub_download

from lerobot.cameras import DepthCamera, make_cameras_from_configs
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.model import GravityCompensation
from lerobot.utils.constants import ROBOT_URDFS_REPO_ID
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.import_utils import require_package

from ..robot import Robot
from ..yam_follower.mit_control import (
    _GRIPPER_FRICTION_NM,
    JointState,
    MitArmParams,
    MitCommand,
    MitController,
    MitGripperParams,
    _gravity_feedforward,
    _joint_to_motor,
    clip_to_limits,
)
from ..yam_follower.yam_follower import _from_public, _to_public
from .config_maker_follower import (
    GRIPPER_CLOSED_DEG,
    GRIPPER_LIMIT_DEG,
    GRIPPER_OPEN_DEG,
    JOINT_LIMITS_DEG,
    JOINT_NAMES,
    MAKER_FEATURE_NAMES,
    MOTOR_NAMES,
    REST_TOLERANCE_DEG,
    MakerFollowerConfig,
    MakerFollowerRobotConfig,
)
from .mit_bus import MakerMotorsBus, require_robstride_mit

logger = logging.getLogger(__name__)

# The model's joints carry the motor names and signs, under a z-up `base` link.
_GRAVITY_MODEL_REMOTE_PATH = "maker/v1/maker_arm.urdf"
# Gravity torque caps and ease-in after torque on, from the maker-arm SDK.
_GRAVITY_LIMITS_NM = np.array([0.5, 15.0, 7.5, 2.0, 0.5, 0.5])
_GRAVITY_RAMP_S = 0.5
_GRAVITY_RAMP_STEP_S = 0.05  # the most one cycle advances the ease-in, so a pause never skips it
# The zero pose, where the arm rests on the stops of shoulder_lift and elbow_flex, lies just past their limits.
# The range of the controller and of actions reaches it, so a connected arm is held where it is and an action
# of zeros keeps it there instead of stepping both joints off their stops.
_JOINT_LIMITS = np.column_stack(
    [np.minimum(np.radians(JOINT_LIMITS_DEG)[:, 0], 0.0), np.maximum(np.radians(JOINT_LIMITS_DEG)[:, 1], 0.0)]
)
_GRIPPER_CLOSED, _GRIPPER_OPEN = math.radians(GRIPPER_CLOSED_DEG), math.radians(GRIPPER_OPEN_DEG)
_GRIPPER_ACTION_MIN = GRIPPER_LIMIT_DEG / GRIPPER_OPEN_DEG  # the opening at the closing limit
# Opening of the two fingers together, in the model.
_GRIPPER_FINGER_STROKE_M = 2 * 0.0524125
# Tolerance of the return to the start pose on disconnect, and the slowest it may take beyond the planned time.
_RETURN_TOLERANCE_RAD = math.radians(5.0)
_RETURN_MARGIN_S = 2.0
_RETURN_PERIOD_S = 0.02
# Torque goes off on disconnect only after consecutive fresh samples at the folded zero pose, at least this many
# over at least this long, between which no joint moved further than this, all within the timeout. Stillness is
# judged from the positions: the motors' 12-bit velocity feedback reads up to 12 degrees per second on an arm
# that doesn't move, while their position feedback is steady to 0.02 degrees.
_SETTLED_SAMPLES = 5
_SETTLED_WINDOW_S = 0.3
_SETTLED_TRAVEL_RAD = math.radians(0.3)
_SETTLE_TIMEOUT_S = 2.0
_HOLD_ATTEMPTS = 3
# Whether the Maker Arm keeps holding when torque can't be turned off safely: after a fault, and when
# disconnecting can't verify the return to the start pose (unless the operator types RELEASE). `False` turns
# torque off instead, and the arm drops.
HOLD_WHEN_UNSAFE = True


def maker_arm_params(config: MakerFollowerConfig) -> MitArmParams:
    """Build the control settings of a Maker Arm's joints from its config.

    Args:
        config (`MakerFollowerConfig`):
            Settings of the arm.

    Returns:
        `MitArmParams`: Joint settings in radians.
    """
    return MitArmParams(
        joint_limits=_JOINT_LIMITS,
        kp=np.asarray(config.kp, dtype=float),
        kd=np.asarray(config.kd, dtype=float),
        max_joint_speed=math.radians(config.max_joint_speed_deg_s),
        max_tracking_error=math.radians(config.max_tracking_error_deg),
        # MakerFollower scales, caps and eases in the gravity torques.
        gravity_factors=np.ones(6),
        max_gravity_torque=float(_GRAVITY_LIMITS_NM.max()),
        float_kd=np.asarray(config.float_kd, dtype=float),
        coulomb_friction=np.asarray(config.coulomb_friction, dtype=float)
        if config.friction_compensation
        else np.zeros(6),
        control_frequency=config.control_frequency,
        feedback_timeout_s=config.feedback_timeout_s,
        command_timeout_s=config.command_timeout_s,
        idle_mode=config.idle_mode,
    )


def maker_gripper_params(config: MakerFollowerConfig) -> MitGripperParams:
    """Build the settings of a Maker Arm gripper from its config.

    Once blocked, the gripper motor pushes with `force_limit_n * finger_stroke_m / |stroke|` plus I2RT's
    friction allowance; the force is chosen so that this is `gripper_hold_torque_nm`.

    Args:
        config (`MakerFollowerConfig`):
            Settings of the arm.

    Returns:
        `MitGripperParams`: Gripper settings in radians.
    """
    stroke = abs(_GRIPPER_OPEN - _GRIPPER_CLOSED)
    return MitGripperParams(
        closed=_GRIPPER_CLOSED,
        open=_GRIPPER_OPEN,
        kp=config.gripper_kp,
        kd=config.gripper_kd,
        max_speed=config.max_gripper_speed,
        force_limit_n=(config.gripper_hold_torque_nm - _GRIPPER_FRICTION_NM)
        * stroke
        / _GRIPPER_FINGER_STROKE_M,
        finger_stroke_m=_GRIPPER_FINGER_STROKE_M,
    )


class MakerController(MitController):
    """`MitController` with the Maker Arm's start check and behaviour when it stops without a torque off.

    `MitController` stops sending on a fault and relies on the motors' CAN timeout. The Maker Arm's motors run
    without one, so they keep their last command: a hold for a tracking arm, but gravity torque without
    stiffness for a floating one. After a fault, and whenever it stops without disabling the motors, this sends
    the arm gains at each motor's freshly measured pose with full gravity torque, and a zero-gain command to the
    gripper, then reports the motors that didn't confirm it. A failed start holds the motors the same way.

    Args:
        start_check (`Callable[[JointState], None]`):
            Called with the state read just before torque is enabled; raising refuses the start.
        hold_gravity (`Callable[[np.ndarray], np.ndarray]`):
            Full gravity torques of the arm joints at the given positions, for the hold.
        **kwargs:
            Arguments of `MitController`.
    """

    def __init__(
        self,
        *args: Any,
        start_check: Callable[[JointState], None],
        hold_gravity: Callable[[np.ndarray], np.ndarray],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.start_check = start_check
        self.hold_gravity = hold_gravity
        self._holding = False

    @property
    def faulted(self) -> bool:
        """Whether a fault is latched: this arm's own, or one signalled through the shared `fault_event`."""
        return self._failure is not None or self.fault_event.is_set()

    def _require_no_fault(self) -> None:
        if self.fault_event.is_set():
            raise ConnectionError(f"{self.name} controller can't start after a fault; reconnect first")

    def start(self) -> None:
        """Read the arm, enable torque at its measured position, then start the control thread.

        If enabling fails, the motors already enabled are held at their measured pose.

        Raises:
            RuntimeError: If the controller is already running.
            ConnectionError: If `fault_event` is set, or a motor doesn't confirm torque on.
            ValueError: If the start check refuses the state, or feedback is outside the allowed range.
        """
        if self.active:
            raise RuntimeError(f"{self.name} controller is already running")
        self._require_no_fault()
        self._stop.clear()
        self._set_initial_state(self.read_state())
        # The other arm of a bimanual robot can fault during the read.
        self._require_no_fault()
        self._failure = None
        self._thread = threading.Thread(target=self._run, name=f"{self.name}-controller", daemon=True)
        try:
            self._bus.enable_torque_at(_joint_to_motor(self.state.position, self._require_gripper_params()))
            self._thread.start()
        except BaseException:
            self._thread = None
            try:
                if HOLD_WHEN_UNSAFE:
                    self.hold_measured_pose()
                else:
                    self._bus.disable_torque()
            except Exception:
                logger.exception(
                    "%s: could not secure the arm after a failed start; support the arm or cut motor power",
                    self.name,
                )
            raise

    def stop(self, timeout_s: float = 2.0, release: bool = True) -> None:
        """Stop the control thread and disable the motors, or, without `release`, hold them stiff.

        Args:
            timeout_s (`float`, *optional*, defaults to `2.0`):
                Maximum time to wait for the control thread.
            release (`bool`, *optional*, defaults to `True`):
                Disable the motors. `False` holds each at its measured pose instead.

        Raises:
            RuntimeError: If the control thread does not stop before the timeout, or a motor's hold isn't
                confirmed.
            Exception: If the bus could not disable torque.
        """
        if release:
            super().stop(timeout_s)
            return
        self.stop_thread(timeout_s)
        if self._bus.enabled and not self._holding:
            unverified = self.hold_measured_pose()
            if unverified:
                raise RuntimeError(
                    f"{self.name}: {', '.join(unverified)} have no confirmed hold; support the arm, then cut motor "
                    "power"
                )

    def stop_thread(self, timeout_s: float = 2.0) -> None:
        """Stop the control thread without a torque off or a hold: the motors keep their last command, or the
        hold the thread sent after a fault.

        Args:
            timeout_s (`float`, *optional*, defaults to `2.0`):
                Maximum time to wait for the control thread.

        Raises:
            RuntimeError: If the control thread does not stop before the timeout.
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            if self._thread.is_alive():
                raise RuntimeError(f"{self.name} controller did not stop; support the arm or cut motor power")
            self._thread = None

    def hold_measured_pose(self) -> list[str]:
        """Hold every motor that answers without a fault at its freshly measured pose: the arm gains with full
        gravity torque for the joints, zero gains for the gripper. Motors that don't confirm it are tried again,
        up to `_HOLD_ATTEMPTS` times.

        Returns:
            `list[str]`: The motors without a confirmed hold, which keep their last command.
        """
        bus = cast(MakerMotorsBus, self._bus)
        params, n, names = self._params, self._params.num_joints, bus.motor_names
        confirmed: set[str] = set()
        for _ in range(_HOLD_ATTEMPTS):
            states, fresh = bus.read_each()
            position = np.where(fresh[:n], states.position[:n], self.state.position[:n])
            try:
                torque = _gravity_feedforward(params, self.hold_gravity(position))
            except Exception:
                logger.exception("%s: the gravity model failed; holding without gravity torque", self.name)
                torque = np.zeros(n)
            commands = {
                names[i]: MitCommand(
                    float(position[i]), 0.0, float(params.kp[i]), float(params.kd[i]), float(torque[i])
                )
                for i in range(n)
                if fresh[i] and names[i] not in confirmed
            }
            if fresh[n] and names[n] not in confirmed:
                commands[names[n]] = MitCommand(float(states.position[n]), 0.0, 0.0, 0.0, 0.0)
            unconfirmed = bus.send_confirmed(commands) if commands else []
            confirmed |= set(commands) - set(unconfirmed)
            if len(confirmed) == len(names):
                break
        # The gripper is sent a limp command, so only the arm joints need a confirmed hold.
        if names[n] not in confirmed:
            logger.info("%s: the gripper didn't confirm its limp command", self.name)
        unverified = [name for name in names[:n] if name not in confirmed]
        self._holding = not unverified
        if unverified:
            logger.error(
                "%s: %s got no confirmed hold and keep their last command; support the arm",
                self.name,
                ", ".join(unverified),
            )
        else:
            logger.warning("%s: holding the arm at its measured pose; support it", self.name)
        return unverified

    def _set_initial_state(self, state: JointState) -> None:
        self.start_check(state)
        super()._set_initial_state(state)
        self._holding = False

    def _run(self) -> None:
        super()._run()
        # Hold even if a stop was requested meanwhile: a stop without release relies on it.
        if not self.fault_event.is_set() or not self._bus.enabled:
            return
        try:
            if HOLD_WHEN_UNSAFE:
                self.hold_measured_pose()
            else:
                self._bus.disable_torque()
        except Exception:
            logger.exception(
                "%s: could not secure the arm after a fault; support the arm or cut motor power", self.name
            )


class MakerFollower(Robot):
    """A Maker Arm exposing six joint positions and a gripper opening.

    Args:
        config (`MakerFollowerRobotConfig`):
            Hardware and control settings.
        fault_event (`threading.Event | None`, *optional*):
            Fault signal shared by both arms of a bimanual robot.
    """

    config_class = MakerFollowerRobotConfig
    name = "maker_follower"
    supports_position_hold = True

    def __init__(self, config: MakerFollowerRobotConfig, fault_event: threading.Event | None = None) -> None:
        require_package("motorbridge", extra="maker")
        require_robstride_mit()
        if config.gravity_compensation:
            require_package("placo", extra="maker")
        super().__init__(config)
        self.config = config
        self.cameras = make_cameras_from_configs(config.cameras)
        fault_event = fault_event or threading.Event()
        self.bus = MakerMotorsBus(
            config.port,
            config.feedback_timeout_s,
            config.gripper_torque_limit_nm,
            gripper_closing_direction=int(np.sign(_GRIPPER_CLOSED - _GRIPPER_OPEN)),
            hold_kp=[*config.kp, config.gripper_kp],
            hold_kd=[*config.kd, config.gripper_kd],
            control_frequency=config.control_frequency,
            rs02_position_range_rad=config.rs02_position_range_rad,
            fault_event=fault_event,
        )
        self.gravity_model: GravityCompensation | None = None
        self.controller = MakerController(
            str(self),
            self.bus,
            maker_arm_params(config),
            self._gravity_torque,
            fault_event,
            gripper_params=maker_gripper_params(config),
            start_check=lambda state: self._check_initial_position(state.position),
            hold_gravity=self._hold_gravity,
        )
        self._start_position: np.ndarray | None = None
        self._connected = False
        self._gravity_level = 0.0
        self._gravity_at: float | None = None

    @property
    def _motors_ft(self) -> dict[str, type]:
        suffixes = (".pos", ".vel", ".torque") if self.config.use_velocity_and_torque else (".pos",)
        return {f"{name}{suffix}": float for name in MOTOR_NAMES for suffix in suffixes}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        features: dict[str, tuple] = {}
        for name, cfg in self.config.cameras.items():
            if getattr(cfg, "use_rgb", True):
                features[name] = (cfg.height, cfg.width, 3)
            if getattr(cfg, "use_depth", False):
                features[f"{name}_depth"] = (cfg.height, cfg.width, 1)
        return features

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(MAKER_FEATURE_NAMES, float)

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        """Connect the arm and start control from its initial position.

        Args:
            calibrate (`bool`, *optional*, defaults to `True`):
                Unused: the joint zeros are stored in the motors.
        """
        self.connect_bus()
        try:
            for camera in self.cameras.values():
                camera.connect()
            self.controller.fault_event.clear()
            self.prepare_controller()
            self.start_controller()
        except BaseException:
            try:
                self._close(release=self._may_release_after_failed_start())
            except Exception:
                logger.exception(f"Failed to clean up {self} after a connection failure")
            raise
        logger.info(f"{self} connected.")

    def calibrate(self) -> None:
        """Log where the zeros are: the Maker Arm keeps them in its motors, so LeRobot never changes them."""
        logger.info(
            f"{self} has no calibration step: the joint zeros are stored in the motors, at the zero pose "
            "folded against the base with the gripper fully closed, and survive power cycles."
        )

    def configure(self) -> None:
        """Nothing to configure: connecting checks that the motors run in MIT mode."""

    @check_if_not_connected
    def start_controller(self) -> None:
        """Enable torque at the measured position and start the control loop."""
        self._gravity_level, self._gravity_at = 0.0, None
        self.controller.start()
        self._start_position = self.controller.latest().position
        if np.any(np.abs(np.degrees(self._start_position[:6])) > REST_TOLERANCE_DEG):
            logger.warning(
                f"{self} got torque further than {REST_TOLERANCE_DEG:g} degrees from its zero pose: disconnecting "
                f"turns torque off only if every joint is then measured still within {REST_TOLERANCE_DEG:g} degrees "
                "of the zero pose; otherwise the arm stays holding with torque on, until motor power is cut."
            )

    @check_if_already_connected
    def connect_bus(self) -> None:
        """Connect the CAN interface, with torque off, once every motor answers.

        `connect` starts with it. A bimanual robot calls it for both arms before either gets torque.
        """
        try:
            self.bus.connect()
            self.bus.read_states()
            self._connected = True
            if self.bus.legacy_motors:
                logger.warning(
                    "%s: %s run firmware that reports neither its run mode nor whether torque is on; make sure no "
                    "other program drives the arm",
                    self,
                    ", ".join(self.bus.legacy_motors),
                )
        except BaseException:
            try:
                self._close()
            except Exception:
                logger.exception(f"Failed to clean up {self} after a connection failure")
            raise

    @check_if_not_connected
    def prepare_controller(self) -> None:
        """Load the gravity model and check the initial position, before the controller starts.

        A bimanual robot calls it for both arms before starting either controller.

        Raises:
            ValueError: If a joint is not within `initial_tolerance_deg` of `initial_position_deg`.
        """
        self._load_gravity_model()
        self._check_initial_position(self.bus.read_states().position)

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        """Return the latest motor state and camera frames.

        Returns:
            `RobotObservation`: Joint state and the latest frames from each configured camera.

        Raises:
            RuntimeError: If control is not running.
            ConnectionError: If control stopped after a fault.
        """
        if not self.controller.active:
            raise RuntimeError(f"{self} control is not running; reconnect")
        state = self.controller.latest()
        use_degrees = self.config.use_degrees
        values = {"pos": _to_public(state.position, use_degrees)}
        if self.config.use_velocity_and_torque:
            values["vel"] = _to_public(state.velocity, use_degrees)
            values["torque"] = state.torque
        result: dict[str, Any] = {
            f"{name}.{kind}": float(data[i])
            for i, name in enumerate(MOTOR_NAMES)
            for kind, data in values.items()
        }
        for name, camera in self.cameras.items():
            if getattr(camera, "use_rgb", True):
                result[name] = camera.read_latest(max_age_ms=200)
            if isinstance(camera, DepthCamera) and camera.use_depth:
                result[f"{name}_depth"] = camera.read_latest_depth(max_age_ms=200)
        return result

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        """Clip a joint-position target to the joint limits and submit it to the controller.

        Args:
            action (`RobotAction`):
                Absolute targets for all six joints and the gripper.

        Returns:
            `RobotAction`: The clipped target submitted to the controller.

        Raises:
            RuntimeError: If the controller is not running.
            KeyError: If a joint or gripper target is missing.
            ValueError: If a target is NaN or infinite.
        """
        if not self.controller.active:
            raise RuntimeError("Maker Arm commands require an active controller")
        values = np.asarray([action[f"{name}.pos"] for name in MOTOR_NAMES], dtype=float)
        target = clip_to_limits(_from_public(values, self.config.use_degrees), _JOINT_LIMITS)
        target[6] = max(target[6], _GRIPPER_ACTION_MIN)
        self.controller.set_target(target)
        sent = _to_public(target, self.config.use_degrees)
        return {f"{name}.pos": float(sent[i]) for i, name in enumerate(MOTOR_NAMES)}

    @check_if_not_connected
    def disconnect(self) -> None:
        """Return to the start pose, turn torque off if the arm is verified still at the folded zero pose and no
        fault is latched once its control thread has stopped, and release all hardware resources.

        Otherwise, with `HOLD_WHEN_UNSAFE`, the arm is held stiff at its measured pose and keeps holding after CAN
        closes: at its start pose without asking, elsewhere unless the operator types RELEASE at the prompt.

        Raises:
            RuntimeError: If the arm is left holding with torque on; CAN and the cameras are closed first.
        """
        error = disconnect_arms([self])[0]
        if error is not None:
            raise error

    def _finish_disconnect(self, reached: bool, released: bool, allow_operator_release: bool = True) -> None:
        """Turn torque off if `released`, else hold as `disconnect` describes, and release all hardware
        resources. Without `allow_operator_release` the operator isn't asked, and the arm keeps holding."""
        if not released and HOLD_WHEN_UNSAFE:
            self.controller.stop(release=False)
            if reached or not allow_operator_release or not self._operator_releases():
                self._close(release=False)
                where = "at its start pose " if reached else ""
                raise RuntimeError(
                    f"{self} is disconnected but still holding {where}with torque on, and its motors have no "
                    "timeout. Support it, then cut motor power."
                )
        self._close()
        logger.info(f"{self} disconnected.")

    def _close_after(self, error: BaseException) -> BaseException:
        """Close an arm whose disconnect was cut short by `error`, holding it with `HOLD_WHEN_UNSAFE`.

        Returns:
            `BaseException`: `error`, or what kept the arm from closing.
        """
        try:
            self._close(release=not HOLD_WHEN_UNSAFE)
        except BaseException as close_error:
            return close_error
        return error

    def _load_gravity_model(self) -> None:
        if not self.config.gravity_compensation or self.gravity_model is not None:
            return
        model_path = self.config.urdf_path or hf_hub_download(
            ROBOT_URDFS_REPO_ID, _GRAVITY_MODEL_REMOTE_PATH, repo_type="dataset"
        )
        self.gravity_model = GravityCompensation(model_path, JOINT_NAMES, base_frame="base")

    def _hold_gravity(self, positions: np.ndarray) -> np.ndarray:
        """Gravity torques of the arm joints, scaled by `gravity_factors` and capped per joint."""
        # The fingers move symmetrically, so their opening doesn't change the arm's gravity torques.
        if self.gravity_model is None:
            return np.zeros(6)
        torques = self.gravity_model.torques(positions[:6]) * np.asarray(self.config.gravity_factors)
        return np.clip(torques, -_GRAVITY_LIMITS_NM, _GRAVITY_LIMITS_NM)

    def _gravity_torque(self, positions: np.ndarray) -> np.ndarray:
        """`_hold_gravity`, eased in after torque on."""
        now = time.monotonic()
        if self._gravity_at is not None:
            step = min(_GRAVITY_RAMP_STEP_S, max(0.0, now - self._gravity_at))
            self._gravity_level = min(1.0, self._gravity_level + step / _GRAVITY_RAMP_S)
        self._gravity_at = now
        return self._hold_gravity(positions) * self._gravity_level

    def _may_release_after_failed_start(self) -> bool:
        return not HOLD_WHEN_UNSAFE or not self.bus.enabled

    def _check_initial_position(self, position: np.ndarray) -> None:
        if self.config.initial_position_deg is None:
            return
        measured = np.degrees(position[:6])
        far = [
            f"{name} at {value:.1f}"
            for name, value, initial in zip(
                JOINT_NAMES, measured, self.config.initial_position_deg, strict=True
            )
            if abs(value - initial) > self.config.initial_tolerance_deg
        ]
        if far:
            raise ValueError(
                f"Maker Arm is not within initial_tolerance_deg of initial_position_deg ({', '.join(far)} "
                "degrees). Put it in its zero pose; if it is there, set the zero again with the maker-arm SDK."
            )

    def _return_to_start(self) -> bool:
        """Move the joints back to the pose they had when torque went on, at `return_speed_deg_s`; the gripper
        stays where it is.

        Returns:
            `bool`: Whether the arm is at its start pose, or torque is off already.
        """
        if not self.bus.enabled:
            return True
        start = self._start_position
        if start is None or not self.controller.active:
            return False
        try:
            if self.config.return_speed_deg_s is None:
                position = self.controller.latest().position
                reached = bool(np.max(np.abs(position - start)[:6]) <= _RETURN_TOLERANCE_RAD)
            else:
                reached = self._move_to(start)
        except ConnectionError:
            logger.warning(f"{self} control stopped before the return to its start pose")
            return False
        if not reached:
            logger.warning(f"{self} did not reach its start pose")
        return reached

    def _move_to(self, start: np.ndarray) -> bool:
        assert self.config.return_speed_deg_s is not None
        position = self.controller.latest().position
        goal = np.r_[start[:6], position[6]]
        speed = math.radians(min(self.config.return_speed_deg_s, self.config.max_joint_speed_deg_s))
        deadline = time.monotonic() + np.max(np.abs(goal - position)[:6]) / speed + _RETURN_MARGIN_S
        target, previous = position.copy(), time.monotonic()
        # Always replace the last action's target, even when the cached pose already reads as the start pose.
        first = True
        while first or np.any(target != goal) or np.max(np.abs(position - goal)[:6]) > _RETURN_TOLERANCE_RAD:
            first = False
            now = time.monotonic()
            if now > deadline:
                return False
            step = speed * (now - previous)
            previous = now
            # Lands exactly on the goal once it is within one step.
            remaining = goal[:6] - target[:6]
            target[:6] = goal[:6] - (remaining - np.clip(remaining, -step, step))
            self.controller.set_target(target)
            time.sleep(_RETURN_PERIOD_S)
            position = self.controller.latest().position
        return True

    def _operator_releases(self) -> bool:
        """Ask, in an interactive terminal, whether to turn torque off where the arm is."""
        if not sys.stdin.isatty():
            return False
        try:
            answer = input(
                f"[{self.id}] The arm is not at its start pose. Support it, then type RELEASE and press Enter to "
                "turn torque off, or press Enter to leave it holding: "
            )
        except (EOFError, KeyboardInterrupt):
            return False
        return answer.strip() == "RELEASE"

    def _close(self, release: bool = True) -> None:
        try:
            self.controller.stop(release=release)
        except Exception:
            if self.controller.active or not release:
                # Leave CAN open while the thread might still be using it, or while a hold isn't confirmed; the bus
                # lock serializes the access.
                if release:
                    try:
                        self.bus.disable_torque()
                    except Exception:
                        logger.exception(
                            "Could not disable Maker Arm torque; support the arm or cut motor power"
                        )
                logger.exception("Maker Arm isn't secured; CAN remains open for a disconnect retry")
                raise
            # Torque could not be disabled: bus.disconnect() tries again, and raises after closing CAN.
            logger.exception(
                "Could not disable Maker Arm torque; the motors may still hold; support the arm or cut motor power"
            )
        try:
            self.bus.disconnect(release=release)
        finally:
            try:
                for camera in self.cameras.values():
                    if camera.is_connected:
                        camera.disconnect()
            finally:
                self._start_position = None
                self._connected = False


class _RestWatch:
    """Polls of an arm that show it staying at the folded zero pose.

    A poll that doesn't show every arm joint fresh and within `REST_TOLERANCE_DEG` of the zero pose empties the
    window, and no joint may move further than `_SETTLED_TRAVEL_RAD` between any two polls in it, whichever
    joints replied in between. The arm is settled with `_SETTLED_SAMPLES` polls that each follow a new reply
    from every arm joint, over at least `_SETTLED_WINDOW_S`.

    The motors have no brakes, so torque may only go off where the arm stays on its own. The gripper isn't
    checked: its light jaws don't move the arm when its torque goes off.
    """

    def __init__(self, arm: MakerFollower) -> None:
        self.arm = arm
        _, _, self._counts = arm.bus.sample()
        self._window: list[tuple[float, np.ndarray, bool]] = []

    @property
    def settled(self) -> bool:
        all_replied_at = [at for at, _, all_replied in self._window if all_replied]
        return (
            len(all_replied_at) >= _SETTLED_SAMPLES
            and all_replied_at[-1] - all_replied_at[0] >= _SETTLED_WINDOW_S
        )

    def poll(self) -> None:
        states, fresh, latest = self.arm.bus.sample()
        now, position = time.monotonic(), states.position[:6].copy()
        if not (fresh[:6].all() and _at_rest(position)):
            self._window = []
            return
        all_replied = all(latest[name] > self._counts[name] for name in self.arm.bus.motor_names[:6])
        if all_replied:
            self._counts = latest
            # After a gap longer than the control loop tolerates, the earlier polls no longer show where
            # the arm has been.
            all_replied_at = [at for at, _, replied in self._window if replied]
            if all_replied_at and now - all_replied_at[-1] > self.arm.config.feedback_timeout_s:
                self._window = []
        self._window.append((now, position, all_replied))
        # Drop the oldest polls until the rest lie within the travel allowed, so a drifting joint never
        # fills the window.
        while self._travel_exceeded([sample for _, sample, _ in self._window]):
            self._window.pop(0)

    def still_at_rest_once_stopped(self) -> bool:
        """Whether the arm's last feedback, read after its control thread has stopped, still belongs to the
        window: the thread's last cycle can run after the last poll, and see the arm move or command it."""
        arm = self.arm
        if arm.controller.faulted:
            logger.warning(f"{arm} got a fault after it was verified at its folded zero pose")
            return False
        states, fresh, _ = arm.bus.sample()
        position = states.position[:6]
        if not (
            self._window
            and time.monotonic() - self._window[-1][0] <= arm.config.feedback_timeout_s
            and fresh[:6].all()
            and _at_rest(position)
            and not self._travel_exceeded([*(sample for _, sample, _ in self._window), position])
        ):
            logger.warning(f"{arm} did not stay verified at its folded zero pose while its control stopped")
            return False
        return True

    @staticmethod
    def _travel_exceeded(positions: list[np.ndarray]) -> bool:
        # Written so that a NaN position exceeds it.
        return not np.all(np.ptp(positions, axis=0) <= _SETTLED_TRAVEL_RAD)


def _at_rest(position: np.ndarray) -> bool:
    # Written so that a NaN position isn't at rest.
    return bool(np.all(np.abs(np.degrees(position)) <= REST_TOLERANCE_DEG))


def _settled_watches(arms: Sequence[MakerFollower]) -> list[_RestWatch]:
    """Poll the arms together every `_RETURN_PERIOD_S` until each is settled or has a fault latched, for
    `_SETTLE_TIMEOUT_S` at most.

    An arm that settles first is polled on while the others settle, so no arm goes unwatched before torque off.

    Returns:
        `list[_RestWatch]`: The watches of the arms settled at the last poll, without a fault.
    """
    watches = [_RestWatch(arm) for arm in arms]
    deadline = time.monotonic() + _SETTLE_TIMEOUT_S
    while True:
        for watch in [watch for watch in watches if watch.arm.controller.faulted]:
            logger.warning(f"{watch.arm} got a fault while it was verified at its folded zero pose")
            watches.remove(watch)
        if all(watch.settled for watch in watches):
            return watches
        if time.monotonic() > deadline:
            for watch in [watch for watch in watches if not watch.settled]:
                logger.warning(f"{watch.arm} is not verified still at its folded zero pose")
                watches.remove(watch)
            return watches
        time.sleep(_RETURN_PERIOD_S)
        for watch in watches:
            watch.poll()


def disconnect_arms(arms: Sequence[MakerFollower]) -> list[BaseException | None]:
    """Disconnect connected Maker Arms as `MakerFollower.disconnect` describes, turning torque off only once
    the control thread of every arm with torque on has stopped.

    Arms that share a fault event answer each other's faults with a hold. While any of their threads runs, it
    can latch a fault after another arm was found without one, so every arm returns to its start pose and is
    verified at rest first, then all threads stop, and only then is each arm checked a last time, right before
    its own release. The arms verified at rest go first, so none waits on another arm's operator prompt. If a
    thread doesn't stop, no arm is released and the operator isn't asked. An arm that fails doesn't keep the
    others from disconnecting.

    Args:
        arms (`Sequence[MakerFollower]`):
            The connected arms.

    Returns:
        `list[BaseException | None]`: For each arm, the error its `disconnect` raises, if any.
    """
    errors: list[BaseException | None] = [None] * len(arms)
    reached = [False] * len(arms)
    for i, arm in enumerate(arms):
        try:
            reached[i] = arm._return_to_start()
        except BaseException as error:
            errors[i] = arm._close_after(error)
    pending = [i for i in range(len(arms)) if errors[i] is None]
    try:
        settled = _settled_watches([arms[i] for i in pending if arms[i].bus.enabled and reached[i]])
        watches = {i: watch for watch in settled for i in pending if watch.arm is arms[i]}
        stop_failed = False
        for i in pending:
            if not arms[i].bus.enabled:
                continue
            try:
                arms[i].controller.stop_thread()
            except Exception as error:
                stop_failed = True
                errors[i] = arms[i]._close_after(error)
        pending = [i for i in pending if errors[i] is None]
    except BaseException as error:
        for i in pending:
            if errors[i] is None:
                errors[i] = arms[i]._close_after(error)
        return errors
    # An arm closed after an error may have a thread that outlived its join too.
    closed = [arm for arm, error in zip(arms, errors, strict=True) if error is not None]
    all_stopped = not stop_failed and not any(arm.controller.active for arm in closed)
    for i in sorted(pending, key=lambda i: i not in watches):
        arm = arms[i]
        try:
            released = not arm.bus.enabled or (
                all_stopped and i in watches and watches[i].still_at_rest_once_stopped()
            )
        except BaseException as error:
            errors[i] = arm._close_after(error)
            continue
        if not all_stopped and not released:
            logger.warning(f"{arm} keeps holding: the control thread of another arm did not stop")
        try:
            arm._finish_disconnect(reached[i], released, allow_operator_release=all_stopped)
        except BaseException as error:
            errors[i] = error
    return errors
