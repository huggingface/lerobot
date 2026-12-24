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
"""DJI Ryze Tello drone driven through DJITelloPy."""

import logging
import math
import threading
import time
from functools import cached_property
from typing import TYPE_CHECKING, Any

import cv2

from lerobot.cameras import Camera
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.import_utils import _djitellopy_available, require_package

from ..robot import Robot
from .config_tello import TELLO_ACTION_KEYS, TelloConfig

if TYPE_CHECKING or _djitellopy_available:
    from djitellopy import Tello as TelloSDK

logger = logging.getLogger(__name__)

CAMERA = "camera_front"
HEIGHT = "height"
# The drone streams 960x720; frames are resized to the size of the existing Tello datasets.
FRAME_WIDTH, FRAME_HEIGHT = 640, 480
FIRST_FRAME_TIMEOUT_S = 10.0
WATCHDOG_PERIOD_S = 0.05
# The SDK's `rc` command takes left/right first, then forward/backward, up/down and yaw.
RC_ORDER = ("right.vel", "forward.vel", "up.vel", "yaw.vel")


class Tello(Robot):
    """A DJI Ryze Tello drone with its front camera, ToF height and four velocity sticks.

    Actions are normalized stick commands in [-1, 1], keyed by `TELLO_ACTION_KEYS` and scaled by
    `TelloConfig.max_speed`. Observations are the front camera as a 480x640 RGB frame and `height`, the ToF
    distance to the ground in centimeters.

    The drone repeats its last stick command until it receives a new one. A watchdog thread therefore sends
    neutral sticks whenever no action arrives for `TelloConfig.command_timeout_s`, for example while
    `lerobot-record` saves an episode, so the drone hovers instead.

    Args:
        config (`TelloConfig`):
            Connection, takeoff and speed settings.
    """

    config_class = TelloConfig
    name = "tello"
    supports_command_hold = True

    def __init__(self, config: TelloConfig) -> None:
        require_package("djitellopy", extra="tello")
        super().__init__(config)
        self.config = config
        # The camera is part of the drone's video stream, not a separate `Camera`.
        self.cameras: dict[str, Camera] = {}
        self._sdk: TelloSDK | None = None
        self._frame_reader: Any = None
        self._is_connected = False
        self._may_be_flying = False
        self._lock = threading.Lock()
        self._last_command_t = 0.0
        self._stop_watchdog = threading.Event()
        self._watchdog: threading.Thread | None = None

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        """No-op: the Tello needs no calibration."""

    def configure(self) -> None:
        """No-op: the Tello has no settings to apply."""

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {HEIGHT: float, CAMERA: (FRAME_HEIGHT, FRAME_WIDTH, 3)}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(TELLO_ACTION_KEYS, float)

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        """Enter SDK mode, start the video stream and, when `config.takeoff` is set, take off.

        Args:
            calibrate (`bool`, *optional*, defaults to `True`):
                Unused: the Tello needs no calibration.

        Raises:
            DeviceAlreadyConnectedError: If the drone is already connected.
            RuntimeError: If takeoff is requested with the battery below `config.min_battery`.
            TimeoutError: If no video frame arrives within 10 seconds.
        """
        # DJITelloPy logs every command at INFO level, which would print each action.
        TelloSDK.LOGGER.setLevel(logging.WARNING)
        self._sdk = TelloSDK(host=self.config.host)
        try:
            self._sdk.connect()
            battery = self._sdk.get_battery()
            logger.info("%s connected, battery at %d%%", self, battery)
            if self.config.takeoff and battery < self.config.min_battery:
                raise RuntimeError(
                    f"{self} battery is at {battery}%, below min_battery={self.config.min_battery}%; "
                    "not taking off."
                )
            self._sdk.streamon()
            self._frame_reader = self._sdk.get_frame_read()
            self._wait_for_first_frame()
            if self.config.takeoff:
                self._may_be_flying = True
                self._sdk.takeoff()
        except BaseException:
            self._shutdown()
            raise

        self._last_command_t = time.monotonic()
        self._stop_watchdog.clear()
        self._watchdog = threading.Thread(target=self._watchdog_loop, name=f"{self} watchdog", daemon=True)
        self._watchdog.start()
        self._is_connected = True

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        """Read the latest camera frame and the ToF height.

        Returns:
            `dict[str, Any]`: `height` in centimeters and `camera_front` as a 480x640x3 RGB array.

        Raises:
            DeviceNotConnectedError: If the drone is not connected.
        """
        assert self._sdk is not None
        frame = self._frame_reader.frame
        if frame.shape[:2] != (FRAME_HEIGHT, FRAME_WIDTH):
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
        return {HEIGHT: float(self._sdk.get_distance_tof()), CAMERA: frame}

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        """Send normalized stick commands to the drone.

        Args:
            action (`dict[str, float]`):
                A value in [-1, 1] for every key of `TELLO_ACTION_KEYS`. Values outside are clipped.

        Returns:
            `dict[str, float]`: The commands actually sent, after clipping and rounding to the drone's
            integer stick values.

        Raises:
            DeviceNotConnectedError: If the drone is not connected.
            KeyError: If a key of `TELLO_ACTION_KEYS` is missing.
            ValueError: If a value is not finite.
        """
        values = {key: float(action[key]) for key in TELLO_ACTION_KEYS}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"{self} received a non-finite action: {values}")
        sticks = {
            key: round(max(-1.0, min(1.0, value)) * self.config.max_speed) for key, value in values.items()
        }
        assert self._sdk is not None
        with self._lock:
            self._sdk.send_rc_control(*(sticks[key] for key in RC_ORDER))
            self._last_command_t = time.monotonic()
        return {key: stick / self.config.max_speed for key, stick in sticks.items()}

    def hold(self) -> None:
        """Hover in place by sending neutral sticks."""
        self.send_action(dict.fromkeys(TELLO_ACTION_KEYS, 0.0))

    @check_if_not_connected
    def disconnect(self) -> None:
        """Land if airborne, stop the video stream and release the drone.

        Raises:
            DeviceNotConnectedError: If the drone is not connected.
        """
        self._is_connected = False
        self._shutdown()

    def _wait_for_first_frame(self) -> None:
        # DJITelloPy serves a black placeholder until the first decoded frame replaces it.
        placeholder = self._frame_reader.frame
        deadline = time.monotonic() + FIRST_FRAME_TIMEOUT_S
        while self._frame_reader.frame is placeholder:
            if time.monotonic() > deadline:
                raise TimeoutError(f"No video frame from {self} within {FIRST_FRAME_TIMEOUT_S:.0f} s")
            time.sleep(0.05)

    def _watchdog_loop(self) -> None:
        assert self._sdk is not None
        while not self._stop_watchdog.wait(WATCHDOG_PERIOD_S):
            with self._lock:
                if time.monotonic() - self._last_command_t < self.config.command_timeout_s:
                    continue
                try:
                    self._sdk.send_rc_control(0, 0, 0, 0)
                except OSError:
                    logger.warning("%s watchdog could not send neutral sticks", self, exc_info=True)

    def _shutdown(self) -> None:
        """Stop the watchdog, then hover, land if airborne and close the video stream."""
        self._stop_watchdog.set()
        if self._watchdog is not None:
            self._watchdog.join()
            self._watchdog = None
        sdk, self._sdk = self._sdk, None
        assert sdk is not None
        try:
            sdk.send_rc_control(0, 0, 0, 0)
            if self._may_be_flying:
                sdk.land()
                self._may_be_flying = False
        except Exception:
            logger.exception("%s could not be landed; land it manually", self)
        finally:
            self._frame_reader = None
            sdk.end()
