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

from __future__ import annotations

import logging
import socket
import time
from functools import cached_property
from math import degrees, isfinite, radians
from typing import TYPE_CHECKING

from lerobot.cameras import DepthCamera, make_cameras_from_configs
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.errors import DeviceNotConnectedError
from lerobot.utils.import_utils import _menlo_sdk_available, require_package

from ..robot import Robot
from .camera_asimov import AsimovCamera
from .config_asimov import AsimovConfig
from .constants import ASIMOV_JOINTS, BASE_ACTIONS

if TYPE_CHECKING or _menlo_sdk_available:
    import menlo.asimov as menlo
else:
    menlo = None

logger = logging.getLogger(__name__)


def _local_address_for_robot(host: str, port: int) -> str:
    """Ask the OS for the route's local IPv4 address without sending a datagram."""
    try:
        # Match the SDK's IPv4 UDP transport. UDP connect selects a route locally;
        # it neither sends a robot command nor checks that the robot is online.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((host, port))
            return sock.getsockname()[0]
    except OSError as exc:
        raise ConnectionError(
            f"Cannot select a local telemetry address for {host!r}. "
            "Check robot.host and the network route, or set --robot.state_host to your computer's IP."
        ) from exc


def _same_host(first: str, second: str) -> bool:
    """Whether two names or addresses resolve to a common address (e.g. albert.local and its IP)."""
    if first == second:
        return True
    try:
        resolved = [{info[4][0] for info in socket.getaddrinfo(host, None)} for host in (first, second)]
    except OSError:
        return False
    return bool(resolved[0] & resolved[1])


class Asimov(Robot):
    """Asimov 1 with onboard balancing and bounded velocity commands.

    Connect only observes. An operator must put the robot in MOVE using Asimov
    Manager before sending actions. Joint positions are observations in radians;
    locomotion actions follow LeRobot's mobile-base convention (m/s, m/s, deg/s).
    """

    config_class = AsimovConfig
    name = "asimov"
    record_sent_action: bool = True

    def __init__(self, config: AsimovConfig) -> None:
        require_package("menlo-sdk", extra="asimov", import_name="menlo")
        super().__init__(config)
        self.config = config
        # The Menlo SDK's robot client class, opened in connect(). A sim robot swaps it.
        self._Robot = menlo.Robot
        self._client: menlo.Robot | None = None
        self.cameras = make_cameras_from_configs(config.cameras)
        self._warned_clamping = False
        # Validate camera names before any resources are opened.
        _ = self.observation_features

    @cached_property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(BASE_ACTIONS, float)

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        features: dict[str, type | tuple] = dict.fromkeys((f"{name}.pos" for name in ASIMOV_JOINTS), float)
        for group, axes in (("gravity", "xyz"), ("gyro", "xyz"), ("quat", "wxyz")):
            features.update(dict.fromkeys((f"imu.{group}.{axis}" for axis in axes), float))
        features.update({"mode": float, "faulted": float})
        for name, cfg in self.config.cameras.items():
            camera_features = {}
            if getattr(cfg, "use_rgb", True):
                camera_features[name] = (cfg.height, cfg.width, 3)
            if getattr(cfg, "use_depth", False):
                camera_features[f"{name}_depth"] = (cfg.height, cfg.width, 1)
            if features.keys() & camera_features.keys():
                raise ValueError(f"Camera {name!r} collides with another observation feature.")
            features.update(camera_features)
        return features

    @property
    def is_connected(self) -> bool:
        # Resource ownership, including after SDK link loss, so callers still clean up.
        # The SDK's live connection is checked before every observation and action.
        return self._client is not None or any(camera.is_connected for camera in self.cameras.values())

    @property
    def is_calibrated(self) -> bool:
        return True  # Calibration belongs to Asimov's firmware/Manager.

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        """Do not change posture, gains, or onboard calibration on connection."""

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        onboard_video = any(isinstance(camera, AsimovCamera) for camera in self.cameras.values())
        livekit = None
        if onboard_video:
            livekit = self._onboard_video_credentials()
        state_host = self.config.state_host
        if state_host is None and self.config.host is not None:
            state_host = _local_address_for_robot(self.config.host, self.config.command_port)
        logger.info(
            "Asimov telemetry receiver: %s:%s. Set Asimov Manager's udp-state-host to this computer's IP.",
            state_host,
            self.config.state_port,
        )
        connection = menlo.ConnectionConfig(
            udp=menlo.UdpConfig(
                host=self.config.host,
                command_port=self.config.command_port,
                state_bind=(state_host, self.config.state_port),
                state_source=self.config.host,
                version_port=self.config.version_port,
                version_timeout=self.config.connect_timeout_s,
            ),
            livekit=livekit,
        )
        self._client = self._Robot(
            connection,
            limits=menlo.Limits(
                vx=self.config.max_linear_velocity,
                vy=self.config.max_lateral_velocity,
                vyaw=radians(self.config.max_angular_velocity),
            ),
        )
        try:
            self._client.connect(
                "hybrid" if onboard_video else "udp", timeout=self.config.connect_timeout_s, persist=False
            )
            if tuple(self._client.info.joint_names or ()) != ASIMOV_JOINTS:
                raise ValueError("Expected the Asimov 1 25-joint body reported by menlo-sdk 0.1.x.")
            self._observation_from_state(self._get_state(wait_for_fresh=True))
            for camera in self.cameras.values():
                if isinstance(camera, AsimovCamera):
                    camera.connect(stream=self._client.camera)
                else:
                    camera.connect()
        except BaseException:
            try:
                self.disconnect()
            except Exception:
                logger.exception("Failed to clean up Asimov after connection failure")
            raise

    def _onboard_video_credentials(self) -> menlo.LiveKitConfig | menlo.ManagerConfig:
        """Manager credentials for the robot at `host`, never for another saved robot."""
        if self.config.sdk_robot is None:
            raise ValueError(
                "Onboard video requires --robot.sdk_robot naming this robot's Menlo SDK profile."
            )
        # MENLO_* environment variables take precedence over the named profile.
        profile = menlo.ConnectionConfig.from_environment(robot=self.config.sdk_robot)
        if profile.livekit is None:
            raise ValueError("Onboard video requires a Menlo SDK profile with Manager credentials.")
        profile_host = profile.udp.host if profile.udp is not None else None
        if profile_host is None or self.config.host is None or not _same_host(profile_host, self.config.host):
            raise ValueError(
                f"Menlo SDK profile {self.config.sdk_robot!r} is for {profile_host or 'no UDP host'}, "
                f"not robot.host={self.config.host}: video and control must come from the same robot."
            )
        return profile.livekit

    def _get_state(self, *, wait_for_fresh: bool = False) -> menlo.State:
        deadline = time.monotonic() + (self.config.state_read_timeout_s if wait_for_fresh else 0.0)
        while True:
            if self._client is None or not self._client.connected:
                raise DeviceNotConnectedError(
                    "Asimov's SDK connection is closed or lost. Reconnect the robot."
                )
            state = self._client.get_state()
            age = state.age_s
            if isfinite(age) and age <= self.config.max_state_age_s:
                return state
            remaining = deadline - time.monotonic()
            if not isfinite(age) or remaining <= 0:
                raise RuntimeError(
                    f"Asimov telemetry is stale (age {age:.3f}s, limit {self.config.max_state_age_s:.3f}s); "
                    "refusing to use it. Check the robot's UDP telemetry and network connection."
                )
            # Only observations wait. Do not refresh motion: the SDK's command hold expires.
            time.sleep(min(0.01, remaining))

    def _observation_from_state(self, state: menlo.State) -> RobotObservation:
        if tuple(joint.name for joint in state.joints) != ASIMOV_JOINTS:
            raise ValueError("Asimov joint names/order changed; refusing an inconsistent observation.")
        observation: RobotObservation = {f"{joint.name}.pos": float(joint.pos) for joint in state.joints}
        for group, axes in (("gravity", "xyz"), ("gyro", "xyz"), ("quat", "wxyz")):
            values = getattr(state, group)
            if values is None or len(values) != len(axes):
                raise ValueError(f"Asimov telemetry is missing IMU {group}.")
            observation.update(
                {f"imu.{group}.{axis}": float(value) for axis, value in zip(axes, values, strict=True)}
            )
        if any(not isfinite(value) for value in observation.values()):
            raise ValueError("Asimov telemetry contains non-finite values.")
        observation.update({"mode": float(state.mode), "faulted": float(state.faulted)})
        return observation

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        observation = self._observation_from_state(self._get_state(wait_for_fresh=True))
        waited_for_camera = False
        for name, camera in self.cameras.items():
            if getattr(camera, "use_rgb", True):
                try:
                    observation[name] = camera.read_latest()
                except TimeoutError:
                    if not isinstance(camera, AsimovCamera):
                        raise
                    # LiveKit may briefly stall. Wait for a new frame rather than save
                    # the stale one; no commands are refreshed during this bounded wait.
                    observation[name] = camera.read()
                    waited_for_camera = True
            if isinstance(camera, DepthCamera) and camera.use_depth:
                observation[f"{name}_depth"] = camera.read_latest_depth()
        if waited_for_camera:
            # A recovered image must not be paired with state from before the wait.
            observation.update(self._observation_from_state(self._get_state(wait_for_fresh=True)))
        return observation

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        unknown = action.keys() - self.action_features.keys()
        if unknown:
            raise ValueError(f"Unknown Asimov action keys: {sorted(unknown)}")
        # Omitted axes stop; never inherit a preceding nonzero command.
        values = {key: float(action.get(key, 0.0)) for key in BASE_ACTIONS}
        if any(not isfinite(value) for value in values.values()):
            raise ValueError("Asimov velocities must be finite.")
        state = self._get_state()
        if state.faulted or state.mode != menlo.Mode.MOVE:
            raise RuntimeError("Asimov must be in MOVE without faults. Prepare it using Asimov Manager.")
        client = self._client
        if client is None:
            raise DeviceNotConnectedError("Asimov's SDK connection is closed. Reconnect the robot.")
        sent = client.set_velocity(
            vx=values["x.vel"],
            vy=values["y.vel"],
            vyaw=radians(values["theta.vel"]),
            duration=self.config.command_timeout_s,
            wait=False,
            timeout=0.0,
        )
        # Sent.command includes SDK clamping. Sent is not a firmware acknowledgement.
        command = sent.command
        if not isinstance(command, menlo.Velocity):
            raise TypeError("Menlo SDK returned a non-velocity command.")
        sent_values = {"x.vel": command.vx, "y.vel": command.vy, "theta.vel": degrees(command.vyaw)}
        if not self._warned_clamping and any(
            abs(sent_values[key] - values[key]) > 1e-6 for key in BASE_ACTIONS
        ):
            logger.warning(
                "Asimov clamped %s to %s. Keep teleop speeds within "
                "max_linear_velocity, max_lateral_velocity and max_angular_velocity.",
                values,
                sent_values,
            )
            self._warned_clamping = True
        return sent_values

    def disconnect(self) -> None:
        """The SDK sends zero before closing; never STAND or DAMP a balancing biped."""
        errors: list[Exception] = []
        if self._client is not None:
            try:
                self._client.close()
                self._client = None
            except Exception as exc:
                errors.append(exc)
        for camera in self.cameras.values():
            if camera.is_connected:
                try:
                    camera.disconnect()
                except Exception as exc:
                    errors.append(exc)
        if errors:
            raise errors[0]
