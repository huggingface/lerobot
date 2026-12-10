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

"""Sourccey protocol-v1 client with no Vulcan runtime imports."""

import logging
import time
from math import isfinite
from typing import TYPE_CHECKING

from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.import_utils import _protobuf_available, _zmq_available, require_package

from ..base_velocity import BASE_AXES, bounded_base_action
from ..robot import Robot
from .config_sourccey import SourcceyClientConfig

if TYPE_CHECKING or _zmq_available:
    import zmq
if TYPE_CHECKING or _protobuf_available:
    from lerobot.transport import sourccey_pb2

logger = logging.getLogger(__name__)
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
POSITION_KEYS = tuple(f"{side}_{joint}.pos" for side in ("left", "right") for joint in JOINTS) + ("z.pos",)
PROTOCOL_VERSION = 1


class SourcceyClient(Robot):
    """Drive an existing Sourccey host using LeRobot's own input devices.

    Base velocities are normalized host-native commands. Arm and lift positions
    retain the host's calibration units. Only explicitly supplied position fields
    are sent; base axes always stop when omitted.
    """

    config_class = SourcceyClientConfig
    name = "sourccey_client"
    record_sent_action = True

    def __init__(self, config: SourcceyClientConfig) -> None:
        require_package("pyzmq", extra="sourccey", import_name="zmq")
        require_package("protobuf", extra="sourccey", import_name="google.protobuf")
        super().__init__(config)
        self.config = config
        self._context: zmq.Context | None = None
        self._commands: zmq.Socket | None = None
        self._states: zmq.Socket | None = None
        self._observation: RobotObservation = {}
        self._state_at = 0.0
        self._targets: dict[str, float] = {}
        self._command_sent = False

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys((*BASE_AXES, *(POSITION_KEYS if self.config.whole_body else ())), float)

    @property
    def observation_features(self) -> dict[str, type]:
        return dict.fromkeys((*POSITION_KEYS, *BASE_AXES), float)

    @property
    def is_connected(self) -> bool:
        return self._context is not None

    @property
    def is_calibrated(self) -> bool:
        return True  # The onboard host owns calibration.

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self._observation = {}
        self._targets = {}
        self._state_at = 0.0
        self._context = zmq.Context()
        try:
            self._commands = self._context.socket(zmq.PUSH)
            self._commands.setsockopt(zmq.LINGER, 100)
            self._commands.setsockopt(zmq.CONFLATE, 1)
            self._commands.setsockopt(zmq.IMMEDIATE, 1)
            self._commands.setsockopt(zmq.SNDTIMEO, 100)
            self._commands.connect(f"tcp://{self.config.remote_ip}:{self.config.port_zmq_cmd}")
            self._states = self._context.socket(zmq.PULL)
            self._states.setsockopt(zmq.LINGER, 0)
            self._states.setsockopt(zmq.CONFLATE, 1)
            self._states.connect(f"tcp://{self.config.remote_ip}:{self.config.port_zmq_observations}")
            self._read_state(self.config.connect_timeout_s)
            if not self._commands.poll(int(self.config.connect_timeout_s * 1000), zmq.POLLOUT):
                raise TimeoutError("Sourccey command socket did not connect.")
        except Exception:
            self.disconnect()
            raise

    def _read_state(self, timeout: float) -> None:
        assert self._states is not None
        if not self._states.poll(max(0, int(timeout * 1000)), zmq.POLLIN):
            raise TimeoutError("No fresh Sourccey telemetry; check the host and network.")
        message = sourccey_pb2.SourcceyRobotState()
        message.ParseFromString(self._states.recv())
        if message.protocol_version != PROTOCOL_VERSION:
            raise ValueError(
                "Sourccey requires the presence-safe protocol-v1 host; legacy hosts are unsupported."
            )
        for field in ("left_arm_joints", "right_arm_joints", "base_position", "base_velocity"):
            if not message.HasField(field):
                raise ValueError(f"Sourccey telemetry is missing {field}.")
        obs = {
            f"{side}_{joint}.pos": float(getattr(getattr(message, f"{side}_arm_joints"), joint))
            for side in ("left", "right")
            for joint in JOINTS
        }
        obs["z.pos"] = float(message.base_position.z_pos)
        obs.update({key: float(getattr(message.base_velocity, key.replace(".", "_"))) for key in BASE_AXES})
        if any(not isfinite(value) for value in obs.values()):
            raise ValueError("Sourccey telemetry contains non-finite values.")
        self._observation = obs
        self._state_at = time.monotonic()

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        self._read_state(self.config.max_state_age_s)
        return dict(self._observation)

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        unknown = action.keys() - self.action_features.keys()
        if unknown:
            raise ValueError(f"Unknown Sourccey action keys: {sorted(unknown)}")
        if time.monotonic() - self._state_at > self.config.max_state_age_s:
            self._read_state(self.config.max_state_age_s)
        sent = bounded_base_action(
            action,
            (
                self.config.max_linear_velocity,
                self.config.max_lateral_velocity,
                self.config.max_angular_velocity,
            ),
        )
        # Preserve direction while keeping the mecanum mix within the host's wheel saturation.
        magnitude = sum(abs(value) for value in sent.values())
        if magnitude > 1:
            sent = {key: value / magnitude for key, value in sent.items()}
        for key in POSITION_KEYS:
            if key not in action:
                continue
            value = float(action[key])
            if not isfinite(value):
                raise ValueError(f"{key} must be finite.")
            present = float(self._observation[key])
            cap = self.config.max_relative_target
            sent[key] = max(present - cap, min(present + cap, value))
            if key == "z.pos":
                sent[key] = max(-100.0, min(100.0, sent[key]))
            elif key.endswith("gripper.pos"):
                sent[key] = max(0.0, min(100.0, sent[key]))
        self._send_patch(sent)
        self._command_sent = True
        self._targets.update({key: value for key, value in sent.items() if key in POSITION_KEYS})
        if self.config.whole_body:
            # Recording has a fixed schema even for a partial command. No omitted target
            # is put on the wire: the initial reference is the last measured position.
            for key in POSITION_KEYS:
                sent.setdefault(key, self._targets.get(key, float(self._observation[key])))
        return sent

    def _send_patch(self, action: dict[str, float]) -> None:
        assert self._commands is not None
        message = sourccey_pb2.SourcceyRobotAction(protocol_version=PROTOCOL_VERSION)
        message.update_fields.extend(action)
        for key, value in action.items():
            if key in BASE_AXES:
                setattr(message.base_target_velocity, key.replace(".", "_"), value)
            elif key == "z.pos":
                message.base_target_position.z_pos = value
            else:
                side, joint = key.removesuffix(".pos").split("_", 1)
                setattr(getattr(message, f"{side}_arm_target_joints"), joint, value)
        self._commands.send(message.SerializeToString())

    def stop(self) -> None:
        if self._commands is not None and self._command_sent:
            self._send_patch(dict.fromkeys(BASE_AXES, 0.0))
            self._command_sent = False

    def disconnect(self) -> None:
        try:
            self.stop()
        except Exception:
            logger.warning(
                "Could not send Sourccey's final zero; the host watchdog must stop the base.", exc_info=True
            )
        finally:
            if self._commands is not None:
                self._commands.close()
                self._commands = None
            if self._states is not None:
                self._states.close()
                self._states = None
            if self._context is not None:
                self._context.term()
                self._context = None
            self._command_sent = False
            self._observation = {}
            self._targets = {}
