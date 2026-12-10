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

"""Native client configuration for the Sourccey protocol-v1 host."""

from dataclasses import dataclass
from math import isfinite

from ..base_velocity import validate_positive
from ..config import RobotConfig


@RobotConfig.register_subclass("sourccey_client")
@dataclass
class SourcceyClientConfig(RobotConfig):
    remote_ip: str
    port_zmq_cmd: int = 5555
    port_zmq_observations: int = 5556
    connect_timeout_s: float = 5.0
    max_state_age_s: float = 0.5
    # The host uses normalized motor commands, NOT m/s or deg/s.
    max_linear_velocity: float = 0.2
    max_lateral_velocity: float = 0.2
    max_angular_velocity: float = 0.2
    # Expose both arms, grippers, and the independent lift as position targets.
    whole_body: bool = False
    # Host-native position units: normalized by default, or degrees if configured on host.
    max_relative_target: float = 5.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.remote_ip.strip():
            raise ValueError("remote_ip must name the Sourccey host.")
        for port in (self.port_zmq_cmd, self.port_zmq_observations):
            if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
                raise ValueError("ZMQ ports must be integers between 1 and 65535.")
        validate_positive(
            connect_timeout_s=self.connect_timeout_s,
            max_state_age_s=self.max_state_age_s,
            max_relative_target=self.max_relative_target,
        )
        for limit in (self.max_linear_velocity, self.max_lateral_velocity, self.max_angular_velocity):
            if not isfinite(limit) or not 0 <= limit <= 1:
                raise ValueError("Sourccey velocity limits must be normalized values between 0 and 1.")
