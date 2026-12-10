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

"""MicroDuck robotd connection and locomotion limits."""

from dataclasses import dataclass
from math import isfinite

from ..base_velocity import validate_positive
from ..config import RobotConfig


@RobotConfig.register_subclass("microduck")
@dataclass
class MicroDuckConfig(RobotConfig):
    # On-robot socket, or a Unix socket forwarded with ssh -L.
    socket_path: str = "/run/robotd.sock"
    # Direct network mode requires mutual TLS. Omit host to use the Unix socket.
    host: str | None = None
    port: int = 8855
    tls_ca_file: str | None = None
    tls_cert_file: str | None = None
    tls_key_file: str | None = None
    tls_server_name: str | None = None
    connect_timeout_s: float = 5.0
    max_state_age_s: float = 0.5
    state_hz: int = 50
    max_linear_velocity: float = 0.15
    max_lateral_velocity: float = 0.1
    max_angular_velocity: float = 30.0  # deg/s, converted to rad/s on the wire

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.socket_path.strip():
            raise ValueError("socket_path must name robotd's Unix socket.")
        if not 1 <= self.port <= 65535:
            raise ValueError("port must be between 1 and 65535.")
        if self.host is not None:
            if not self.host.strip():
                raise ValueError("host must not be empty.")
            if not all((self.tls_ca_file, self.tls_cert_file, self.tls_key_file)):
                raise ValueError("Direct MicroDuck connections require TLS CA, client certificate and key.")
        elif any((self.tls_ca_file, self.tls_cert_file, self.tls_key_file, self.tls_server_name)):
            raise ValueError("TLS options require host.")
        validate_positive(connect_timeout_s=self.connect_timeout_s, max_state_age_s=self.max_state_age_s)
        if (
            isinstance(self.state_hz, bool)
            or not isinstance(self.state_hz, int)
            or not 1 <= self.state_hz <= 50
        ):
            raise ValueError("state_hz must be an integer between 1 and 50.")
        for limit in (self.max_linear_velocity, self.max_lateral_velocity, self.max_angular_velocity):
            if not isfinite(limit) or limit < 0:
                raise ValueError("Velocity limits must be finite and nonnegative.")
