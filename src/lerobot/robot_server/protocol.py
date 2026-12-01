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

"""Keys and result statuses shared by the robot server and its client.

Keys carry the protocol version, so a client and a server of different versions never connect.
"""

from enum import StrEnum

from lerobot.transport.protocol import validate_segment

# The robot server's own version, separate from the env server and envelope versions.
# Version 2: seeded episodes, observation IDs, and replies replayed for a repeated request ID.
PROTOCOL_VERSION = 2
DEFAULT_ENDPOINT = "tcp/127.0.0.1:7450"
# Largest message, in bytes: a few uncompressed camera frames.
DEFAULT_MAX_PAYLOAD_BYTES = 32 * 1024 * 1024


class MoveStatus(StrEnum):
    """How a move ended."""

    # Every waypoint was sent; the reply carries the state measured one control step later.
    COMPLETED = "completed"
    # Nothing moved: the reason names the limit or the request field at fault.
    REFUSED = "refused"
    # A stop, a session close or the server's shutdown ended the move early; the robot holds the last waypoint.
    CANCELLED = "cancelled"
    # The robot failed; the server sends no further commands until it restarts.
    FAULT = "fault"


def server_prefix(name: str) -> str:
    """Return the key prefix of the robot server named `name`."""
    return f"lerobot/robot/v{PROTOCOL_VERSION}/{validate_segment(name, 'name')}"


def instance_prefix(name: str, instance: str) -> str:
    """Return the key prefix of one server process (instance)."""
    return f"{server_prefix(name)}/instances/{validate_segment(instance, 'instance')}"


def session_prefix(name: str, instance: str, session: str) -> str:
    """Return the key prefix of one session on a server process."""
    return f"{instance_prefix(name, instance)}/sessions/{validate_segment(session, 'session')}"
