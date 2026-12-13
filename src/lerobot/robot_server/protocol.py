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

Keys carry the protocol version, so a client and a server of different versions never talk to each other.
"""

from enum import StrEnum

from lerobot.transport.protocol import validate_segment

# Version of the robot server protocol, separate from the env server and envelope versions.
# Version 2: seeded episodes, observation IDs, replayed replies, and moves that reply once settled.
# Version 3: episode IDs, an episode result kept after a fault or a lost reply, and request IDs bound to their request.
PROTOCOL_VERSION = 3
DEFAULT_ENDPOINT = "tcp/127.0.0.1:7450"
# Largest message, in bytes: a few uncompressed camera frames.
DEFAULT_MAX_PAYLOAD_BYTES = 32 * 1024 * 1024


class MoveStatus(StrEnum):
    """How a move or a policy run ended."""

    # The move or policy run finished: `outcome` says how, and the reply carries the final state.
    COMPLETED = "completed"
    # Nothing moved: `reason` names the limit or request field at fault.
    REJECTED = "rejected"
    # Ended early by a stop, a session close or a shutdown. The robot holds the last target sent.
    CANCELLED = "cancelled"
    # The robot failed. The server sends no more commands until it restarts.
    FAULT = "fault"


class MoveOutcome(StrEnum):
    """Where a completed move left the robot."""

    # Every joint settled within its tolerance of its target.
    REACHED = "reached"
    # Only gripper joints settled short of their target: the gripper closed on an object.
    CONTACT = "contact"
    # Another joint settled short of its target, or after move_to the end effector stopped short of its goal.
    BLOCKED = "blocked"
    # The robot was still moving when timeout_s ran out.
    TIMED_OUT = "timed_out"
    # The environment ended the episode: the task succeeded, failed for good or ran out of steps.
    EPISODE_END = "episode_end"


class RunOutcome(StrEnum):
    """Why a completed policy run ended."""

    # The policy ran for the run's max_s.
    TIME_LIMIT = "time_limit"
    # The environment ended the episode: the task succeeded, failed for good or ran out of steps.
    EPISODE_END = "episode_end"


def server_prefix(name: str) -> str:
    """Return the key prefix of the robot server named `name`."""
    return f"lerobot/robot/v{PROTOCOL_VERSION}/{validate_segment(name, 'name')}"


def instance_prefix(name: str, instance: str) -> str:
    """Return the key prefix of one server process (instance)."""
    return f"{server_prefix(name)}/instances/{validate_segment(instance, 'instance')}"


def session_prefix(name: str, instance: str, session: str) -> str:
    """Return the key prefix of one session on a server process."""
    return f"{instance_prefix(name, instance)}/sessions/{validate_segment(session, 'session')}"
