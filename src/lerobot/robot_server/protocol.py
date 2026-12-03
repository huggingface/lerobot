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
# Version 2: seeded episodes, observation IDs, replies replayed for a repeated request ID, and moves that
# answer once the robot settles, with an outcome, and a per-episode clock.
PROTOCOL_VERSION = 2
DEFAULT_ENDPOINT = "tcp/127.0.0.1:7450"
# Largest message, in bytes: a few uncompressed camera frames.
DEFAULT_MAX_PAYLOAD_BYTES = 32 * 1024 * 1024


class MoveStatus(StrEnum):
    """How a move or a policy run ended."""

    # A move sent every waypoint and the robot settled or ran out of time, or a policy run ran its course:
    # `outcome` says which, and the reply carries the state measured then.
    COMPLETED = "completed"
    # Nothing moved: the reason names the limit or the request field at fault.
    REFUSED = "refused"
    # A stop, a session close or the server's shutdown ended it early; the robot holds the last target sent.
    CANCELLED = "cancelled"
    # The robot failed; the server sends no further commands until it restarts.
    FAULT = "fault"


class Clock(StrEnum):
    """How time passes during an episode."""

    # The robot moves on at the control rate, as a real robot does: a slow client sees the world change.
    REAL_TIME = "real_time"
    # A sim robot steps only while a move runs, so the world waits for the client. Sim robots only.
    STEPPED = "stepped"


class MoveOutcome(StrEnum):
    """Where a completed move left the robot."""

    # Every joint settled within its tolerance of the target.
    REACHED = "reached"
    # Only gripper joints settled short of their target, as when a gripper closes on an object.
    CONTACT = "contact"
    # Another joint settled short of its target: something blocks the arm. Never reported as a grasp.
    STALLED = "stalled"
    # The robot was still moving when the move's timeout_s ran out.
    TIMED_OUT = "timed_out"


class RunOutcome(StrEnum):
    """Why a completed policy run ended."""

    # The policy ran for the run's max_s.
    TIME_LIMIT = "time_limit"
    # The sim ended its episode: the task succeeded, failed for good or ran out of steps.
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
