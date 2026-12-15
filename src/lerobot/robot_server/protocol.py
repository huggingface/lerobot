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

Keys carry the protocol version. Keep wire values and their typed replies here.
When changing a reply, test it through `RobotClient` and update its public docstring.
Use `NotRequired` for absent fields and `None` for a present field with an unknown value.
"""

from enum import StrEnum
from typing import Any, Literal, NotRequired, TypedDict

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
    # Only gripper joints stopped short. Contact is possible, but a grasp is unverified.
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


class PolicyDescriptor(TypedDict):
    """Identify the policy loaded by the server."""

    type: str
    path: str
    revision: str | None


class EndEffectorDescriptor(TypedDict):
    """Describe the pose dimensions and limits accepted by `move_to`."""

    dimensions: list[str]
    gripper: str | None
    end_effector_bounds: dict[str, list[float]]
    max_linear_velocity: float
    max_angular_velocity: float
    position_tolerance_m: float


class RobotDescriptor(TypedDict):
    """Capabilities advertised by a connected server."""

    name: str
    instance_id: str
    protocol_version: int
    robot_type: str
    fps: int
    joints: list[str]
    cameras: dict[str, list[int]]
    limits: dict[str, dict[str, float]]
    max_move_s: float
    waits_for_client: bool
    records_episodes: bool
    task_id: str | None
    end_effector: EndEffectorDescriptor | None
    policy: PolicyDescriptor | None


class ObservationRef(TypedDict):
    """Link a command to its observation and optional dataset frame."""

    observation_id: int
    timestamp: float
    frame_index: int | None


class Observation(ObservationRef):
    """Measured state, held target and requested camera frames."""

    state: dict[str, float]
    target: dict[str, float]
    sent: dict[str, Any]
    images: dict[str, Any]
    moving: bool
    end_effector: NotRequired[dict[str, float]]


class _ActionResult(TypedDict):
    """Rejected requests can return before the server takes an observation."""

    status: Literal["completed", "rejected", "cancelled", "fault"]
    reason: str
    observation_id: NotRequired[int]
    timestamp: NotRequired[float]
    frame_index: NotRequired[int | None]
    state: NotRequired[dict[str, float]]
    target: NotRequired[dict[str, float]]
    sent: NotRequired[dict[str, Any]]
    end_effector: NotRequired[dict[str, float]]


class MoveResult(_ActionResult):
    """Report how a joint or Cartesian move ended."""

    outcome: NotRequired[Literal["reached", "contact", "blocked", "timed_out", "episode_end"]]
    error_m: NotRequired[float]


class PolicyResult(_ActionResult):
    """Report the control steps executed after a policy run starts."""

    outcome: NotRequired[Literal["time_limit", "episode_end"]]
    steps: NotRequired[int]


class StopResult(TypedDict):
    """Identify the observation at which the server handled a stop."""

    cancelled: bool
    observation_id: int


class Verdict(TypedDict):
    """An unverified task has `success=None` even if the client claims success."""

    success: bool | None
    progress: float | None
    source: str


class CheckResult(TypedDict):
    """Pair a task verdict with its individual measurements."""

    verdict: Verdict
    checks: dict[str, float]


class EpisodeStart(TypedDict):
    """Identify the accepted task and initial scene."""

    episode_id: str
    episode_index: int | None
    recording: bool
    reset: bool
    scene: dict[str, Any] | None
    task: str
    task_id: str | None


class EpisodeResult(TypedDict):
    """Keep the client claim separate from the server verdict."""

    episode_id: str
    episode_index: int | None
    frames: int
    verdict: Verdict
    claim: bool | None
    ended_by: str
    save_error: str | None


def server_prefix(name: str) -> str:
    """Return the key prefix of the robot server named `name`."""
    return f"lerobot/robot/v{PROTOCOL_VERSION}/{validate_segment(name, 'name')}"


def instance_prefix(name: str, instance: str) -> str:
    """Return the key prefix of one server process (instance)."""
    return f"{server_prefix(name)}/instances/{validate_segment(instance, 'instance')}"


def session_prefix(name: str, instance: str, session: str) -> str:
    """Return the key prefix of one session on a server process."""
    return f"{instance_prefix(name, instance)}/sessions/{validate_segment(session, 'session')}"
