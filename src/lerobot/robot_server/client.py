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

"""Client for the robot server: drive a robot that runs in another process."""

import logging
import uuid
from typing import Any, cast

from lerobot.transport.protocol import CodecLimits, Envelope, MessageType, query_reply
from lerobot.transport.zenoh import ZenohConfig, ZenohTransport

from .protocol import (
    DEFAULT_ENDPOINT,
    DEFAULT_MAX_PAYLOAD_BYTES,
    CheckResult,
    EpisodeResult,
    EpisodeStart,
    MoveResult,
    Observation,
    PolicyResult,
    RobotDescriptor,
    StopResult,
    instance_prefix,
    server_prefix,
    session_prefix,
)

logger = logging.getLogger(__name__)


class RobotClient:
    """One session with a robot server. Requests are never retried.

    `move_joints`, `move_to` and `run_policy` block until they end. Call `stop` from another thread to end them
    early.

    Example:
        ```python
        with RobotClient() as robot:
            descriptor = robot.describe()
            obs = robot.observe(cameras=["front"])
            result = robot.move_joints({"shoulder_pan.pos": 10.0}, timeout_s=5)
            # {"status": "rejected", "reason": "shoulder_pan.pos target 120 is outside its limit [-90, 90]"}
        ```
    """

    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        name: str = "robot",
        timeout_s: float = 10,
        zenoh_config_path: str | None = None,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    ):
        """Store the settings. Nothing connects until `connect`.

        Args:
            endpoint (`str`, *optional*, defaults to `DEFAULT_ENDPOINT`):
                Zenoh endpoint of the server, e.g. `tcp/127.0.0.1:7450`.
            name (`str`, *optional*, defaults to `"robot"`):
                Name the server serves its robot under.
            timeout_s (`float`, *optional*, defaults to `10`):
                Time limit of each request other than a move or policy run, and the extra time their reply may
                take by default: see their `reply_timeout_s`.
            zenoh_config_path (`str`, *optional*):
                Zenoh JSON5 file with TLS and access-control settings.
            max_payload_bytes (`int`, *optional*, defaults to `DEFAULT_MAX_PAYLOAD_BYTES`):
                Largest reply in bytes.
        """
        self.endpoint = endpoint
        self.name = name
        self.timeout_s = timeout_s
        self.transport = ZenohTransport(
            ZenohConfig(
                connect_endpoints=[endpoint],
                config_file=zenoh_config_path,
                max_payload_bytes=max_payload_bytes,
                open_timeout_s=timeout_s,
            )
        )
        self.limits = CodecLimits(
            max_payload_bytes=max_payload_bytes,
            max_tensor_bytes=max_payload_bytes,
            max_decoded_bytes=2 * max_payload_bytes,
        )
        self.instance_id = ""
        self.session_id = ""
        # Only a successful connection supplies the capabilities of the active instance.
        self.descriptor: RobotDescriptor | None = None
        # The last episode this client started, which end_episode ends by default.
        self._episode_id: str | None = None

    def connect(self) -> RobotDescriptor:
        """Open a session and take the robot. No other client can take it until this one closes.

        Returns:
            `RobotDescriptor`: The robot descriptor, as `describe` returns it.
        """
        if self.session_id:
            raise RuntimeError("Robot session already open")
        try:
            self.instance_id = self.describe()["instance_id"]
            body = self._request(
                instance_prefix(self.name, self.instance_id) + "/open",
                MessageType.OPEN,
                {},
                MessageType.ACCEPTED,
            )
        except Exception:
            # `with RobotClient()` never reaches close() when connecting fails.
            self.close()
            raise
        self.session_id = body["session_id"]
        self.descriptor = cast(RobotDescriptor, body["descriptor"])
        # The server holds the robot while this token lives, and frees it when the token disappears.
        self.transport.declare_token(self._prefix + "/client_alive")
        return self.descriptor

    def describe(self) -> RobotDescriptor:
        """Return the robot descriptor: robot type, control rate, joints, cameras and limits."""
        try:
            self.transport.open()
        except Exception as error:  # Zenoh reports an unreachable endpoint with its own error type.
            raise ConnectionError(
                f"Could not connect to a robot server at {self.endpoint} ({error}): start one with "
                "lerobot-robot-server, or check the endpoint"
            ) from error
        return cast(
            RobotDescriptor,
            self._request(
                server_prefix(self.name) + "/describe", MessageType.DESCRIBE, {}, MessageType.DESCRIPTOR
            ),
        )

    def observe(self, cameras: list[str] | None = None) -> Observation:
        """Return the latest observation.

        The observation has the joint `state`, the `target` held, camera `images`, its `observation_id` and
        capture `timestamp`, and in a recorded episode its `frame_index`. With an `end_effector`, it also has the
        end-effector pose (`end_effector`).

        Args:
            cameras (`list[str]`, *optional*):
                Cameras to include. `None` includes every camera, `[]` none.
        """
        return cast(Observation, self._session_request("observe", {"cameras": cameras}))

    def move_joints(
        self,
        targets: dict[str, float],
        timeout_s: float = 10,
        observation_id: int | None = None,
        reply_timeout_s: float | None = None,
    ) -> MoveResult:
        """Move the joints to `targets` and return how the move ended.

        Actions missing from `targets` keep their current target. The server moves each action no faster than
        its `max_velocity`, and replies once the robot has settled.

        Args:
            targets (`dict[str, float]`):
                Positions by action name, in the robot's action units.
            timeout_s (`float`, *optional*, defaults to `10`):
                Longest the move may take, settling included. A longer move is rejected.
            observation_id (`int`, *optional*):
                The observation the move was planned on. The server rejects the move if a stop or reset came
                after that observation, so a plan made before `stop` never runs after it.
            reply_timeout_s (`float`, *optional*):
                Longest to wait for the reply, in wall-clock seconds. Defaults to `timeout_s` plus the client's
                `timeout_s`. A sim steps as fast as it can render, record and run a policy, often slower than real
                time, so give it the wall time its steps take. On a timeout the move may still run: call `stop`.

        Returns:
            `MoveResult`: `status` (`completed`, `rejected`, `cancelled` or `fault`) and `reason`. A completed move
            adds its `outcome`: `reached`, `contact` (only gripper joints stopped short), `blocked`, `timed_out`
            or `episode_end` (the environment ended the episode). A started move adds the measured `state`, the `target`
            held, and the observation's `observation_id`, `timestamp` and `frame_index`.
        """
        return cast(
            MoveResult,
            self._session_request(
                "move_joints",
                {"targets": targets, "timeout_s": timeout_s, "observation_id": observation_id},
                timeout=reply_timeout_s or timeout_s + self.timeout_s,
            ),
        )

    def move_to(
        self,
        targets: dict[str, float],
        gripper: float | None = None,
        timeout_s: float = 10,
        observation_id: int | None = None,
        reply_timeout_s: float | None = None,
    ) -> MoveResult:
        """Move the end effector in a straight line to a pose, and return how the move ended.

        Needs a server with an `end_effector`. The server plans every step before moving, and rejects the whole
        move if any step is out of reach.

        Args:
            targets (`dict[str, float]`):
                Goal by dimension: TCP `x`, `y`, `z` in metres in the robot base frame, and where the gripper
                points, in degrees: `pitch` below horizontal (90 is straight down), `yaw` its heading, and `roll`
                the turn of the jaws about it. Pointing straight down, `yaw` turns the jaws. Missing dimensions keep
                their current value where the arm can hold them: a 5-joint arm's heading follows the TCP.
            gripper (`float`, *optional*):
                Gripper target reached during the move, in its action units.
            timeout_s (`float`, *optional*, defaults to `10`):
                Longest the move may take, settling included.
            observation_id (`int`, *optional*):
                The observation the move was planned on. The server rejects the move if a stop or reset came
                after that observation, so a plan made before `stop` never runs after it.
            reply_timeout_s (`float`, *optional*):
                Longest to wait for the reply, in wall-clock seconds. Defaults to `timeout_s` plus the client's
                `timeout_s`. A sim steps as fast as it can render, record and run a policy, often slower than real
                time, so give it the wall time its steps take. On a timeout the move may still run: call `stop`.

        Returns:
            `MoveResult`: As `move_joints`, plus the end-effector pose reached (`end_effector`) and its distance from
            the goal position (`error_m`). A move that ends farther than `position_tolerance_m` from its goal is
            `blocked`.
        """
        return cast(
            MoveResult,
            self._session_request(
                "move_to",
                {
                    "targets": targets,
                    "gripper": gripper,
                    "timeout_s": timeout_s,
                    "observation_id": observation_id,
                },
                timeout=reply_timeout_s or timeout_s + self.timeout_s,
            ),
        )

    def run_policy(
        self,
        instruction: str | None = None,
        max_s: float = 10,
        observation_id: int | None = None,
        reply_timeout_s: float | None = None,
    ) -> PolicyResult:
        """Run the server's policy for up to `max_s`, and return how the run ended.

        Needs a server with a `policy`. Each run starts from a fresh policy state, and every action passes the
        same limits as a move. `stop` ends a run early.

        Args:
            instruction (`str`, *optional*):
                What the policy is asked to do. Defaults to the active episode's task.
            max_s (`float`, *optional*, defaults to `10`):
                Longest the run may take, in control steps at the server's rate: `max_s × fps` steps, however
                long each takes.
            observation_id (`int`, *optional*):
                The observation the run was decided on. The server rejects the run if a stop or reset came
                after that observation, as for a move.
            reply_timeout_s (`float`, *optional*):
                Longest to wait for the reply, in wall-clock seconds. Defaults to `max_s` plus the client's
                `timeout_s`. A sim steps as fast as it can render, record and run a policy, often slower than real
                time, so give it the wall time its steps take. On a timeout the run may go on: call `stop`.

        Returns:
            `PolicyResult`: The `status`, and for a completed run its `outcome` (`time_limit`, or `episode_end` when the
            environment ended the episode). Also the control `steps` run, and the final state, target and observation.
        """
        return cast(
            PolicyResult,
            self._session_request(
                "run_policy",
                {"instruction": instruction, "max_s": max_s, "observation_id": observation_id},
                timeout=reply_timeout_s or max_s + self.timeout_s,
            ),
        )

    def stop(self) -> StopResult:
        """End the active move or policy run early. The robot holds the last target sent.

        A move planned on an observation from before the stop is then rejected.

        Returns:
            `StopResult`: `cancelled`, whether a move or run was ended, and the `observation_id` taken right after the
            stop: plan the next move from it or a later one.
        """
        return cast(StopResult, self._session_request("stop", {}))

    def check(self) -> CheckResult:
        """Return the active episode's verdict without ending it, to check a claim of success.

        Returns:
            `CheckResult`: The `verdict`, as `end_episode` gives it, and `checks`: the metrics the sim reports for its task,
            e.g. which of its conditions hold. Both are judged only for an attempt at the sim's own task.
        """
        return cast(CheckResult, self._session_request("check", {}))

    def start_episode(
        self, task: str | None = None, seed: int | None = None, task_id: str | None = None, reset: bool = True
    ) -> EpisodeStart:
        """Start an attempt at `task`. A sim robot resets, and a recording server records every control step.

        Reset a real scene by hand before calling this, or pass `reset=False` to go on from where the last
        episode left it.

        Args:
            task (`str`, *optional*):
                What the attempt is about, recorded with the episode. The server never reads it. Leave it out with
                `task_id` to use the instruction the sim gives its own task.
            seed (`int`, *optional*):
                Seed of the sim scene. The same seed gives the same scene. Sim robots only.
            task_id (`str`, *optional*):
                The sim's own task, as the descriptor's `task_id` gives it, when the attempt is at that task. Only
                then does the sim judge the attempt. A sim that records episodes requires it. Sim robots only.
            reset (`bool`, *optional*, defaults to `True`):
                Whether the scene starts afresh. With `False`, a sim robot keeps its world as the last episode
                left it, takes no `seed` or `task_id`, and the attempt is never judged. A sim refuses it once its
                environment has ended its episode, and when it records episodes.

        Returns:
            `EpisodeStart`: The `episode_id`, which `end_episode` sends back, the `episode_index`, whether it is
            `recording`, whether it `reset`, for a reset sim robot the `scene` it reset to (environment, task ID
            and seed), the `task` recorded, and the `task_id` the attempt is judged on, or `None`.
        """
        started = self._session_request(
            "start_episode", {"task": task, "seed": seed, "task_id": task_id, "reset": reset}
        )
        self._episode_id = started["episode_id"]
        return cast(EpisodeStart, started)

    def end_episode(
        self, claim: bool | None = None, episode_id: str | None = None, timeout_s: float = 60
    ) -> EpisodeResult:
        """End the attempt. A recording server saves it, failed attempts included.

        The server decides the `verdict` (`success`, `progress`, `source`). An attempt at the sim's own task, started
        with its `task_id`, is judged by the environment (`source="environment"`), whatever `claim` says. Any other
        attempt, and every attempt on a real robot, has no checker: `success` is `None` (`source="unverified"`).

        The server may have ended the episode already, after a robot fault. Ending it again, or again after a lost
        reply, returns the result the server kept, and saves nothing more.

        Args:
            claim (`bool`, *optional*):
                Whether the client believes the attempt succeeded. Kept apart from the verdict.
            episode_id (`str`, *optional*):
                The episode to end. Defaults to the last one this client started.
            timeout_s (`float`, *optional*, defaults to `60`):
                Time limit for the reply. A recording server replies once the episode is saved, which takes
                longer for longer episodes.

        Returns:
            `EpisodeResult`: The `episode_id`, the `verdict`, the `claim`, what ended the episode (`ended_by`: `client`,
            `fault` or `session_closed`), the `episode_index` and `frames` saved (`None` and 0 when nothing was
            saved), and `save_error` when saving failed.
        """
        body = {"episode_id": episode_id or self._episode_id, "claim": claim}
        return cast(EpisodeResult, self._session_request("end_episode", body, timeout=timeout_s))

    def close(self) -> None:
        """Release the robot and close the connection. Log a warning if the server does not answer."""
        try:
            if self.session_id:
                self._session_request("close", {})
        except Exception as error:
            logger.warning("Could not close the robot session cleanly: %s", error)
        finally:
            self.transport.close()
            self.session_id = ""
            self.instance_id = ""

    def __enter__(self) -> "RobotClient":
        """Connect and take the robot."""
        self.connect()
        return self

    def __exit__(self, *_: Any) -> None:
        """Release the robot."""
        self.close()

    @property
    def _prefix(self) -> str:
        if not self.session_id:
            raise RuntimeError("Robot session is not open: call connect() first")
        return session_prefix(self.name, self.instance_id, self.session_id)

    def _session_request(
        self, operation: str, body: dict[str, Any], timeout: float | None = None
    ) -> dict[str, Any]:
        return self._request(
            f"{self._prefix}/{operation}", MessageType.CONTROL, body, MessageType.ACK, timeout
        )

    def _request(
        self,
        key: str,
        kind: MessageType,
        body: dict[str, Any],
        expected: MessageType,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        request = Envelope(kind, self.instance_id, self.session_id, 0, uuid.uuid4().hex, body)
        reply = query_reply(
            self.transport,
            key,
            request,
            timeout or self.timeout_s,
            expected,
            limits=self.limits,
            check_instance=bool(self.instance_id),
            check_session=bool(self.session_id),
        )
        return reply.body
