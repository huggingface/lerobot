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

"""Client for the robot server: the calls an agent uses to drive a robot it never holds itself."""

import logging
import uuid
from typing import Any

from lerobot.transport.protocol import CodecLimits, Envelope, MessageType, query_reply
from lerobot.transport.zenoh import ZenohConfig, ZenohTransport

from .protocol import (
    DEFAULT_ENDPOINT,
    DEFAULT_MAX_PAYLOAD_BYTES,
    instance_prefix,
    server_prefix,
    session_prefix,
)

logger = logging.getLogger(__name__)


class RobotClient:
    """One session with a robot server. Requests are never retried.

    `move` blocks until the move ends; `stop` may be called from another thread to end it early.

    Example:
        ```python
        with RobotClient() as robot:
            card = robot.describe()
            obs = robot.observe(cameras=["front"])
            result = robot.move({"shoulder_pan.pos": 10.0}, timeout_s=5)
            # {"status": "refused", "reason": "shoulder_pan.pos target 120 is outside its limit [-90, 90]"}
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
        """Store the settings; nothing connects until `connect`.

        Args:
            endpoint (`str`, *optional*, defaults to `DEFAULT_ENDPOINT`):
                Zenoh endpoint of the server, e.g. `tcp/127.0.0.1:7450`.
            name (`str`, *optional*, defaults to `"robot"`):
                Name the server serves its robot under.
            timeout_s (`float`, *optional*, defaults to `10`):
                Time limit for each request other than `move`, and for the time a move's reply may take
                beyond its own `timeout_s`.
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
        self.card: dict[str, Any] = {}

    def connect(self) -> dict[str, Any]:
        """Take the robot: open a session, which no other client can open until this one closes.

        Returns:
            `dict`: The robot card, as `describe` returns it.
        """
        if self.session_id:
            raise RuntimeError("Robot session already open")
        self.instance_id = self.describe()["instance_id"]
        body = self._request(
            instance_prefix(self.name, self.instance_id) + "/open", MessageType.OPEN, {}, MessageType.ACCEPTED
        )
        self.session_id = body["session_id"]
        self.card = body["card"]
        # The server holds the robot for this client while this token lives, and frees it when it disappears.
        self.transport.declare_token(self._prefix + "/client_alive")
        return self.card

    def describe(self) -> dict[str, Any]:
        """Return the robot card: robot type, control rate, joints, cameras and the limits in force."""
        try:
            self.transport.open()
        except Exception as error:  # Zenoh reports an unreachable endpoint with its own error type.
            raise ConnectionError(
                f"Could not connect to a robot server at {self.endpoint} ({error}): start one with "
                "lerobot-robot-server, or check the endpoint"
            ) from error
        return self._request(
            server_prefix(self.name) + "/describe", MessageType.DESCRIBE, {}, MessageType.DESCRIPTOR
        )

    def observe(self, cameras: list[str] | None = None) -> dict[str, Any]:
        """Return the latest observation, numbered, with its capture time and recorded frame.

        The observation has the joint `state`, the `target` held and camera `images`, with its `observation_id`,
        capture `timestamp` and, during a recorded episode, the `frame_index` it is saved as. A server with an
        `end_effector` adds the gripper pose (`end_effector`).

        Args:
            cameras (`list[str]`, *optional*):
                Cameras to include. `None` includes every camera; `[]` returns joint state only.
        """
        return self._session_request("observe", {"cameras": cameras})

    def move(self, target: dict[str, float], timeout_s: float = 10) -> dict[str, Any]:
        """Move to `target` within the server's limits and return how the move ended.

        Actions left out of `target` keep their current target. The server interpolates at its control rate,
        no faster than each action's `max_speed`, and answers once the robot has settled: `outcome` says
        whether every joint reached its target, a gripper stopped on an object, another joint was blocked, or
        the robot was still moving when `timeout_s` ran out.

        Args:
            target (`dict[str, float]`):
                Positions by action name, in the robot's action units.
            timeout_s (`float`, *optional*, defaults to `10`):
                Longest the move may take, settling included. A move that would take longer at the speed
                limits is refused.

        Returns:
            `dict`: `status` (`completed`, `refused`, `cancelled` or `fault`), `reason`, for a completed move
            its `outcome` (`reached`, `contact`, `stalled` or `timed_out`), and after a started
            move the measured `state`, the `target` the robot holds and that observation's `observation_id`,
            `timestamp` and `frame_index`.
        """
        return self._session_request(
            "move", {"target": target, "timeout_s": timeout_s}, timeout=timeout_s + self.timeout_s
        )

    def move_to(
        self, targets: dict[str, float], gripper: float | None = None, timeout_s: float = 10
    ) -> dict[str, Any]:
        """Move the gripper in a straight line to a pose, and return how the move ended.

        Needs a server with an `end_effector`; the robot card's `end_effector` lists the workspace. The server
        solves the joints for every step and refuses the whole move if a step is out of reach.

        Args:
            targets (`dict[str, float]`):
                Goal by dimension: `x`, `y`, `z` in metres in the robot's base frame, `pitch` in degrees below
                horizontal (90 points the gripper straight down) and `roll` in the roll joint's units. Dimensions
                left out keep their current value.
            gripper (`float`, *optional*):
                Gripper target to reach on the way, in its action units.
            timeout_s (`float`, *optional*, defaults to `10`):
                Longest the move may take, settling included.

        Returns:
            `dict`: As `move`, plus the gripper pose reached (`end_effector`) and its distance from the goal
            position (`error_m`).
        """
        return self._session_request(
            "move_to",
            {"targets": targets, "gripper": gripper, "timeout_s": timeout_s},
            timeout=timeout_s + self.timeout_s,
        )

    def run_policy(self, instruction: str | None = None, max_s: float = 10) -> dict[str, Any]:
        """Run the server's policy for up to `max_s`, and return how the run ended.

        Needs a server with a `policy`; the robot card's `policy` names it. Each run starts from a fresh policy
        state, and every action passes the same limits as a move. `stop` ends a run early.

        Args:
            instruction (`str`, *optional*):
                What the policy is asked to do. Defaults to the active episode's task.
            max_s (`float`, *optional*, defaults to `10`):
                Longest the run may take, in control steps at the server's rate.

        Returns:
            `dict`: The `status`; when completed, the `outcome` (`time_limit`, or `episode_end` when a sim ended
            its episode); the control `steps` run; and the state, target and observation measured at the end.
        """
        return self._session_request(
            "run_policy",
            {"instruction": instruction, "max_s": max_s},
            timeout=max_s + self.timeout_s,
        )

    def stop(self) -> dict[str, Any]:
        """End the active move or policy run early; the robot holds the last target sent.

        Returns whether one was ended.
        """
        return self._session_request("stop", {})

    def start_episode(self, task: str, seed: int | None = None, clock: str = "real_time") -> dict[str, Any]:
        """Start an attempt at `task`: a sim robot resets, and a recording server records every control step.

        Reset a real scene by hand before calling this; only a sim robot takes a `seed`, and the same seed gives
        the same scene. With `clock="stepped"` a sim robot steps only while a move runs, so the world waits
        while the client thinks; `"real_time"` keeps it running, as a real robot does. Returns the
        `episode_index`, whether it is `recording`, the `clock`, and for a sim robot the `scene` it reset to
        (environment, task and seed).
        """
        return self._session_request("start_episode", {"task": task, "seed": seed, "clock": clock})

    def end_episode(self, claim: bool | None = None, timeout_s: float = 60) -> dict[str, Any]:
        """End the attempt. A recording server saves it, failed attempts included.

        The server decides the `verdict` (`success`, `progress`, `source`): a sim robot from its sim, whatever
        `claim` says. `claim` is whether the client believes it succeeded, returned and kept apart from the
        verdict; a real robot has no checker yet, so its verdict is the claim, with `source="client"`.

        Args:
            claim (`bool`, *optional*):
                Whether the client believes it succeeded.
            timeout_s (`float`, *optional*, defaults to `60`):
                Time limit for the reply. A recording server answers once the episode is saved, and encoding
                its videos takes longer the longer the episode ran.
        """
        return self._session_request("end_episode", {"claim": claim}, timeout=timeout_s)

    def close(self) -> None:
        """Release the robot and close the connection. If the server doesn't answer, log a warning instead."""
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
