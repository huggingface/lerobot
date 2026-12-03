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

"""Serve one robot to one client at a time. One thread owns the robot, its limits and its recording."""

import logging
import math
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from queue import Empty
from threading import Event
from typing import Any

import numpy as np

from lerobot.configs import FeatureType, PreTrainedConfig, parser
from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.datasets import LeRobotDataset
from lerobot.inference import SyncInferenceEngine
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.policies import get_policy_class, make_pre_post_processors
from lerobot.processor import policy_output_to_transition, transition_to_policy_action
from lerobot.robots import Robot, RobotConfig, make_robot_from_config
from lerobot.robots.utils import check_control_rate, episode_ended, start_episode
from lerobot.transport.protocol import (
    CodecLimits,
    Envelope,
    ErrorCode,
    MessageType,
    ProtocolError,
    decode_message,
    encode_message,
    validate_segment,
)
from lerobot.transport.zenoh import (
    BoundedSubscriber,
    PendingQuery,
    PresenceEvent,
    PresenceToken,
    ZenohConfig,
    ZenohTransport,
)
from lerobot.utils.constants import ACTION, OBS_STATE, OBS_STR, SUCCESS
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features
from lerobot.utils.robot_utils import precise_sleep

from .kinematics import DIMENSIONS, EndEffectorConfig, GripperKinematics, MoveToRefusedError
from .protocol import (
    DEFAULT_ENDPOINT,
    PROTOCOL_VERSION,
    Clock,
    MoveOutcome,
    MoveStatus,
    RunOutcome,
    instance_prefix,
    server_prefix,
    session_prefix,
)

logger = logging.getLogger(__name__)

# Replies kept for clients that repeat a request; a repeat older than this many replies runs again.
_REMEMBERED_REPLIES = 128
# The robot has settled once every joint moves slower than this fraction of its max_speed for this many steps.
_STILL_FRACTION = 0.05
_STILL_STEPS = 3
# Time a move's reply may take beyond its own duration: one control step, and the episode save it may wait behind.
_MOVE_REPLY_MARGIN_S = 30.0


@dataclass
class JointLimit:
    """Position range and speed cap of one action, in the robot's own action units.

    Args:
        min (`float`):
            Lowest target the server sends.
        max (`float`):
            Highest target the server sends.
        max_speed (`float`):
            Largest change of target per second.
        tolerance (`float`, *optional*, defaults to `2.0`):
            Largest distance from its target at which a settled joint counts as having reached it.
    """

    min: float
    max: float
    max_speed: float
    tolerance: float = 2.0


@dataclass
class RobotServerConfig:
    """Robot to serve, its limits, the control rate and where attempts are recorded.

    Args:
        robot (`RobotConfig`):
            The robot, real or `sim`. It must take position targets (`supports_position_hold`), each with an
            observation of the same name: the server holds the robot by sending its last target every step.
        limits (`dict[str, JointLimit]`, *optional*):
            One limit per action name. Required for every action; no client call can change them.
        fps (`int`, *optional*, defaults to `30`):
            Control rate: while a client is connected, the server sends one target per step and records one
            frame per step of an episode.
        name (`str`, *optional*, defaults to `"robot"`):
            Name clients find this server under.
        zenoh (`ZenohConfig`, *optional*):
            Network settings. Listens on `tcp/127.0.0.1:7450` by default.
        dataset (`DatasetRecordConfig`, *optional*):
            Where episodes are recorded. Uses `repo_id`, `root`, `video`, `push_to_hub`, `private`, `tags`
            and the encoder and image-writer settings; episodes are recorded at `fps`, and their task comes
            from the client. Without it, episodes only reset a sim robot.
        max_move_s (`float`, *optional*, defaults to `30`):
            Longest a single move may take.
        initial_presence_timeout_s (`float`, *optional*, defaults to `10`):
            How long a new session waits for its client to announce itself before it is closed.
        end_effector (`EndEffectorConfig`, *optional*):
            The gripper, its URDF and how it may move. Enables `move_to` and adds the gripper's pose to
            observations and move results; needs the `kinematics` extra.
        policy (`PreTrainedConfig`, *optional*):
            The policy `run_policy` runs, from `--policy.path` (a Hub repository or a local directory, pinned
            with `--policy.pretrained_revision`). It takes this robot's observations and gives its actions, as a
            policy trained on episodes this server recorded does. Its actions pass the same limits as moves.
    """

    robot: RobotConfig
    limits: dict[str, JointLimit] = field(default_factory=dict)
    fps: int = 30
    name: str = "robot"
    zenoh: ZenohConfig = field(default_factory=lambda: ZenohConfig(listen_endpoints=[DEFAULT_ENDPOINT]))
    dataset: DatasetRecordConfig | None = None
    max_move_s: float = 30
    initial_presence_timeout_s: float = 10
    end_effector: EndEffectorConfig | None = None
    policy: PreTrainedConfig | None = None

    def __post_init__(self) -> None:
        """Load the policy config, then reject a bad name, rate, move bound, limits or endpoint."""
        policy_path = parser.get_path_arg("policy")
        if policy_path:
            overrides = parser.get_yaml_overrides("policy") + (parser.get_cli_overrides("policy") or [])
            self.policy = PreTrainedConfig.from_pretrained(
                policy_path, revision=parser.get_pretrained_revision("policy"), cli_overrides=overrides
            )
        validate_segment(self.name, "name")
        if not self.fps > 0 or not self.max_move_s > 0:
            raise ValueError("fps and max_move_s must be positive")
        for joint, limit in self.limits.items():
            values = (limit.min, limit.max, limit.max_speed, limit.tolerance)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Limits of {joint} must be finite")
            if not limit.min < limit.max or not limit.max_speed > 0 or not limit.tolerance > 0:
                raise ValueError(
                    f"Limits of {joint} need min < max, a positive max_speed and a positive tolerance"
                )
        if self.end_effector is not None:
            ee = self.end_effector
            unlimited = [a for a in [*ee.joints, ee.roll_joint, ee.gripper] if a and a not in self.limits]
            if unlimited:
                raise ValueError(f"end_effector names actions without a limit: {unlimited}")
        if self.dataset is not None and not self.dataset.repo_id:
            raise ValueError("--dataset.repo_id is required to record episodes")
        self.zenoh.validate()

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        """Let `--policy.path` load the policy's config from the Hub or a local directory."""
        return ["policy"]


def _refused(reason: str) -> dict[str, Any]:
    return {"status": MoveStatus.REFUSED, "reason": reason}


class RobotServer:
    """Serve one robot. Only the thread running `serve` touches the robot and the dataset.

    While a client is connected, the server sends one target per control step: the next waypoint of the
    active move or the policy's next action, otherwise the last target, so the robot holds position while the
    client thinks. Without a client it sends nothing. During a `stepped` episode a sim robot is stepped only
    while a move or a policy run is active.
    """

    def __init__(self, config: RobotServerConfig):
        """Build the robot and the transport. Nothing connects until `serve`."""
        self.config = config
        self.instance_id = uuid.uuid4().hex
        self.limits = CodecLimits(
            max_payload_bytes=config.zenoh.max_payload_bytes,
            max_tensor_bytes=config.zenoh.max_payload_bytes,
            max_decoded_bytes=2 * config.zenoh.max_payload_bytes,
        )
        self.robot: Robot = make_robot_from_config(config.robot)
        self.transport = ZenohTransport(config.zenoh)
        self.ready = Event()
        self._stop = Event()
        self.joints = list(self.robot.action_features)
        self.cameras = [key for key, ft in self.robot.observation_features.items() if isinstance(ft, tuple)]
        self.dataset: LeRobotDataset | None = None
        self.kinematics: GripperKinematics | None = None
        # The configured policy, run inline on the control thread, and the observation features it reads.
        self.policy: SyncInferenceEngine | None = None
        self._policy_features: dict[str, dict] = {}
        # Set when the robot fails; after that the server sends nothing and refuses every move.
        self.fault: str | None = None
        # The connected client's session, its key prefix and presence signals.
        self._session_id = ""
        self._session_prefix = ""
        self._presence: BoundedSubscriber[PresenceEvent] | None = None
        self._token: PresenceToken | None = None
        self._presence_established = False
        self._opened_at = 0.0
        # The target sent at every step, and the latest observation with its number, capture time and, once
        # recorded, its frame in the active episode.
        self._target: dict[str, float] = {}
        self._observation: RobotObservation = {}
        self._observation_id = 0
        self._observed_at = 0.0
        self._observation_frame: int | None = None
        # Replies by (session, request ID), sent again when a client repeats a request instead of running it twice.
        self._replies: OrderedDict[tuple[str, str], Envelope] = OrderedDict()
        # The active move: its waiting query and the waypoints not yet sent.
        self._move_query: PendingQuery | None = None
        self._move_request: Envelope | None = None
        self._waypoints: list[dict[str, float]] = []
        # How time passes in the active episode; real time outside episodes.
        self._clock = Clock.REAL_TIME
        # Once its waypoints are sent, the move waits for the robot to settle until this monotonic deadline.
        self._move_deadline = 0.0
        self._still_steps = 0
        # The gripper pose the active move_to aims for, to report how far from it the robot settled.
        self._move_goal: dict[str, float] | None = None
        # Control steps the active policy run has left, and has run; None when no policy runs.
        self._run_steps_left: int | None = None
        self._run_steps = 0
        # The active episode's task; its last frame waits for the verdict before it is added.
        self._task: str | None = None
        self._last_frame: dict[str, Any] | None = None
        self._frames = 0

    def serve(self, should_stop: Callable[[], bool] | None = None) -> None:
        """Connect the robot and answer requests until stopped. Every robot call happens on this thread."""
        try:
            self.transport.open()
            self._check_robot()
            if self.config.end_effector is not None:
                limits = {action: (limit.min, limit.max) for action, limit in self.config.limits.items()}
                self.kinematics = GripperKinematics(self.config.end_effector, limits)
            if self.config.policy is not None:
                self.policy = self._load_policy(self.config.policy)
            self.robot.connect(calibrate=False)
            if not self.robot.is_calibrated:
                raise RuntimeError(
                    f"{self.robot}'s motors do not match its calibration file: run lerobot-calibrate first. "
                    "The robot server never prompts for calibration."
                )
            if self.config.dataset is not None:
                self.dataset = self._create_dataset(self.config.dataset)
            prefix = server_prefix(self.config.name)
            instance = instance_prefix(self.config.name, self.instance_id)
            describe = self.transport.declare_queryable(prefix + "/describe", reply_timeout=10)
            requests = self.transport.declare_queryable(
                instance + "/**", reply_timeout=self.config.max_move_s + _MOVE_REPLY_MARGIN_S
            )
            self.transport.declare_token(instance + "/alive")
            logger.info(
                "Serving %s as %r at %d Hz on %s",
                self.robot,
                self.config.name,
                self.config.fps,
                ", ".join(self.config.zenoh.listen_endpoints or self.config.zenoh.connect_endpoints),
            )
            self.ready.set()
            period = 1 / self.config.fps
            next_step = time.perf_counter()
            while not self._stop.is_set() and not (should_stop is not None and should_stop()):
                for channel in (describe, requests):
                    for _ in range(8):
                        try:
                            pending = channel.get()
                        except Empty:
                            break
                        self._reply(pending)
                self._watch_client()
                # A stepped sim waits for the client: nothing is sent, observed or recorded between moves.
                waiting = self._clock is Clock.STEPPED and self._move_query is None
                if self._session_id and self.fault is None and not waiting:
                    self._step()
                next_step += period
                now = time.perf_counter()
                # A late step starts the schedule again rather than rushing to catch up.
                next_step = max(next_step, now)
                precise_sleep(next_step - now)
        finally:
            try:
                if self._session_id:
                    self._close_session()
            finally:
                try:
                    if self.robot.is_connected:
                        self.robot.disconnect()
                finally:
                    self._finalize_dataset()
                    self.transport.close()

    def stop(self) -> None:
        """Ask `serve` to end the session, disconnect the robot and return. Safe to call from another thread."""
        self._stop.set()

    def describe(self) -> dict[str, Any]:
        """Return the robot card: what the robot is, how it is driven and the limits in force."""
        features = self.robot.observation_features
        return {
            "name": self.config.name,
            "instance_id": self.instance_id,
            "interface_version": PROTOCOL_VERSION,
            "robot_type": self.robot.robot_type,
            "fps": self.config.fps,
            "joints": self.joints,
            "cameras": {camera: list(features[camera]) for camera in self.cameras},
            "limits": {
                joint: {
                    "min": limit.min,
                    "max": limit.max,
                    "max_speed": limit.max_speed,
                    "tolerance": limit.tolerance,
                }
                for joint, limit in self.config.limits.items()
            },
            "max_move_s": self.config.max_move_s,
            "records_episodes": self.dataset is not None,
            "end_effector": self._end_effector_card(),
            "policy": self._policy_card(),
        }

    def _end_effector_card(self) -> dict[str, Any] | None:
        """What `move_to` takes: its dimensions, the workspace and the speed, or None without an end effector."""
        ee = self.config.end_effector
        if ee is None:
            return None
        return {
            "dimensions": [d for d in DIMENSIONS if d != "roll" or ee.roll_joint is not None],
            "gripper": ee.gripper,
            "workspace_min_m": ee.workspace_min_m,
            "workspace_max_m": ee.workspace_max_m,
            "max_linear_speed": ee.max_linear_speed,
            "position_tolerance_m": ee.position_tolerance_m,
        }

    def _policy_card(self) -> dict[str, Any] | None:
        """What `run_policy` runs: the policy's type and pinned source, or None without a policy."""
        policy = self.config.policy
        if policy is None:
            return None
        return {
            "type": policy.type,
            "path": str(policy.pretrained_path),
            "revision": policy.pretrained_revision,
        }

    def _check_robot(self) -> None:
        """Refuse a robot the server cannot hold or limit: each action needs a measured position and a limit."""
        check_control_rate(self.robot, self.config.fps, "--fps")
        if not self.robot.supports_position_hold:
            raise ValueError(
                f"The robot server drives robots that take position targets, and {self.robot} does not declare "
                "`supports_position_hold`: it holds the robot by sending the last target every step, which "
                "would move a robot that takes each action as a change of position"
            )
        features = self.robot.observation_features
        unmeasured = [joint for joint in self.joints if features.get(joint) is not float]
        if unmeasured:
            raise ValueError(
                f"The robot server drives position-controlled robots: actions {unmeasured} have no observation "
                "of the same name"
            )
        missing = sorted(set(self.joints) - set(self.config.limits))
        unknown = sorted(set(self.config.limits) - set(self.joints))
        if missing or unknown:
            raise ValueError(
                f"Give exactly one limit per action of {self.robot}: missing {missing}, unknown {unknown}"
            )

    def _create_dataset(self, cfg: DatasetRecordConfig) -> LeRobotDataset:
        """Create the dataset episodes are recorded into: robot observations, sent actions and the verdict."""
        features = {
            **hw_to_dataset_features(self.robot.observation_features, OBS_STR, cfg.video),
            **hw_to_dataset_features(self.robot.action_features, ACTION),
            # The last frame of an episode carries its verdict, as lerobot-eval records success.
            SUCCESS: {"dtype": "bool", "shape": (1,), "names": None},
        }
        cfg.stamp_repo_id()
        return LeRobotDataset.create(
            cfg.repo_id,
            self.config.fps,
            root=cfg.root,
            robot_type=self.robot.robot_type,
            features=features,
            use_videos=cfg.video,
            image_writer_processes=cfg.num_image_writer_processes,
            image_writer_threads=cfg.num_image_writer_threads_per_camera * len(self.cameras),
            batch_encoding_size=cfg.video_encoding_batch_size,
            rgb_encoder=cfg.rgb_encoder,
            depth_encoder=cfg.depth_encoder,
            encoder_threads=cfg.encoder_threads,
            streaming_encoding=cfg.streaming_encoding,
            encoder_queue_maxsize=cfg.encoder_queue_maxsize,
        )

    def _load_policy(self, config: PreTrainedConfig) -> SyncInferenceEngine:
        """Load the policy and its processors, refusing one that needs inputs or actions this robot lacks."""
        features = hw_to_dataset_features(self.robot.observation_features, OBS_STR)
        cameras = {key for key, ft in (config.input_features or {}).items() if ft.type is FeatureType.VISUAL}
        if not cameras <= set(features):
            raise ValueError(
                f"The policy reads cameras {sorted(cameras - set(features))} that {self.robot} does not have; "
                f"it has {sorted(key for key in features if key != OBS_STATE)}"
            )
        policy_features = {**(config.input_features or {}), **(config.output_features or {})}
        expected = {OBS_STATE: tuple(features[OBS_STATE]["shape"]), ACTION: (len(self.joints),)}
        for key, shape in expected.items():
            feature = policy_features.get(key)
            if feature is not None and tuple(feature.shape) != shape:
                raise ValueError(
                    f"The policy's {key} has shape {tuple(feature.shape)}; {self.robot} gives {shape}"
                )
        if config.pretrained_path is None:
            raise ValueError("The policy needs weights: set --policy.path")
        policy = get_policy_class(config.type).from_pretrained(
            config.pretrained_path, config=config, revision=config.pretrained_revision
        )
        policy.to(config.device).eval()
        preprocessor, postprocessor = make_pre_post_processors(
            config,
            pretrained_path=config.pretrained_path,
            pretrained_revision=config.pretrained_revision,
            preprocessor_overrides={"device_processor": {"device": config.device}},
        )
        self._policy_features = features
        return SyncInferenceEngine(
            policy,
            preprocessor,
            postprocessor,
            dataset_features=features,
            ordered_action_keys=self.joints,
            task="",
            device=config.device,
            robot_type=self.robot.robot_type,
        )

    def _finalize_dataset(self) -> None:
        """Close the dataset files and push it if configured."""
        if self.dataset is None or self.config.dataset is None:
            return
        self.dataset.finalize()
        if self.config.dataset.push_to_hub and self.dataset.num_episodes > 0:
            self.dataset.push_to_hub(tags=self.config.dataset.tags, private=self.config.dataset.private)

    def _step(self) -> None:
        """Observe, send the next target and record the frame. A robot error is a fault."""
        try:
            previous = self._state() if self._observation else None
            self._observe()
            running = self._run_steps_left is not None
            # Every waypoint was sent: the move waits for the robot to settle on the last one.
            settling = self._move_query is not None and not self._waypoints and not running
            if running:
                self._target = self._policy_target()
            elif self._waypoints:
                self._target = self._waypoints.pop(0)
            sent = self.robot.send_action(dict(self._target))
            if self._task is not None and self.dataset is not None:
                self._record(self.dataset, self._task, sent)
            if running:
                self._count_run_step()
            if settling and previous is not None:
                result = self._settle(previous)
                if result is not None:
                    # After recording, so the reply names the frame its observation was saved as.
                    self._end_move({"status": MoveStatus.COMPLETED, **result})
        except Exception as exc:
            logger.exception("Robot failed; the server sends no further commands")
            self.fault = f"Robot failed: {exc}"
            self._end_move({"status": MoveStatus.FAULT, "reason": self.fault})
            try:
                self._end_episode(claim=None)
            except Exception:
                logger.exception("Could not save the episode the fault interrupted")

    def _policy_target(self) -> dict[str, float]:
        """Ask the policy for its next action, kept inside the limits and within one step's speed of the target."""
        assert self.policy is not None
        frame = build_dataset_frame(self._policy_features, self._observation, prefix=OBS_STR)
        result = self.policy.get_action(frame)
        assert result is not None  # get_action returns None only for a None frame
        # The policy may return a prediction beside its action; keep the action.
        action = transition_to_policy_action(policy_output_to_transition(result))
        target = {}
        for joint, value in zip(self.joints, action.tolist(), strict=True):
            limit = self.config.limits[joint]
            step = limit.max_speed / self.config.fps
            low = max(self._target[joint] - step, limit.min)
            high = min(self._target[joint] + step, limit.max)
            target[joint] = min(max(float(value), low), high)
        return target

    def _count_run_step(self) -> None:
        """Count a step of the policy run, and end the run when its time is up or the sim ends the episode."""
        assert self._run_steps_left is not None
        self._run_steps += 1
        self._run_steps_left -= 1
        if episode_ended(self.robot):
            outcome = RunOutcome.EPISODE_END
        elif self._run_steps_left == 0:
            outcome = RunOutcome.TIME_LIMIT
        else:
            return
        self._end_move({"status": MoveStatus.COMPLETED, "outcome": outcome, "reason": ""})

    def _observe(self) -> None:
        self._observation = self.robot.get_observation()
        self._observation_id += 1
        self._observed_at = time.time()
        self._observation_frame = None

    def _observation_ref(self) -> dict[str, Any]:
        """Identify the latest observation: its number, capture time and frame in the active episode, if recorded."""
        return {
            "observation_id": self._observation_id,
            "timestamp": self._observed_at,
            "frame_index": self._observation_frame,
        }

    def _state(self) -> dict[str, float]:
        return {joint: float(self._observation[joint]) for joint in self.joints}

    def _record(self, dataset: LeRobotDataset, task: str, sent: RobotAction) -> None:
        """Add the previous frame and keep this one: the last frame of an episode waits for its verdict."""
        if self._last_frame is not None:
            dataset.add_frame(self._last_frame)
            self._frames += 1
        self._last_frame = {
            **build_dataset_frame(dataset.features, self._observation, prefix=OBS_STR),
            **build_dataset_frame(dataset.features, sent, prefix=ACTION),
            SUCCESS: np.array([False]),
            "task": task,
        }
        self._observation_frame = self._frames

    def _reply(self, pending: PendingQuery) -> None:
        """Decode one request and answer it, unless it is a move that answers when it ends."""
        message = None
        try:
            message = decode_message(pending.payload, self.limits)
            if self._replay(pending, message):
                return
            reply = self._dispatch(pending, message)
        except Exception as exc:
            if isinstance(exc, ProtocolError):
                code = exc.code
                logger.debug("Request %s rejected: %s", pending.key, exc)
            else:
                code = ErrorCode.EXECUTION
                logger.exception("Request %s failed", pending.key)
            reply = (message or Envelope(MessageType.DESCRIBE)).error(code, str(exc))
        if reply is not None:
            self._send(pending, reply)

    def _replay(self, pending: PendingQuery, message: Envelope) -> bool:
        """Answer a repeated request without running it again: send its reply, or attach it to its running move."""
        if not message.request_id:
            return False
        key = (message.session_id, message.request_id)
        if key in self._replies:
            self._send(pending, self._replies[key])
            return True
        move = self._move_request
        if move is not None and (move.session_id, move.request_id) == key:
            self._move_query = pending  # the move answers the latest copy of its request
            return True
        return False

    def _send(self, pending: PendingQuery, reply: Envelope) -> None:
        if reply.request_id and reply.message_type is not MessageType.DESCRIPTOR:
            self._replies[(reply.session_id, reply.request_id)] = reply
            while len(self._replies) > _REMEMBERED_REPLIES:
                self._replies.popitem(last=False)
        if not pending.reply(encode_message(reply, self.limits)):
            logger.warning("Reply %s for %s was not sent: the query expired", reply.message_type, pending.key)

    def _dispatch(self, pending: PendingQuery, message: Envelope) -> Envelope | None:
        """Answer a request by its key: describe, open, or a session operation."""
        if pending.key == server_prefix(self.config.name) + "/describe":
            return message.reply(MessageType.DESCRIPTOR, self.describe())
        if message.instance_id != self.instance_id:
            raise ProtocolError(ErrorCode.STALE, "Server instance does not match")
        if pending.key == instance_prefix(self.config.name, self.instance_id) + "/open":
            return message.reply(MessageType.ACCEPTED, self._open())
        if message.message_type is not MessageType.CONTROL:
            raise ProtocolError(
                ErrorCode.MALFORMED, f"Session keys take control requests, not {message.message_type}"
            )
        if not self._session_id or message.session_id != self._session_id:
            raise ProtocolError(ErrorCode.STALE, "Unknown robot session")
        operation = pending.key.removeprefix(self._session_prefix + "/")
        body = message.body
        if operation in ("move", "move_to", "run_policy"):
            start = {"move": self._start_move, "move_to": self._start_move_to, "run_policy": self._start_run}
            result = start[operation](body)
            if result is not None:
                return message.reply(MessageType.ACK, result)
            self._move_query, self._move_request = pending, message
            return None
        if operation == "observe":
            return message.reply(MessageType.ACK, self._observation_reply(body.get("cameras")))
        if operation == "stop":
            moving = self._move_query is not None
            self._end_move({"status": MoveStatus.CANCELLED, "reason": "Stopped by the client"})
            return message.reply(MessageType.ACK, {"cancelled": moving})
        if operation == "start_episode":
            episode = self._start_episode(
                body.get("task"), body.get("seed"), body.get("clock", Clock.REAL_TIME)
            )
            return message.reply(MessageType.ACK, episode)
        if operation == "end_episode":
            return message.reply(MessageType.ACK, self._finish_episode(body.get("claim")))
        if operation == "close":
            self._close_session()
            return message.reply(MessageType.ACK, {})
        raise ProtocolError(ErrorCode.UNSUPPORTED, f"Unsupported operation: {operation}")

    def _open(self) -> dict[str, Any]:
        """Give the robot to a new client, holding the position it is measured at."""
        if self.fault is not None:
            raise ProtocolError(ErrorCode.EXECUTION, self.fault)
        if self._session_id:
            raise ProtocolError(ErrorCode.BUSY, "Another client holds the robot")
        self._observe()
        self._target = self._state()
        self._session_id = uuid.uuid4().hex
        self._session_prefix = session_prefix(self.config.name, self.instance_id, self._session_id)
        self._presence = self.transport.subscribe_liveliness(self._session_prefix + "/client_alive")
        self._token = self.transport.declare_token(self._session_prefix + "/alive")
        self._presence_established = False
        self._opened_at = time.monotonic()
        return {"session_id": self._session_id, "card": self.describe()}

    def _observation_reply(self, cameras: Any) -> dict[str, Any]:
        if self.fault is not None:
            raise ProtocolError(ErrorCode.EXECUTION, self.fault)
        if cameras is None:
            cameras = self.cameras
        if not isinstance(cameras, list) or not set(cameras) <= set(self.cameras):
            raise ProtocolError(ErrorCode.INCOMPATIBLE, f"Cameras must be a list drawn from {self.cameras}")
        reply = {
            "state": self._state(),
            "target": dict(self._target),
            "images": {camera: self._observation[camera] for camera in cameras},
            "moving": self._move_query is not None,
            **self._observation_ref(),
        }
        if self.kinematics is not None:
            reply["end_effector"] = self.kinematics.pose(self._state())
        return reply

    def _move_refusal(self, timeout_s: Any, name: str = "timeout_s") -> dict[str, Any] | None:
        """Return why no move or policy run can start now, or None: a fault, one already active or a bad bound."""
        if self.fault is not None:
            return {"status": MoveStatus.FAULT, "reason": self.fault}
        if self._move_query is not None:
            return _refused("Another move or policy run is executing: stop it or wait for its result")
        if not isinstance(timeout_s, int | float) or not 0 < timeout_s <= self.config.max_move_s:
            return _refused(f"{name} must be in (0, {self.config.max_move_s:g}]")
        return None

    def _start_move(self, body: dict[str, Any]) -> dict[str, Any] | None:
        """Plan a move to `body["target"]` under the limits; return a result now, or None once it starts."""
        target, timeout_s = body.get("target"), body.get("timeout_s", self.config.max_move_s)
        refusal = self._move_refusal(timeout_s)
        if refusal is not None:
            return refusal
        if not isinstance(target, dict) or not target:
            return _refused("target must map action names to positions")
        for joint, value in target.items():
            if joint not in self.config.limits:
                return _refused(f"Unknown action {joint!r}; the robot takes {self.joints}")
            limit = self.config.limits[joint]
            if not isinstance(value, int | float) or not math.isfinite(value):
                return _refused(f"{joint} target must be a finite number")
            if not limit.min <= value <= limit.max:
                return _refused(
                    f"{joint} target {value:g} is outside its limit [{limit.min:g}, {limit.max:g}]"
                )
        start = self._target
        goal = {**start, **{joint: float(value) for joint, value in target.items()}}
        # Enough steps that no action changes faster than its max_speed.
        duration = max(abs(goal[j] - start[j]) / self.config.limits[j].max_speed for j in self.joints)
        steps = max(1, math.ceil(duration * self.config.fps - 1e-9))
        waypoints = [
            {j: start[j] + (goal[j] - start[j]) * step / steps for j in self.joints}
            for step in range(1, steps + 1)
        ]
        return self._begin_move(waypoints, timeout_s)

    def _start_move_to(self, body: dict[str, Any]) -> dict[str, Any] | None:
        """Plan a straight-line gripper move to `body["targets"]`; return a result now, or None once it starts."""
        targets, gripper = body.get("targets", {}), body.get("gripper")
        timeout_s = body.get("timeout_s", self.config.max_move_s)
        refusal = self._move_refusal(timeout_s)
        if refusal is not None:
            return refusal
        ee = self.config.end_effector
        if self.kinematics is None or ee is None:
            return _refused("This server has no end_effector configured: use move")
        if not isinstance(targets, dict) or not (targets or gripper is not None):
            return _refused(f"targets must map some of {list(DIMENSIONS)} to values, or give gripper")
        for name, value in targets.items():
            if name not in DIMENSIONS:
                return _refused(f"Unknown dimension {name!r}; move_to takes {list(DIMENSIONS)}")
            if not isinstance(value, int | float) or not math.isfinite(value):
                return _refused(f"{name} target must be a finite number")
        if gripper is not None and (
            ee.gripper is None or not isinstance(gripper, int | float) or not math.isfinite(gripper)
        ):
            return _refused(
                "gripper must be a finite number, on a robot whose end_effector names its gripper"
            )
        speeds = {action: limit.max_speed for action, limit in self.config.limits.items()}
        try:
            waypoints = self.kinematics.plan_move_to(self._target, targets, speeds, self.config.fps)
        except MoveToRefusedError as refused:
            return _refused(str(refused))
        if gripper is not None and ee.gripper is not None:
            start = self._target[ee.gripper]
            # Enough steps for the gripper to move within its speed limit; the arm holds its goal meanwhile.
            needed = math.ceil(abs(gripper - start) * self.config.fps / speeds[ee.gripper] - 1e-9)
            waypoints += [dict(waypoints[-1]) for _ in range(needed - len(waypoints))]
            for step, waypoint in enumerate(waypoints, start=1):
                waypoint[ee.gripper] = start + (gripper - start) * step / len(waypoints)
        for joint in self.joints:
            limit = self.config.limits[joint]
            values = [waypoint[joint] for waypoint in waypoints]
            if min(values) < limit.min - 1e-6 or max(values) > limit.max + 1e-6:
                return _refused(f"The move needs {joint} outside its limit [{limit.min:g}, {limit.max:g}]")
        goal = {**self.kinematics.pose(self._target), **targets}
        return self._begin_move(waypoints, timeout_s, goal)

    def _start_run(self, body: dict[str, Any]) -> dict[str, Any] | None:
        """Start the policy on `body["instruction"]` for `max_s`; return a result now, or None once it starts."""
        instruction = body.get("instruction") or self._task
        max_s = body.get("max_s", self.config.max_move_s)
        refusal = self._move_refusal(max_s, "max_s")
        if refusal is not None:
            return refusal
        if self.policy is None:
            return _refused("This server has no policy configured: set --policy.path")
        if not isinstance(instruction, str) or not instruction:
            return _refused("instruction must be text; outside an episode there is no task to default to")
        # Every run starts from a fresh policy: nothing queued by an earlier run is sent.
        self.policy.reset()
        self.policy.set_task(instruction)
        self._run_steps_left = max(1, round(max_s * self.config.fps))
        self._run_steps = 0
        return None

    def _begin_move(
        self, waypoints: list[dict[str, float]], timeout_s: float, goal: dict[str, float] | None = None
    ) -> dict[str, Any] | None:
        """Start sending `waypoints`, one per step, unless they take longer than `timeout_s`."""
        if len(waypoints) / self.config.fps > timeout_s:
            return _refused(
                f"The move takes {len(waypoints) / self.config.fps:.2f} s at the speed limits, more than timeout_s"
            )
        self._waypoints = waypoints
        self._move_goal = goal
        self._move_deadline = time.monotonic() + timeout_s
        self._still_steps = 0
        return None

    def _settle(self, previous: dict[str, float]) -> dict[str, Any] | None:
        """Return the move's outcome once the robot has settled or its time is up, else None."""
        state = self._state()
        moving = [
            joint
            for joint in self.joints
            if abs(state[joint] - previous[joint]) * self.config.fps
            > _STILL_FRACTION * self.config.limits[joint].max_speed
        ]
        self._still_steps = 0 if moving else self._still_steps + 1
        if self._still_steps >= _STILL_STEPS:
            short = {
                joint: state[joint] - self._target[joint]
                for joint in self.joints
                if abs(state[joint] - self._target[joint]) > self.config.limits[joint].tolerance
            }
            if not short:
                return {"outcome": MoveOutcome.REACHED, "reason": ""}
            reason = ", ".join(
                f"{joint} stopped {abs(error):g} from its target" for joint, error in short.items()
            )
            # A gripper that stops short has closed on something; any other joint that does is blocked.
            outcome = (
                MoveOutcome.CONTACT if all("gripper" in joint for joint in short) else MoveOutcome.STALLED
            )
            return {"outcome": outcome, "reason": reason}
        if time.monotonic() >= self._move_deadline:
            return {
                "outcome": MoveOutcome.TIMED_OUT,
                "reason": f"Still moving when timeout_s ran out: {moving}",
            }
        return None

    def _end_move(self, result: dict[str, Any]) -> None:
        """Answer the active move, if any, and hold the last target sent."""
        query, request, goal = self._move_query, self._move_request, self._move_goal
        steps = self._run_steps if self._run_steps_left is not None else None
        self._move_query, self._move_request, self._waypoints, self._move_goal = None, None, [], None
        self._run_steps_left = None
        if query is None or request is None:
            return
        if steps is not None:
            result = {**result, "steps": steps}
        if self._observation:
            result = {
                **result,
                "state": self._state(),
                "target": dict(self._target),
                **self._observation_ref(),
            }
            if self.kinematics is not None:
                reached = self.kinematics.pose(self._state())
                result["end_effector"] = reached
                if goal is not None:
                    error = math.dist([reached[d] for d in "xyz"], [goal[d] for d in "xyz"])
                    result["error_m"] = round(error, 4)
        self._send(query, request.reply(MessageType.ACK, result))

    def _start_episode(self, task: Any, seed: Any, clock: Any) -> dict[str, Any]:
        """Reset a sim robot, to `seed` when given, and start recording an attempt at `task` on `clock`."""
        if not isinstance(task, str) or not task:
            raise ProtocolError(ErrorCode.MALFORMED, "start_episode needs a task description")
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ProtocolError(ErrorCode.MALFORMED, "seed must be a non-negative integer")
        if clock not in {str(c) for c in Clock}:
            raise ProtocolError(ErrorCode.MALFORMED, f"clock must be one of {[str(c) for c in Clock]}")
        scene = self._scene(seed)
        if seed is not None and scene is None:
            raise ProtocolError(
                ErrorCode.INCOMPATIBLE, "Only a sim robot resets to a seed: reset a real scene by hand"
            )
        if clock == Clock.STEPPED and scene is None:
            raise ProtocolError(
                ErrorCode.INCOMPATIBLE,
                "Only a sim robot can wait for the client: a real robot runs in real time",
            )
        if self._task is not None:
            raise ProtocolError(ErrorCode.BUSY, "An episode is active: end it first")
        if self._move_query is not None:
            raise ProtocolError(
                ErrorCode.BUSY, "A move or policy run is executing: stop it or wait for its result"
            )
        if self.fault is not None:
            raise ProtocolError(ErrorCode.EXECUTION, self.fault)
        # A sim robot resets; a real scene is reset by hand before this call.
        start_episode(self.robot, seed)
        self._observe()
        self._target = self._state()
        self._task = task
        self._clock = Clock(clock)
        self._last_frame = None
        self._frames = 0
        index = self.dataset.num_episodes if self.dataset is not None else None
        return {
            "episode_index": index,
            "recording": self.dataset is not None,
            "scene": scene,
            "clock": self._clock,
        }

    def _scene(self, seed: int | None) -> dict[str, Any] | None:
        """Name what a sim robot resets to: its environment, task and seed. A real robot's scene has no name."""
        from lerobot.robots.sim_robot import SimRobot

        if not isinstance(self.robot, SimRobot):
            return None
        env = self.robot.config.env
        return {
            "env": env.type,
            "hub_path": getattr(env, "hub_path", None),
            "task": env.task,
            "task_id": self.robot.config.task_id,
            "seed": seed,
        }

    def _finish_episode(self, claim: Any) -> dict[str, Any]:
        if claim is not None and type(claim) is not bool:
            raise ProtocolError(ErrorCode.MALFORMED, "claim must be true, false or absent")
        if self._task is None:
            raise ProtocolError(ErrorCode.INCOMPATIBLE, "No episode is active")
        if self._move_query is not None:
            raise ProtocolError(
                ErrorCode.BUSY, "A move or policy run is executing: stop it or wait for its result"
            )
        return self._end_episode(claim)

    def _end_episode(self, claim: bool | None) -> dict[str, Any]:
        """Save the active episode with its verdict on its last frame. Failed attempts are kept."""
        if self._task is None:
            return {}
        verdict = self._verdict(claim)
        ended = {"verdict": verdict, "claim": claim}
        index = self.dataset.num_episodes if self.dataset is not None else None
        last_frame, self._task, self._last_frame = self._last_frame, None, None
        self._clock = Clock.REAL_TIME
        if self.dataset is None:
            return {"episode_index": None, "frames": 0, **ended}
        if last_frame is None:
            self.dataset.clear_episode_buffer()
            return {"episode_index": None, "frames": 0, **ended}
        last_frame[SUCCESS] = np.array([verdict["success"]])
        self.dataset.add_frame(last_frame)
        self.dataset.save_episode()
        return {"episode_index": index, "frames": self._frames + 1, **ended}

    def _verdict(self, claim: bool | None) -> dict[str, Any]:
        """Judge the active episode: a sim robot by its sim, whatever the client claims.

        A real robot has no checker yet: its verdict is the client's claim, and a failure without one.
        """
        from lerobot.robots.sim_robot import SimRobot

        if not isinstance(self.robot, SimRobot):
            return {"success": claim is True, "progress": None, "source": "client"}
        latest = self.robot.latest
        if latest is None:  # Only before the sim's first reset.
            return {"success": False, "progress": None, "source": "sim"}
        return {"success": bool(latest.is_success[0]), "progress": float(latest.reward[0]), "source": "sim"}

    def _watch_client(self) -> None:
        """Close the session if its client left or never announced itself."""
        if not self._session_id or self._presence is None:
            return
        lost = self._presence.dropped > 0
        while True:
            try:
                event = self._presence.get()
            except Empty:
                break
            if event.alive:
                self._presence_established = True
            elif self._presence_established:
                lost = True
        late = not self._presence_established and (
            time.monotonic() - self._opened_at > self.config.initial_presence_timeout_s
        )
        if lost or late:
            logger.warning("Client of session %s is gone: holding position and closing it", self._session_id)
            self._close_session()

    def _close_session(self) -> None:
        """End the move and the episode, then free the robot. The robot keeps its last target."""
        try:
            self._end_move({"status": MoveStatus.CANCELLED, "reason": "The session closed"})
            self._end_episode(claim=None)
        finally:
            self._session_id = ""
            if self._presence is not None:
                self._presence.close()
            if self._token is not None:
                self._token.undeclare()
            self._presence, self._token = None, None
