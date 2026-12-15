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

"""Robot server: one robot, served over Zenoh to one client at a time."""

import hashlib
import json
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
from lerobot.model.motion_planning import (
    DIMENSIONS,
    EndEffectorConfig,
    MotionPlanner,
    MotionPlanningError,
)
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

from .protocol import (
    DEFAULT_ENDPOINT,
    PROTOCOL_VERSION,
    EndEffectorDescriptor,
    MoveOutcome,
    MoveStatus,
    PolicyDescriptor,
    RobotDescriptor,
    RunOutcome,
    Verdict,
    instance_prefix,
    server_prefix,
    session_prefix,
)

logger = logging.getLogger(__name__)

# Number of replies kept for repeated requests. An older repeat runs again.
_REMEMBERED_REPLIES = 128
# The robot has settled when every joint moves slower than this fraction of its max_velocity for this many steps.
_STILL_FRACTION = 0.05
_STILL_STEPS = 3
# Extra time past max_move_s a request's reply may take, e.g. while an episode is saved. A move's reply waits for
# the move instead, however long its steps take.
_MOVE_REPLY_MARGIN_S = 30.0
_EPISODE_ENDED = "The episode has ended: call end_episode, then start_episode for a new one"


@dataclass
class JointLimit:
    """Position range and speed limit of one action, in its action units.

    Args:
        min (`float`):
            Lowest target the server sends.
        max (`float`):
            Highest target the server sends.
        max_velocity (`float`):
            Largest change of target per second.
        tolerance (`float`, *optional*, defaults to `2.0`):
            Largest error at which a settled joint counts as having reached its target.
    """

    min: float
    max: float
    max_velocity: float
    tolerance: float = 2.0


@dataclass
class RobotServerConfig:
    """Configuration of the robot server.

    Args:
        robot (`RobotConfig`):
            The robot, real or `sim`. It must accept position targets (`supports_position_hold`) and observe
            each action under the same name.
        limits (`dict[str, JointLimit]`, *optional*):
            Limit of every action. Clients cannot change them.
        fps (`int`, *optional*, defaults to `30`):
            Control rate. The server sends one target per step and records one frame per step.
        name (`str`, *optional*, defaults to `"robot"`):
            Name clients find this server under.
        zenoh (`ZenohConfig`, *optional*):
            Network settings. Listens on `tcp/127.0.0.1:7450` by default.
        dataset (`DatasetRecordConfig`, *optional*):
            Where episodes are recorded, at `fps`, with the task the client gives. Without it, episodes only
            reset a sim robot.
        max_move_s (`float`, *optional*, defaults to `30`):
            Longest a move or policy run may take.
        initial_presence_timeout_s (`float`, *optional*, defaults to `10`):
            How long a new session waits for its client to show up before it is closed.
        end_effector (`EndEffectorConfig`, *optional*):
            The end effector `move_to` moves. Adds the end-effector pose to observations and move results.
            Needs the `kinematics` extra.
        policy (`PreTrainedConfig`, *optional*):
            Policy that `run_policy` runs, loaded from `--policy.path` (a Hub repository or a local directory,
            pinned with `--policy.pretrained_revision`). Its actions pass the same limits as moves.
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
        """Load the policy config, then validate the settings."""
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
            values = (limit.min, limit.max, limit.max_velocity, limit.tolerance)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Limits of {joint} must be finite")
            if not limit.min < limit.max or not limit.max_velocity > 0 or not limit.tolerance > 0:
                raise ValueError(
                    f"Limits of {joint} need min < max, a positive max_velocity and a positive tolerance"
                )
        if self.end_effector is not None:
            ee = self.end_effector
            unlimited = [a for a in [*ee.joints, ee.gripper] if a and a not in self.limits]
            if unlimited:
                raise ValueError(f"end_effector names actions without a limit: {unlimited}")
        if self.dataset is not None and not self.dataset.repo_id:
            raise ValueError("--dataset.repo_id is required to record episodes")
        self.zenoh.validate()

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        """Let `--policy.path` load the policy's config from the Hub or a local directory."""
        return ["policy"]


def _too_long(duration_s: float) -> dict[str, Any]:
    return _rejected(f"The move takes {duration_s:.2f} s at the speed limits, more than timeout_s")


def _rejected(reason: str) -> dict[str, Any]:
    return {"status": MoveStatus.REJECTED, "reason": reason}


class RobotServer:
    """Serve one robot. Only the thread running `serve` touches the robot and the dataset.

    While a client is connected, the server sends one target per control step: the next trajectory point, the
    policy's next action, or the last target again, so the robot holds still while the client thinks. Without a
    client it sends nothing. A sim robot advances only during a move or a policy run: between them it waits for
    the client, as in `lerobot-rollout`.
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
        from lerobot.robots.sim_robot import SimRobot

        # A sim advances only on send_action, so between moves the server sends nothing and the world waits.
        # A real robot keeps running, and the server keeps holding it.
        self.waits_for_client = isinstance(self.robot, SimRobot)
        self.transport = ZenohTransport(config.zenoh)
        self.ready = Event()
        self._stop = Event()
        self.joints = list(self.robot.action_features)
        self.cameras = [key for key, ft in self.robot.observation_features.items() if isinstance(ft, tuple)]
        self.dataset: LeRobotDataset | None = None
        self.planner: MotionPlanner | None = None
        # Policy, run on the control thread, and the observation features it reads.
        self.policy: SyncInferenceEngine | None = None
        self._policy_features: dict[str, dict] = {}
        # Set when the robot fails; after that the server sends nothing and rejects every move.
        self.fault: str | None = None
        # The client's session, key prefix and presence signals.
        self._session_id = ""
        self._session_prefix = ""
        self._presence: BoundedSubscriber[PresenceEvent] | None = None
        self._token: PresenceToken | None = None
        self._presence_established = False
        self._opened_at = 0.0
        # Target sent every step, the action the robot reports it sent (a driver may clamp the target), and the
        # latest observation: its number, capture time and episode frame.
        self._target: dict[str, float] = {}
        self._sent: dict[str, Any] = {}
        self._observation: RobotObservation = {}
        self._observation_id = 0
        # The first observation after the last stop or reset: a move planned on an older one is rejected.
        self._fresh_from = 0
        self._observed_at = 0.0
        self._observation_frame: int | None = None
        # Replies by (session, request ID), resent when a client repeats a request, and a digest of each request,
        # so a request ID reused with other arguments is refused instead of answered with another request's reply.
        self._replies: OrderedDict[tuple[str, str], Envelope] = OrderedDict()
        self._requests: OrderedDict[tuple[str, str], str] = OrderedDict()
        # The active move: its waiting query and the trajectory points not yet sent.
        self._move_query: PendingQuery | None = None
        self._move_request: Envelope | None = None
        self._trajectory: list[dict[str, float]] = []
        # Monotonic deadline for the robot to settle once the trajectory is sent.
        self._move_deadline = 0.0
        self._still_steps = 0
        # Pose the active move_to aims for, to report the final error.
        self._move_goal: dict[str, float] | None = None
        # Steps the policy run has left and has run. None when no policy runs.
        self._run_steps_left: int | None = None
        self._run_steps = 0
        # Task and ID of the active episode. Its last frame waits for the verdict before it is added.
        self._task: str | None = None
        self._episode_id: str | None = None
        # The sim task the active episode attempts, if the client named it: only that attempt is judged.
        self._task_id: str | None = None
        # The session and result of the last episode that ended, returned again if its client ends it again, until
        # the next episode starts.
        self._ended: tuple[str, dict[str, Any]] | None = None
        self._last_frame: dict[str, Any] | None = None
        self._frames = 0

    def serve(self, should_stop: Callable[[], bool] | None = None) -> None:
        """Connect the robot and answer requests until stopped. Every robot call happens on this thread."""
        try:
            self.transport.open()
            self._check_robot()
            if self.config.end_effector is not None:
                limits = {action: (limit.min, limit.max) for action, limit in self.config.limits.items()}
                self.planner = MotionPlanner(self.config.end_effector, limits)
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
                # A sim waits for the client: nothing is sent, observed or recorded between moves.
                waiting = self.waits_for_client and self._move_query is None
                if self._session_id and self.fault is None and not waiting:
                    self._step()
                next_step += period
                now = time.perf_counter()
                # A late step restarts the schedule instead of rushing to catch up.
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
        """Stop `serve`: end the session and disconnect the robot. Safe to call from another thread."""
        self._stop.set()

    def describe(self) -> RobotDescriptor:
        """Return the robot descriptor: robot type, control rate, joints, cameras and limits."""
        features = self.robot.observation_features
        return {
            "name": self.config.name,
            "instance_id": self.instance_id,
            "protocol_version": PROTOCOL_VERSION,
            "robot_type": self.robot.robot_type,
            "fps": self.config.fps,
            "joints": self.joints,
            "cameras": {camera: list(features[camera]) for camera in self.cameras},
            "limits": {
                joint: {
                    "min": limit.min,
                    "max": limit.max,
                    "max_velocity": limit.max_velocity,
                    "tolerance": limit.tolerance,
                }
                for joint, limit in self.config.limits.items()
            },
            "max_move_s": self.config.max_move_s,
            "waits_for_client": self.waits_for_client,
            "records_episodes": self.dataset is not None,
            "task_id": self._sim_task_id(),
            "end_effector": self._end_effector_descriptor(),
            "policy": self._policy_descriptor(),
        }

    def _end_effector_descriptor(self) -> EndEffectorDescriptor | None:
        """Return what `move_to` accepts, or None without an end effector."""
        ee = self.config.end_effector
        if ee is None:
            return None
        return {
            "dimensions": list(DIMENSIONS),
            "gripper": ee.gripper,
            "end_effector_bounds": ee.end_effector_bounds,
            "max_linear_velocity": ee.max_linear_velocity,
            "max_angular_velocity": ee.max_angular_velocity,
            "position_tolerance_m": ee.position_tolerance_m,
        }

    def _policy_descriptor(self) -> PolicyDescriptor | None:
        """Return what `run_policy` runs (policy type and pinned source), or None without a policy."""
        policy = self.config.policy
        if policy is None:
            return None
        return {
            "type": policy.type,
            "path": str(policy.pretrained_path),
            "revision": policy.pretrained_revision,
        }

    def _check_robot(self) -> None:
        """Reject a robot the server cannot hold: every action needs a position observation and a limit."""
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
        """Create the episode dataset: robot observations, sent actions and, for a sim, the verdict."""
        features = {
            **hw_to_dataset_features(self.robot.observation_features, OBS_STR, cfg.video),
            **hw_to_dataset_features(self.robot.action_features, ACTION),
        }
        if self._sim_task_id() is not None:
            # The last frame carries the episode verdict, as in lerobot-eval. A real robot has no checker, so its
            # dataset has no success label: an unknown verdict is never written as a failure.
            features[SUCCESS] = {"dtype": "bool", "shape": (1,), "names": None}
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
        """Load the policy and its processors. Reject one that needs inputs or actions this robot lacks."""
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
        """Observe, send the next target and record the frame, then resolve the move. Any error is a fault.

        A sim changes only on `send_action`, so its state is read right after the action, and that reading also
        starts its next step. An episode the action ended wins over settling and over a policy run's time limit.
        """
        try:
            previous = self._state() if self._observation else None
            if not self.waits_for_client:
                self._observe()  # a real robot kept moving since the last step
            running = self._run_steps_left is not None
            if episode_ended(self.robot):
                # The sim ignores actions until the next episode: send and record nothing.
                outcome = RunOutcome.EPISODE_END if running else MoveOutcome.EPISODE_END
                self._end_move({"status": MoveStatus.COMPLETED, "outcome": outcome, "reason": _EPISODE_ENDED})
                return
            # Trajectory fully sent: wait for the robot to settle on its last point.
            settling = self._move_query is not None and not self._trajectory and not running
            held = self._target
            if running:
                self._target = self._policy_target()
            elif self._trajectory:
                self._target = self._trajectory.pop(0)
            self._check_target(self._target, held)
            sent = self.robot.send_action(dict(self._target))
            self._sent = dict(sent)
            if self._task is not None and self.dataset is not None:
                self._record(self.dataset, self._task, sent)
            if self._run_steps_left is not None:
                self._run_steps += 1
                self._run_steps_left -= 1
            if self.waits_for_client:
                # The state this action produced. It is not recorded: a frame pairs an observation with the
                # action sent after it, and after the last action of an episode there is none.
                previous = self._state()
                self._observe()
                if episode_ended(self.robot):
                    outcome = RunOutcome.EPISODE_END if running else MoveOutcome.EPISODE_END
                    self._end_move(
                        {"status": MoveStatus.COMPLETED, "outcome": outcome, "reason": _EPISODE_ENDED}
                    )
                    return
            if running and self._run_steps_left == 0:
                self._end_move(
                    {"status": MoveStatus.COMPLETED, "outcome": RunOutcome.TIME_LIMIT, "reason": ""}
                )
            if settling and previous is not None:
                result = self._settle(previous)
                if result is not None:
                    # After recording, so the reply names the saved frame.
                    self._end_move({"status": MoveStatus.COMPLETED, **result})
        except Exception as exc:
            logger.exception("Control step failed; the server sends no further commands")
            self.fault = f"Control step failed: {exc}"
            self._end_move({"status": MoveStatus.FAULT, "reason": self.fault})
            self._end_episode(claim=None, ended_by="fault")

    def _policy_target(self) -> dict[str, float]:
        """Return the policy's next action, clipped to the limits and to one step of speed from the target."""
        if self.policy is None:
            raise RuntimeError("No policy is loaded")
        frame = build_dataset_frame(self._policy_features, self._observation, prefix=OBS_STR)
        result = self.policy.get_action(frame)
        if result is None:
            raise RuntimeError("The policy returned no action")
        # The policy may return a prediction with its action: keep the action.
        action = transition_to_policy_action(policy_output_to_transition(result))
        target = {}
        for joint, value in zip(self.joints, action.tolist(), strict=True):
            if not math.isfinite(value):
                raise ValueError(f"The policy action for {joint} is {value}")
            limit = self.config.limits[joint]
            step = limit.max_velocity / self.config.fps
            low = max(self._target[joint] - step, limit.min)
            high = min(self._target[joint] + step, limit.max)
            target[joint] = min(max(float(value), low), high)
        return target

    def _check_target(self, target: dict[str, float], previous: dict[str, float]) -> None:
        """Raise unless `target` has every joint, finite, within its limits and one control step from `previous`.

        Every path that sets the target (hold, trajectory point, policy step) is checked here, just before the
        target is sent.
        """
        for joint in self.joints:
            limit, value = self.config.limits[joint], target.get(joint)
            if not isinstance(value, int | float) or not math.isfinite(value):
                raise ValueError(f"The target for {joint} is {value}")
            if not limit.min - 1e-6 <= value <= limit.max + 1e-6:
                raise ValueError(
                    f"The target {joint} {value:g} is outside its limit [{limit.min:g}, {limit.max:g}]"
                )
            step = limit.max_velocity / self.config.fps
            if abs(value - previous[joint]) > step * (1 + 1e-6) + 1e-9:
                raise ValueError(
                    f"The target {joint} {value:g} is {abs(value - previous[joint]):g} from the last one, more than "
                    f"one control step at max_velocity ({step:g})"
                )

    def _outside_limits(self) -> str | None:
        """Name the first joint measured outside its limits by more than its tolerance, or return None.

        A joint sent to a limit may settle past it by up to its tolerance, as it may settle short of any target.
        """
        for joint, value in self._state().items():
            limit = self.config.limits[joint]
            if not limit.min - limit.tolerance <= value <= limit.max + limit.tolerance:
                return f"{joint} is at {value:g}, outside its limit [{limit.min:g}, {limit.max:g}]"
        return None

    def _held_state(self) -> dict[str, float]:
        """Return the measured state as a target to hold: a joint just past a limit is held at that limit."""
        return {
            joint: min(max(value, self.config.limits[joint].min), self.config.limits[joint].max)
            for joint, value in self._state().items()
        }

    def _observe(self) -> None:
        self._observation = self.robot.get_observation()
        self._observation_id += 1
        self._observed_at = time.time()
        self._observation_frame = None

    def _observation_ref(self) -> dict[str, Any]:
        """Return the latest observation's number, capture time and episode frame, if recorded."""
        return {
            "observation_id": self._observation_id,
            "timestamp": self._observed_at,
            "frame_index": self._observation_frame,
        }

    def _state(self) -> dict[str, float]:
        return {joint: float(self._observation[joint]) for joint in self.joints}

    def _record(self, dataset: LeRobotDataset, task: str, sent: RobotAction) -> None:
        """Add the previous frame and keep this one. An episode's last frame waits for its verdict."""
        if self._last_frame is not None:
            dataset.add_frame(self._last_frame)
            self._frames += 1
        self._last_frame = {
            **build_dataset_frame(dataset.features, self._observation, prefix=OBS_STR),
            **build_dataset_frame(dataset.features, sent, prefix=ACTION),
            "task": task,
        }
        if SUCCESS in dataset.features:
            self._last_frame[SUCCESS] = np.array([False])
        self._observation_frame = self._frames

    def _reply(self, pending: PendingQuery) -> None:
        """Decode one request and answer it. A move answers when it ends."""
        message = None
        try:
            message = decode_message(pending.payload, self.limits)
            if self._replay(pending, message):
                return
            reply = self._dispatch(pending, message)
        except Exception as exc:
            details = None
            if isinstance(exc, ProtocolError):
                code, details = exc.code, exc.details
                logger.debug("Request %s rejected: %s", pending.key, exc)
            else:
                code = ErrorCode.EXECUTION
                logger.exception("Request %s failed", pending.key)
            reply = (message or Envelope(MessageType.DESCRIBE)).error(code, str(exc), details=details)
        if reply is not None:
            self._send(pending, reply)

    def _replay(self, pending: PendingQuery, message: Envelope) -> bool:
        """Answer a repeated request without running it again, and refuse a request ID reused for another request."""
        if not message.request_id:
            return False
        key = (message.session_id, message.request_id)
        digest = hashlib.sha256(
            json.dumps([pending.key, message.body], sort_keys=True, default=repr).encode()
        )
        if self._requests.setdefault(key, digest.hexdigest()) != digest.hexdigest():
            # Not cached under the key: the request that owns it keeps its own reply.
            refused = message.error(
                ErrorCode.MALFORMED, "This request ID was already used with other arguments"
            )
            if not pending.reply(encode_message(refused, self.limits)):
                logger.warning("Refusal for %s was not sent: the query expired", pending.key)
            return True
        while len(self._requests) > _REMEMBERED_REPLIES:
            self._requests.popitem(last=False)
        if key in self._replies:
            self._send(pending, self._replies[key])
            return True
        move = self._move_request
        if move is not None and self._move_query is not None and (move.session_id, move.request_id) == key:
            # The move answers the latest copy of its request: the client stopped waiting for the earlier one.
            self._move_query.drop()
            pending.deadline = math.inf
            self._move_query = pending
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
            return message.reply(MessageType.DESCRIPTOR, dict(self.describe()))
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
        if operation in ("move_joints", "move_to", "run_policy"):
            start = {
                "move_joints": self._start_move_joints,
                "move_to": self._start_move_to,
                "run_policy": self._start_run,
            }
            result = self._stale_plan(body.get("observation_id")) or start[operation](body)
            if result is not None:
                return message.reply(MessageType.ACK, result)
            # A sim may step slower than real time: the reply waits for the move's last step, and the client's
            # own deadline bounds how long it waits.
            pending.deadline = math.inf
            self._move_query, self._move_request = pending, message
            return None
        if operation == "observe":
            return message.reply(MessageType.ACK, self._observation_reply(body.get("cameras")))
        if operation == "stop":
            moving = self._move_query is not None
            self._end_move({"status": MoveStatus.CANCELLED, "reason": "Stopped by the client"})
            # A move planned on what the robot saw before the stop must not run after it.
            self._observe()
            self._fresh_from = self._observation_id
            return message.reply(
                MessageType.ACK, {"cancelled": moving, "observation_id": self._observation_id}
            )
        if operation == "start_episode":
            started = self._start_episode(
                body.get("task"), body.get("seed"), body.get("task_id"), body.get("reset", True)
            )
            return message.reply(MessageType.ACK, started)
        if operation == "check":
            return message.reply(MessageType.ACK, self._check())
        if operation == "end_episode":
            return message.reply(
                MessageType.ACK, self._finish_episode(body.get("episode_id"), body.get("claim"))
            )
        if operation == "close":
            self._close_session()
            return message.reply(MessageType.ACK, {})
        raise ProtocolError(ErrorCode.UNSUPPORTED, f"Unsupported operation: {operation}")

    def _open(self) -> dict[str, Any]:
        """Give the robot to a new client. The robot holds its measured position."""
        if self.fault is not None:
            raise ProtocolError(ErrorCode.EXECUTION, self.fault)
        if self._session_id:
            raise ProtocolError(ErrorCode.BUSY, "Another client holds the robot")
        self._observe()
        outside = self._outside_limits()
        if outside is not None:
            # Holding it would send a target outside the limits, or pull it inside at full speed.
            raise ProtocolError(ErrorCode.INCOMPATIBLE, f"{outside}: move it inside its limits by hand")
        self._target = self._held_state()
        self._session_id = uuid.uuid4().hex
        self._session_prefix = session_prefix(self.config.name, self.instance_id, self._session_id)
        self._presence = self.transport.subscribe_liveliness(self._session_prefix + "/client_alive")
        self._token = self.transport.declare_token(self._session_prefix + "/alive")
        self._presence_established = False
        self._opened_at = time.monotonic()
        return {"session_id": self._session_id, "descriptor": self.describe()}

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
            "sent": dict(self._sent),
            "images": {camera: self._observation[camera] for camera in cameras},
            "moving": self._move_query is not None,
            **self._observation_ref(),
        }
        if self.planner is not None:
            reply["end_effector"] = self.planner.pose(self._state())
        return reply

    def _stale_plan(self, observation_id: Any) -> dict[str, Any] | None:
        """Reject a move planned on an observation from before the last stop or reset, or not made yet, or return None.

        A move without `observation_id` is not checked.
        """
        if observation_id is None:
            return None
        if type(observation_id) is not int or observation_id < 0:
            return _rejected("observation_id must be a non-negative integer")
        if observation_id > self._observation_id:
            return _rejected(
                f"Observation {observation_id} is not made yet: the latest is {self._observation_id}. Plan from an "
                "observation this server returned"
            )
        if observation_id < self._fresh_from:
            return _rejected(
                f"Planned on observation {observation_id}, before the last stop or reset: observe again and plan "
                f"from observation {self._fresh_from} or later"
            )
        return None

    def _move_rejection(self, timeout_s: Any, name: str = "timeout_s") -> dict[str, Any] | None:
        """Return why no move or policy run can start now, or None."""
        if self.fault is not None:
            return {"status": MoveStatus.FAULT, "reason": self.fault}
        if episode_ended(self.robot):
            return _rejected(_EPISODE_ENDED)
        if self._move_query is not None:
            return _rejected("Another move or policy run is executing: stop it or wait for its result")
        if not isinstance(timeout_s, int | float) or not 0 < timeout_s <= self.config.max_move_s:
            return _rejected(f"{name} must be in (0, {self.config.max_move_s:g}]")
        return None

    def _start_move_joints(self, body: dict[str, Any]) -> dict[str, Any] | None:
        """Start a joint move. Return the result if it is rejected, or None once it starts."""
        targets, timeout_s = body.get("targets"), body.get("timeout_s", self.config.max_move_s)
        rejection = self._move_rejection(timeout_s)
        if rejection is not None:
            return rejection
        if not isinstance(targets, dict) or not targets:
            return _rejected("targets must map action names to positions")
        for joint, value in targets.items():
            if joint not in self.config.limits:
                return _rejected(f"Unknown action {joint!r}; the robot takes {self.joints}")
            limit = self.config.limits[joint]
            if not isinstance(value, int | float) or not math.isfinite(value):
                return _rejected(f"{joint} target must be a finite number")
            if not limit.min <= value <= limit.max:
                return _rejected(
                    f"{joint} target {value:g} is outside its limit [{limit.min:g}, {limit.max:g}]"
                )
        start = self._target
        goal = {**start, **{joint: float(value) for joint, value in targets.items()}}
        # Enough steps that no action exceeds its max_velocity, counted before any is built.
        duration = max(abs(goal[j] - start[j]) / self.config.limits[j].max_velocity for j in self.joints)
        steps = max(1, math.ceil(duration * self.config.fps - 1e-9))
        if steps / self.config.fps > timeout_s:
            return _too_long(steps / self.config.fps)
        trajectory = [
            {j: start[j] + (goal[j] - start[j]) * step / steps for j in self.joints}
            for step in range(1, steps + 1)
        ]
        return self._begin_move(trajectory, timeout_s)

    def _start_move_to(self, body: dict[str, Any]) -> dict[str, Any] | None:
        """Start a straight-line end-effector move. Return the result if it is rejected, or None once it starts."""
        targets, gripper = body.get("targets", {}), body.get("gripper")
        timeout_s = body.get("timeout_s", self.config.max_move_s)
        rejection = self._move_rejection(timeout_s)
        if rejection is not None:
            return rejection
        ee = self.config.end_effector
        if self.planner is None or ee is None:
            return _rejected("This server has no end_effector configured: use move_joints")
        if not isinstance(targets, dict) or not (targets or gripper is not None):
            return _rejected(f"targets must map some of {list(DIMENSIONS)} to values, or give gripper")
        for name, value in targets.items():
            if name not in DIMENSIONS:
                return _rejected(f"Unknown dimension {name!r}; move_to takes {list(DIMENSIONS)}")
            if not isinstance(value, int | float) or not math.isfinite(value):
                return _rejected(f"{name} target must be a finite number")
        if gripper is not None and (
            ee.gripper is None or not isinstance(gripper, int | float) or not math.isfinite(gripper)
        ):
            return _rejected(
                "gripper must be a finite number, on a robot whose end_effector names its gripper"
            )
        if gripper is not None and ee.gripper is not None:
            limit = self.config.limits[ee.gripper]
            if not limit.min <= gripper <= limit.max:
                return _rejected(
                    f"gripper target {gripper:g} is outside its limit [{limit.min:g}, {limit.max:g}]"
                )
            gripper_s = abs(gripper - self._target[ee.gripper]) / limit.max_velocity
            if gripper_s > timeout_s:
                return _too_long(gripper_s)
        max_velocities = {action: limit.max_velocity for action, limit in self.config.limits.items()}
        try:
            trajectory = self.planner.plan_cartesian_path(
                self._target,
                targets,
                max_velocities,
                self.config.fps,
                max_steps=math.floor(timeout_s * self.config.fps),
            )
        except MotionPlanningError as rejected:
            return _rejected(str(rejected))
        if gripper is not None and ee.gripper is not None:
            start = self._target[ee.gripper]
            # Enough steps for the gripper to respect its speed limit. The arm holds its goal meanwhile.
            needed = math.ceil(abs(gripper - start) * self.config.fps / max_velocities[ee.gripper] - 1e-9)
            trajectory += [dict(trajectory[-1]) for _ in range(needed - len(trajectory))]
            for step, positions in enumerate(trajectory, start=1):
                positions[ee.gripper] = start + (gripper - start) * step / len(trajectory)
        for joint in self.joints:
            limit = self.config.limits[joint]
            values = [positions[joint] for positions in trajectory]
            if min(values) < limit.min - 1e-6 or max(values) > limit.max + 1e-6:
                return _rejected(f"The move needs {joint} outside its limit [{limit.min:g}, {limit.max:g}]")
        goal = {**self.planner.pose(self._target), **targets}
        return self._begin_move(trajectory, timeout_s, goal)

    def _start_run(self, body: dict[str, Any]) -> dict[str, Any] | None:
        """Start a policy run. Return the result if it is rejected, or None once it starts."""
        instruction = body.get("instruction") or self._task
        max_s = body.get("max_s", self.config.max_move_s)
        rejection = self._move_rejection(max_s, "max_s")
        if rejection is not None:
            return rejection
        if self.policy is None:
            return _rejected("This server has no policy configured: set --policy.path")
        if not isinstance(instruction, str) or not instruction:
            return _rejected("instruction must be text; outside an episode there is no task to default to")
        # Every run starts from a fresh policy: nothing queued by an earlier run is sent.
        self.policy.reset()
        self.policy.set_task(instruction)
        self._run_steps_left = max(1, round(max_s * self.config.fps))
        self._run_steps = 0
        return None

    def _begin_move(
        self, trajectory: list[dict[str, float]], timeout_s: float, goal: dict[str, float] | None = None
    ) -> dict[str, Any] | None:
        """Start sending `trajectory`, one point per step, unless it is longer than `timeout_s`."""
        if len(trajectory) / self.config.fps > timeout_s:
            return _too_long(len(trajectory) / self.config.fps)
        self._trajectory = trajectory
        self._move_goal = goal
        self._move_deadline = time.monotonic() + timeout_s
        self._still_steps = 0
        return None

    def _settle(self, previous: dict[str, float]) -> dict[str, Any] | None:
        """Return the move outcome once the robot has settled or time is up, else None."""
        state = self._state()
        moving = [
            joint
            for joint in self.joints
            if abs(state[joint] - previous[joint]) * self.config.fps
            > _STILL_FRACTION * self.config.limits[joint].max_velocity
        ]
        self._still_steps = 0 if moving else self._still_steps + 1
        if self._still_steps >= _STILL_STEPS:
            short = {
                joint: state[joint] - self._target[joint]
                for joint in self.joints
                if abs(state[joint] - self._target[joint]) > self.config.limits[joint].tolerance
            }
            if not short and self._move_goal is not None and self.planner is not None:
                # Joints a little short of their targets can leave the end effector far from its goal.
                pose = self.planner.pose(state)
                error = math.dist([pose[d] for d in "xyz"], [self._move_goal[d] for d in "xyz"])
                if error > self.planner.config.position_tolerance_m:
                    reason = f"The end effector stopped {error * 1000:.0f} mm from its target"
                    return {"outcome": MoveOutcome.BLOCKED, "reason": reason}
            if not short:
                return {"outcome": MoveOutcome.REACHED, "reason": ""}
            reason = ", ".join(
                f"{joint} stopped {abs(error):g} from its target" for joint, error in short.items()
            )
            # A short gripper move alone cannot confirm a grasp.
            outcome = (
                MoveOutcome.CONTACT if all("gripper" in joint for joint in short) else MoveOutcome.BLOCKED
            )
            return {"outcome": outcome, "reason": reason}
        if time.monotonic() >= self._move_deadline:
            return {
                "outcome": MoveOutcome.TIMED_OUT,
                "reason": f"Still moving when timeout_s ran out: {moving}",
            }
        return None

    def _end_move(self, result: dict[str, Any]) -> None:
        """End the active move, if any. The robot holds the last target sent."""
        query, request, goal = self._move_query, self._move_request, self._move_goal
        steps = self._run_steps if self._run_steps_left is not None else None
        self._move_query, self._move_request, self._trajectory, self._move_goal = None, None, [], None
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
                "sent": dict(self._sent),
                **self._observation_ref(),
            }
            if self.planner is not None:
                reached = self.planner.pose(self._state())
                result["end_effector"] = reached
                if goal is not None:
                    error = math.dist([reached[d] for d in "xyz"], [goal[d] for d in "xyz"])
                    result["error_m"] = round(error, 4)
        self._send(query, request.reply(MessageType.ACK, result))

    def _start_episode(self, task: Any, seed: Any, task_id: Any, reset: Any = True) -> dict[str, Any]:
        """Start an episode: reset a sim robot (to `seed` if given) and record an attempt at `task`.

        The episode is judged only if `task_id` names the sim's own task. The server never reads `task`. A judged
        episode may leave `task` out: it then takes the instruction the sim's environment gives its own task. Without
        `reset`, a sim robot continues from where the last episode left it, unjudged: its checker judges a task
        from a reset only. A sim continues only while its environment has not ended its episode, since an
        environment is not stepped past its end.
        """
        if task is None and task_id is None:
            raise ProtocolError(
                ErrorCode.MALFORMED,
                "start_episode needs a task description, or the sim's task_id to use its own",
            )
        if task is not None and (not isinstance(task, str) or not task):
            raise ProtocolError(ErrorCode.MALFORMED, "The task description must be non-empty text")
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ProtocolError(ErrorCode.MALFORMED, "seed must be a non-negative integer")
        if task_id is not None and (not isinstance(task_id, str) or not task_id):
            raise ProtocolError(ErrorCode.MALFORMED, "task_id must be a non-empty string")
        if not isinstance(reset, bool):
            raise ProtocolError(ErrorCode.MALFORMED, "reset must be true or false")
        checked = self._sim_task_id()
        if not reset:
            if seed is not None:
                raise ProtocolError(
                    ErrorCode.INCOMPATIBLE, "A continued episode keeps the scene: start without seed"
                )
            if task_id is not None or (checked is not None and self.dataset is not None):
                raise ProtocolError(
                    ErrorCode.INCOMPATIBLE,
                    "A sim judges and records its task from a reset only: start with reset",
                )
            if episode_ended(self.robot):
                # The one refusal a client may answer with a reset: it names its reason.
                raise ProtocolError(
                    ErrorCode.INCOMPATIBLE,
                    "The sim ended its last episode: start with a reset",
                    details={"reason": "reset_required"},
                )
        if task_id is not None and checked is None:
            raise ProtocolError(ErrorCode.INCOMPATIBLE, "This robot has no checker: start without task_id")
        if task_id is not None and task_id != checked:
            raise ProtocolError(ErrorCode.INCOMPATIBLE, f"This sim judges {checked}, not {task_id}")
        if task_id is None and checked is not None and self.dataset is not None:
            raise ProtocolError(
                ErrorCode.INCOMPATIBLE,
                f"This sim records only judged episodes: start with task_id={checked!r}",
            )
        scene = self._scene(seed) if reset else None
        if seed is not None and scene is None:
            raise ProtocolError(
                ErrorCode.INCOMPATIBLE, "Only a sim robot resets to a seed: reset a real scene by hand"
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
        if reset:
            start_episode(self.robot, seed)
        self._observe()
        outside = self._outside_limits()
        if outside is not None:
            raise ProtocolError(
                ErrorCode.INCOMPATIBLE, f"{outside}: move it inside its limits, then start again"
            )
        self._target = self._held_state()
        if reset:
            self._fresh_from = self._observation_id
        if task is None:
            task = self._sim_instruction()
        self._task, self._task_id = task, task_id
        self._episode_id = uuid.uuid4().hex
        self._ended = None  # an older episode's result is no longer returned
        self._last_frame = None
        self._frames = 0
        index = self.dataset.num_episodes if self.dataset is not None else None
        return {
            "episode_id": self._episode_id,
            "episode_index": index,
            "recording": self.dataset is not None,
            "reset": reset,
            "scene": scene,
            "task": task,
            "task_id": task_id,
        }

    def _scene(self, seed: int | None) -> dict[str, Any] | None:
        """Return what a sim robot resets to: environment, task ID and seed. None for a real robot."""
        from lerobot.robots.sim_robot import SimRobot

        if not isinstance(self.robot, SimRobot):
            return None
        env = self.robot.config.env
        return {
            "env": env.type,
            "hub_path": getattr(env, "hub_path", None),
            "task_id": self.robot.task_id,
            "seed": seed,
        }

    def _sim_instruction(self) -> str:
        """Return the instruction the sim's environment gives its own task, from the step of its last reset."""
        from lerobot.robots.sim_robot import SimRobot

        # Only a judged episode leaves its task out, and it is on a sim that has just reset.
        latest = self.robot.latest if isinstance(self.robot, SimRobot) else None
        if latest is None or not latest.task[0]:
            raise ProtocolError(ErrorCode.EXECUTION, "The sim gave no instruction for its task: pass a task")
        return latest.task[0]

    def _sim_task_id(self) -> str | None:
        """Return the task a sim robot judges, as `<suite>/<task ID>`. None for a real robot, which has no checker."""
        from lerobot.robots.sim_robot import SimRobot

        return self.robot.task_id if isinstance(self.robot, SimRobot) else None

    def _finish_episode(self, episode_id: Any, claim: Any) -> dict[str, Any]:
        """End the active episode `episode_id`, or return the result of this session's last ended episode."""
        if claim is not None and type(claim) is not bool:
            raise ProtocolError(ErrorCode.MALFORMED, "claim must be true, false or absent")
        if not isinstance(episode_id, str) or not episode_id:
            raise ProtocolError(
                ErrorCode.MALFORMED, "end_episode needs the episode_id that start_episode returned"
            )
        if self._task is not None and episode_id == self._episode_id:
            if self._move_query is not None:
                raise ProtocolError(
                    ErrorCode.BUSY, "A move or policy run is executing: stop it or wait for its result"
                )
            return self._end_episode(claim, ended_by="client")
        # Ended already: by the client, whose reply was lost, or by the server, after a fault.
        if (
            self._ended is not None
            and self._ended[0] == self._session_id
            and self._ended[1]["episode_id"] == episode_id
        ):
            return self._ended[1]
        raise ProtocolError(
            ErrorCode.INCOMPATIBLE,
            f"Episode {episode_id} is not active and is not the last one this session ended",
        )

    def _end_episode(self, claim: bool | None, ended_by: str) -> dict[str, Any]:
        """Save the active episode, with its verdict on the last frame. Failed attempts are kept too.

        The result is kept for this session, whether or not the save works, so ending the episode again returns
        it. A failed save is reported in `save_error`, and its frames are dropped so the next episode starts clean.

        Args:
            claim (`bool`, *optional*): The client's claim, kept apart from the verdict.
            ended_by (`str`): What ended the episode: `client`, `fault` or `session_closed`.
        """
        if self._task is None:
            return {}
        result: dict[str, Any] = {
            "episode_id": self._episode_id,
            "episode_index": None,
            "frames": 0,
            "verdict": self._verdict(),
            "claim": claim,
            "ended_by": ended_by,
            "save_error": None,
        }
        self._ended = (self._session_id, result)
        last_frame, self._task, self._episode_id, self._last_frame = self._last_frame, None, None, None
        self._task_id = None
        if self.dataset is None:
            return result
        if last_frame is None:
            self.dataset.clear_episode_buffer()
            return result
        index = self.dataset.num_episodes
        try:
            if SUCCESS in self.dataset.features:
                last_frame[SUCCESS] = np.array([result["verdict"]["success"]])
            self.dataset.add_frame(last_frame)
            self.dataset.save_episode()
        except Exception as exc:
            logger.exception("Could not save episode %s", result["episode_id"])
            result["save_error"] = f"{type(exc).__name__}: {exc}"
            self.dataset.clear_episode_buffer()
            return result
        result.update(episode_index=index, frames=self._frames + 1)
        return result

    def _check(self) -> dict[str, Any]:
        """Return the active episode's verdict and the sim's step metrics (`checks`), without ending it.

        A client checks a claim of success while the episode is still live. `checks` are the metrics the
        environment reports for its task, e.g. which of its conditions hold; empty for an unjudged episode.
        """
        if self._task is None:
            raise ProtocolError(ErrorCode.INCOMPATIBLE, "No active episode: start one first")
        verdict = self._verdict()
        latest = getattr(self.robot, "latest", None)
        if verdict["source"] != "environment" or latest is None:
            return {"verdict": verdict, "checks": {}}
        return {
            "verdict": verdict,
            "checks": {name: float(values[0]) for name, values in latest.metrics.items()},
        }

    def _verdict(self) -> Verdict:
        """Return the verdict of the active episode.

        Only an attempt at the sim's own task, named by its task ID, is judged: by the environment, whatever the
        client claims. Any other attempt, and every attempt on a real robot, has an unknown verdict.
        """
        from lerobot.robots.sim_robot import SimRobot

        if self._task_id is None or not isinstance(self.robot, SimRobot):
            return {"success": None, "progress": None, "source": "unverified"}
        latest = self.robot.latest
        if latest is None:  # Only before the sim's first reset.
            return {"success": False, "progress": None, "source": "environment"}
        return {
            "success": bool(latest.is_success[0]),
            "progress": float(latest.reward[0]),
            "source": "environment",
        }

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
            self._end_episode(claim=None, ended_by="session_closed")
        finally:
            self._session_id = ""
            if self._presence is not None:
                self._presence.close()
            if self._token is not None:
                self._token.undeclare()
            self._presence, self._token = None, None
