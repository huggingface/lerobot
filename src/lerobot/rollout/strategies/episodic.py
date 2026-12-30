# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

"""Episodic rollout strategy: mirrors the behavior of ``lerobot-record``.

- Policy drives the robot during each recording episode.
- An optional teleoperator can drive the robot during reset phases so the
  operator can bring the environment back to its starting configuration.
  If no teleop is connected the robot stays in its current position.
- Keyboard controls:

      Right arrow  — end the current episode or reset phase early
      Left arrow   — discard the current episode and re-record it
      Escape       — stop the recording session

Dataset naming follows the rollout convention: repo names must start with ``rollout_``.
"""

from __future__ import annotations

import contextlib
import logging
import time

from lerobot.common.control_utils import (
    follower_smooth_move_to,
    get_teleop_action,
    teleop_smooth_move_to,
    teleop_supports_feedback,
)
from lerobot.configs import parser
from lerobot.datasets import LeRobotDataset, VideoEncodingManager
from lerobot.processor import transition_to_robot_action
from lerobot.robots import episode_ended
from lerobot.teleoperators import Teleoperator
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.cycle_timer import CycleTimer
from lerobot.utils.feature_utils import build_dataset_frame
from lerobot.utils.keyboard_input import init_keyboard_listener
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import log_say
from lerobot.utils.visualization_utils import log_visualization_data

from ..configs import EpisodicStrategyConfig
from ..context import RolloutContext
from ..robot_wrapper import ThreadSafeRobot
from .core import RolloutStrategy, safe_push_to_hub, send_next_action

logger = logging.getLogger(__name__)


class EpisodicStrategy(RolloutStrategy):
    """Policy-driven multi-episode recording, mirrors the behavior of ``lerobot-record``.

    Each recording episode runs the policy for maximum ``dataset.episode_time_s``
    seconds, recording one frame per policy action (``1/fps`` cadence — with
    ``interpolation_multiplier > 1`` the interpolated ticks only send commands
    to the robot).  A reset phase of ``dataset.reset_time_s``
    follows every episode (except the last) so the operator can manually
    reset the environment.  During the reset phase, an optional teleoperator
    drives the robot. Without a teleoperator, the robot can return to its initial
    position when one was captured at startup. A failed return ends the run.

    The policy state (hidden state, RTC queue, interpolator) is reset at
    the start of each recording episode.

    Keyboard events:
        right arrow  → end current episode or reset phase early
        left arrow   → discard & re-record current episode
        ESC          → stop the session
    """

    config: EpisodicStrategyConfig

    def __init__(self, config: EpisodicStrategyConfig) -> None:
        super().__init__(config)
        self._listener = None
        self._events: dict[str, bool] | None = None

    def setup(self, ctx: RolloutContext) -> None:
        """Start the inference engine and attach the keyboard listener."""
        self._init_engine(ctx)
        cfg = ctx.runtime.cfg
        # --duration caps a single episode, not the whole session (the session ends
        # after --dataset.num_episodes episodes).
        if cfg.duration > 0:
            dataset_cfg = self._require_dataset_cfg(cfg)
            if parser.parse_arg("dataset.episode_time_s") is not None:
                logger.warning(
                    "Both --duration and --dataset.episode_time_s are set for the episodic strategy; "
                    "using --dataset.episode_time_s=%s and ignoring --duration.",
                    dataset_cfg.episode_time_s,
                )
            else:
                logger.info("Propagating --duration=%s to --dataset.episode_time_s", cfg.duration)
                dataset_cfg.episode_time_s = cfg.duration
        self._listener, self._events = init_keyboard_listener()
        logger.info("Episodic strategy ready")

    def run(self, ctx: RolloutContext) -> None:
        """Main multi-episode recording loop."""
        interpolator = self._require_interpolator()
        events = self._events
        if events is None:
            raise RuntimeError(f"{type(self).__name__}: keyboard events not attached; call setup() first")

        def stopping() -> bool:
            return events["stop_recording"] or ctx.runtime.shutdown_event.is_set()

        cfg = ctx.runtime.cfg
        dataset_cfg = self._require_dataset_cfg(cfg)
        robot = ctx.hardware.robot_wrapper
        teleop = ctx.hardware.teleop
        dataset = self._require_dataset(ctx.data)
        features = ctx.data.dataset_features

        fps = cfg.fps
        episode_time_s = dataset_cfg.episode_time_s
        reset_time_s = dataset_cfg.reset_time_s
        num_episodes = dataset_cfg.num_episodes
        play_sounds = cfg.play_sounds

        display_compressed = (
            True
            if (cfg.display_data and cfg.display_ip is not None and cfg.display_port is not None)
            else cfg.display_compressed_images
        )

        # One timer for the whole session: episodes get their own cadence line, and
        # the run summary averages across them without the untimed reset phases.
        timer = CycleTimer(fps, interpolator.multiplier)

        with VideoEncodingManager(dataset):
            try:
                recorded_episodes = 0
                while recorded_episodes < num_episodes and not stopping():
                    self._start_episode(robot, timer)

                    log_say(f"Recording episode {dataset.num_episodes}", play_sounds)
                    self._policy_loop(
                        ctx=ctx,
                        robot=robot,
                        events=events,
                        features=features,
                        timer=timer,
                        control_time_s=episode_time_s,
                        dataset=dataset,
                    )

                    # Reset phase, skip after the last episode (but run when re-recording)
                    if not stopping() and (
                        recorded_episodes < num_episodes - 1 or events["rerecord_episode"]
                    ):
                        log_say("Reset the environment", play_sounds)

                        if teleop:
                            # The policy moved the robot: drop targets held from the previous reset.
                            ctx.processors.teleop_action_processor.reset()
                            # Smooth handover so the transition to teleop control is jerk-free.
                            # For actuated teleops: drive the leader arm to the follower's current
                            # position so the operator takes over without fighting the arm.
                            # For non-actuated teleops: slide the follower to the teleop's current
                            # pose instead, since the leader cannot be driven.
                            # Disabled entirely with --strategy.smooth_handover=false (useful for
                            # clutch-style teleops that re-reference at the current robot pose on
                            # engage).
                            if self.config.smooth_handover and robot.supports_position_interpolation:
                                obs = robot.get_observation()
                                current_pos = {k: v for k, v in obs.items() if k.endswith(".pos")}
                                if (
                                    teleop_supports_feedback(teleop)
                                    and self.config.smooth_leader_to_follower_handover
                                ):
                                    logger.info("Smooth handover: moving leader arm to follower position")
                                    teleop_smooth_move_to(
                                        teleop, current_pos, duration_s=2, cancelled=stopping
                                    )
                                    teleop.disable_torque()
                                elif any(key.endswith((".pos", ".q")) for key in robot.action_features):
                                    logger.info("Smooth handover: sliding follower to teleop position")
                                    teleop_action = get_teleop_action(teleop, obs)
                                    processed = ctx.processors.teleop_action_processor((teleop_action, obs))
                                    target = ctx.processors.robot_action_processor((processed, obs))
                                    follower_smooth_move_to(
                                        robot, obs, target, duration_s=1, cancelled=stopping
                                    )

                        elif self.config.reset_to_initial_position and ctx.hardware.initial_position:
                            returned = self.return_to_initial_position(
                                ctx.hardware, duration_s=1, cancelled=stopping
                            )
                            if not returned and not stopping():
                                raise RuntimeError(
                                    "Cannot start another episode after a failed return to the initial position"
                                )

                        self._reset_loop(
                            ctx=ctx,
                            robot=robot,
                            teleop=teleop,
                            events=events,
                            fps=fps,
                            control_time_s=reset_time_s,
                            display_data=cfg.display_data,
                            display_mode=cfg.display_mode,
                            display_compressed=display_compressed,
                        )

                    if events["rerecord_episode"]:
                        log_say("Re-record episode", play_sounds)
                        events["rerecord_episode"] = False
                        events["exit_early"] = False
                        dataset.clear_episode_buffer()
                        timer.log_episode_summary("discarded episode")

                        continue

                    dataset.save_episode()
                    recorded_episodes += 1
                    timer.log_episode_summary(f"episode {dataset.num_episodes}")
            finally:
                logger.info("Episodic control loop ended")
                timer.log_run_summary()
                # A failed reset must not save an episode the operator chose to discard.
                if events["rerecord_episode"]:
                    dataset.clear_episode_buffer()
                else:
                    # Preserve buffered frames on interruption. An empty buffer raises.
                    with contextlib.suppress(Exception):
                        dataset.save_episode()

    def _policy_loop(
        self,
        ctx: RolloutContext,
        robot: ThreadSafeRobot,
        events: dict[str, bool],
        features: dict[str, dict],
        timer: CycleTimer,
        control_time_s: float,
        dataset: LeRobotDataset,
    ) -> None:
        """Policy-driven recording loop for a single episode.

        *timer* is owned by :meth:`run` and shared across episodes so its run
        summary spans the session; the caller re-arms it between episodes.
        """
        interpolator = self._require_interpolator()

        timestamp = 0.0
        start_t = time.perf_counter()

        while timestamp < control_time_s:
            self._tick(timer, new_cycle=interpolator.needs_new_action())

            if events["exit_early"]:
                events["exit_early"] = False
                break

            if events["stop_recording"] or ctx.runtime.shutdown_event.is_set():
                break

            with timer.section("observe"):
                obs = robot.get_observation()
            with timer.section("process_obs"):
                obs_processed = self._process_observation_and_notify(ctx.processors, obs)

            if self._handle_warmup(ctx.runtime.cfg.use_torch_compile, timer):
                continue

            step = send_next_action(obs_processed, obs, ctx, interpolator, timer)

            if step is not None:
                action_dict = transition_to_robot_action(step)
                with timer.section("telemetry"):
                    self._log_telemetry(obs_processed, step, ctx.runtime)
                # Record once per interpolation cycle so the dataset cadence
                # matches its declared fps; interpolated ticks only send
                # commands to the robot.
                if interpolator.emitted_policy_action:
                    with timer.section("record"):
                        obs_frame = build_dataset_frame(features, obs_processed, prefix=OBS_STR)
                        action_frame = build_dataset_frame(features, action_dict, prefix=ACTION)
                        dataset.add_frame(
                            {**obs_frame, **action_frame, "task": self._require_engine().dispatched_task}
                        )

            # End the recorded episode when the sim robot's episode ends (success, failure or step limit).
            if episode_ended(robot.inner):
                break

            self._require_engine().pump_query(obs_processed)
            timer.wait()
            timestamp = time.perf_counter() - start_t

    def _reset_loop(
        self,
        ctx: RolloutContext,
        robot: ThreadSafeRobot,
        teleop: Teleoperator | None,
        events: dict[str, bool],
        fps: float,
        control_time_s: float,
        display_data: bool,
        display_mode: str,
        display_compressed: bool,
    ) -> None:
        """Reset-phase loop: teleop drives the robot if available, no recording."""
        processors = ctx.processors
        control_interval = 1.0 / fps

        timestamp = 0.0
        start_t = time.perf_counter()

        while timestamp < control_time_s:
            loop_start = time.perf_counter()

            if events["exit_early"]:
                events["exit_early"] = False
                break

            if events["stop_recording"] or ctx.runtime.shutdown_event.is_set():
                break

            obs = robot.get_observation()

            if teleop is not None:
                act = get_teleop_action(teleop, obs)
                act_teleop = processors.teleop_action_processor((act, obs))
                robot_action = processors.robot_action_processor((act_teleop, obs))
                if events["stop_recording"] or ctx.runtime.shutdown_event.is_set():
                    break
                robot.send_action(robot_action)

                if display_data:
                    obs_processed = processors.robot_observation_processor(obs)
                    log_visualization_data(
                        display_mode,
                        observation=obs_processed,
                        action=act_teleop,
                        compress_images=display_compressed,
                    )

            dt = time.perf_counter() - loop_start
            sleep_t = control_interval - dt
            precise_sleep(max(sleep_t, 0.0))
            timestamp = time.perf_counter() - start_t

    def teardown(self, ctx: RolloutContext) -> None:
        """Finalise dataset, stop listener, push to hub, and disconnect hardware."""
        cfg = ctx.runtime.cfg
        play_sounds = cfg.play_sounds

        log_say("Stop recording", play_sounds, blocking=True)

        if self._listener is not None:
            self._listener.stop()

        if ctx.data.dataset is not None:
            logger.info("Finalizing dataset...")
            ctx.data.dataset.finalize()

        if (
            cfg.dataset is not None
            and cfg.dataset.push_to_hub
            and ctx.data.dataset is not None
            and safe_push_to_hub(
                ctx.data.dataset,
                tags=cfg.dataset.tags,
                private=cfg.dataset.private,
            )
        ):
            logger.info("Dataset uploaded to hub")
            log_say("Dataset uploaded to hub", play_sounds)

        self._teardown_hardware(
            ctx.hardware,
            return_to_initial_position=cfg.return_to_initial_position,
        )
        log_say("Exiting", play_sounds)
        logger.info("Episodic strategy teardown complete")
