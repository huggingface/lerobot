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

"""DAgger rollout strategy: Human-in-the-Loop data collection.

Implements the RaC paradigm (Recovery and Correction) for interactive
imitation learning.  Alternates between autonomous policy execution and
human intervention via teleoperator.

Input is controlled via either a keyboard or foot pedal, selected by
the ``input_device`` config field.  Each device exposes three actions:

    1. **pause_resume** — Toggle policy execution (AUTONOMOUS <-> PAUSED).
    2. **correction**   — Toggle correction recording (PAUSED <-> CORRECTING).
    3. **upload**        — Push dataset to hub on demand (corrections-only mode).
    ESC (keyboard only) — Stop session.

Recording modes:
    ``record_autonomous=True``:  Sentry-like continuous recording with
        time-based episode rotation.  Both autonomous and correction
        frames are recorded; corrections tagged ``intervention=True``.
    ``record_autonomous=False``: Only correction windows are recorded.
        Each correction (start to stop) becomes one episode.

Teleoperator handover:
    On AUTONOMOUS → PAUSED, actuated teleops (those with non-empty
    ``feedback_features``, e.g. SO-101, OpenArmMini) are smoothly driven to
    the follower's last position via ``send_feedback`` so the operator takes
    over without a jerk.  Non-actuated teleops cannot be driven,
    so on PAUSED → CORRECTING the follower is instead slid to the teleop's
    current pose before the correction begins.
"""

from __future__ import annotations

import contextlib
import enum
import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event, Lock, Thread

import numpy as np

from lerobot.common.control_utils import (
    follower_smooth_move_to,
    teleop_smooth_move_to,
    teleop_supports_feedback,
)
from lerobot.datasets import VideoEncodingManager
from lerobot.datasets.utils import DEFAULT_VIDEO_FILE_SIZE_IN_MB
from lerobot.inference import InferenceEngine
from lerobot.lerobot_types import RobotAction
from lerobot.processor import robot_action_to_transition, transition_to_robot_action
from lerobot.teleoperators import Teleoperator
from lerobot.utils import ACTION, OBS_STR
from lerobot.utils.action_interpolator import ActionInterpolator
from lerobot.utils.cycle_timer import CycleTimer
from lerobot.utils.feature_utils import build_dataset_frame
from lerobot.utils.keyboard_input import create_key_listener
from lerobot.utils.pedal import start_pedal_listener
from lerobot.utils.utils import log_say
from lerobot.utils.visualization_utils import log_visualization_data  # used for reset_loop()

from ..configs import DAggerKeyboardConfig, DAggerPedalConfig, DAggerStrategyConfig
from ..context import RolloutContext
from .core import (
    RolloutStrategy,
    estimate_max_episode_seconds,
    safe_push_to_hub,
    send_next_action,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DAgger state machine
# ---------------------------------------------------------------------------


class DAggerPhase(enum.Enum):
    """Observable phases of a DAgger episode."""

    AUTONOMOUS = "autonomous"  # Policy driving
    PAUSED = "paused"  # Engine paused, teleop aligned, awaiting input
    CORRECTING = "correcting"  # Human driving via teleop, recording interventions


# Valid (current_phase, event) -> next_phase
_DAGGER_TRANSITIONS: dict[tuple[DAggerPhase, str], DAggerPhase] = {
    (DAggerPhase.AUTONOMOUS, "pause_resume"): DAggerPhase.PAUSED,
    (DAggerPhase.PAUSED, "pause_resume"): DAggerPhase.AUTONOMOUS,
    (DAggerPhase.PAUSED, "correction"): DAggerPhase.CORRECTING,
    (DAggerPhase.CORRECTING, "correction"): DAggerPhase.PAUSED,
}


class DAggerEvents:
    """Thread-safe container for DAgger input device events.

    The keyboard/pedal threads write transition requests; the main loop
    consumes them.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._phase = DAggerPhase.AUTONOMOUS
        self._pending_transition: str | None = None

        # Session-level flags
        self.stop_recording = Event()
        self.upload_requested = Event()
        # events for arrow keys
        self.exit_early = Event()
        self.rerecord_episode = Event()

    # -- Thread-safe phase access ------------------------------------------

    @property
    def phase(self) -> DAggerPhase:
        """Current phase of the DAgger state machine."""
        with self._lock:
            return self._phase

    @phase.setter
    def phase(self, value: DAggerPhase) -> None:
        with self._lock:
            self._phase = value

    def request_transition(self, event: str) -> None:
        """Request a phase transition (called from keyboard/pedal threads).

        Only enqueues the request if it corresponds to a valid transition
        from the current phase, preventing impossible state changes.
        """
        with self._lock:
            if (self._phase, event) in _DAGGER_TRANSITIONS:
                self._pending_transition = event

    def consume_transition(self) -> tuple[DAggerPhase, DAggerPhase] | None:
        """Consume a pending transition (called from main loop)."""
        with self._lock:
            if self._pending_transition is None:
                return None
            key = (self._phase, self._pending_transition)
            self._pending_transition = None
            new_phase = _DAGGER_TRANSITIONS.get(key)
            if new_phase is None:
                return None
            old_phase = self._phase
            self._phase = new_phase
            return old_phase, new_phase

    def permits_autonomous_motion(self) -> bool:
        """Do not resume a recording pause over a queued operator transition."""
        with self._lock:
            return (
                self._phase == DAggerPhase.AUTONOMOUS
                and self._pending_transition is None
                and not self.stop_recording.is_set()
            )

    def reset(self) -> None:
        """Reset all transient state for a fresh session."""
        with self._lock:
            self._phase = DAggerPhase.AUTONOMOUS
            self._pending_transition = None
        self.upload_requested.clear()


# ---------------------------------------------------------------------------
# Input device handlers
# ---------------------------------------------------------------------------


def _init_dagger_keyboard(events: DAggerEvents, cfg: DAggerKeyboardConfig):
    """Initialise a keyboard listener for DAgger's 3 controls.

    Backend selection (pynput on X11 / trusted-macOS / Windows, a terminal reader on
    Wayland / headless TTY) is delegated to :func:`create_key_listener`. Returns the
    listener (exposing ``stop()``) or ``None`` when no keyboard backend is usable.
    """
    # Map config key names to DAgger event names.
    key_to_event = {
        cfg.pause_resume: "pause_resume",
        cfg.correction: "correction",
    }

    def dispatch(name: str) -> None:
        """Apply a resolved key name to the DAgger events."""
        if name == "esc":
            logger.info("Stop recording...")
            events.stop_recording.set()
            return
        if name in key_to_event:
            events.request_transition(key_to_event[name])
        if name == cfg.upload:
            events.upload_requested.set()
        # dispatch for arrow keys:
        if name == cfg.exit_early:
            events.exit_early.set()
        if name == cfg.rerecord_episode:
            events.rerecord_episode.set()

    return create_key_listener(
        dispatch,
        controls_help=(
            f"pause_resume='{cfg.pause_resume}', correction='{cfg.correction}', "
            f"upload='{cfg.upload}', ESC=stop, "
            f"(episodic only): exit_early='{cfg.exit_early}, rerecord_episode='{cfg.rerecord_episode}'"
        ),
    )


def _init_dagger_pedal(events: DAggerEvents, cfg: DAggerPedalConfig) -> Thread | None:
    """Initialise foot pedal listener with DAgger 3-pedal controls.

    Returns the pedal listener thread (or ``None`` if evdev is unavailable).
    """
    code_to_event = {
        cfg.pause_resume: "pause_resume",
        cfg.correction: "correction",
    }

    def on_press(code: str) -> None:
        if code in code_to_event:
            events.request_transition(code_to_event[code])
        if code == cfg.upload:
            events.upload_requested.set()

    logger.info("Initializing DAgger foot pedal listener (device=%s)", cfg.device_path)
    return start_pedal_listener(on_press, device_path=cfg.device_path)


# ---------------------------------------------------------------------------
# DAgger Strategy
# ---------------------------------------------------------------------------


class DAggerStrategy(RolloutStrategy):
    """Human-in-the-Loop data collection with intervention tagging.

    State machine::

        AUTONOMOUS --(key1)--> PAUSED --(key2)--> CORRECTING --(key2)--> PAUSED
                               --(key1)--> AUTONOMOUS

    Recording modes:
        ``record_autonomous=True``: Sentry-like continuous recording with
            time-based episode rotation.  Intervention frames tagged True.
        ``record_autonomous=False``: Only correction windows recorded.
            Each correction = one episode.  Upload on demand via key3.
    """

    config: DAggerStrategyConfig

    def __init__(self, config: DAggerStrategyConfig) -> None:
        super().__init__(config)
        self._listener = None
        self._pedal_thread: Thread | None = None
        self._events = DAggerEvents()
        self._push_executor: ThreadPoolExecutor | None = None
        self._pending_push: Future[None] | None = None
        self._needs_push = Event()
        self._episode_lock = Lock()

    def setup(self, ctx: RolloutContext) -> None:
        """Initialise the inference engine and input device listener."""
        self._init_engine(ctx)
        dataset_cfg = self._require_dataset_cfg(ctx.runtime.cfg)
        if self.config.num_episodes is None:
            self.config.num_episodes = dataset_cfg.num_episodes
            logger.info(
                "DAgger num_episodes not set — using --dataset.num_episodes=%d", self.config.num_episodes
            )
        if not self.config.record_autonomous and not dataset_cfg.streaming_encoding:
            logger.info(
                "Streaming encoding is disabled for DAgger corrections-only mode. "
                "Consider enabling it for faster episode saving: "
                "--dataset.streaming_encoding=true --dataset.encoder_threads=2"
            )
        self._push_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dagger-push")
        target_mb = self.config.target_video_file_size_mb or DEFAULT_VIDEO_FILE_SIZE_IN_MB
        self._episode_duration_s = estimate_max_episode_seconds(
            ctx.data.dataset_features, ctx.runtime.cfg.fps, target_size_mb=target_mb
        )

        if self.config.input_device == "keyboard":
            self._listener = _init_dagger_keyboard(self._events, self.config.keyboard)
        else:
            self._pedal_thread = _init_dagger_pedal(self._events, self.config.pedal)

        record_mode = "all frames (sentry-like)" if self.config.record_autonomous else "corrections only"
        logger.info(
            "DAgger strategy ready (input=%s, episodes=%d, record=%s, episode_duration=%.0fs)",
            self.config.input_device,
            self.config.num_episodes,
            record_mode,
            self._episode_duration_s,
        )

    def run(self, ctx: RolloutContext) -> None:
        """Run DAgger episodes with human-in-the-loop intervention."""
        if self.config.record_autonomous:
            if self.config.use_sentry_rotation:
                logger.info("Running DAgger + sentry")
                self._run_continuous(ctx)
            else:
                logger.info("Running DAgger + episodic")
                self._run_episodic(ctx)
        else:
            # let user know that this flag doesnt do anything on this logic branch
            if self.config.use_sentry_rotation:
                logger.warning(
                    "--strategy.use_sentry_rotation=True does nothing when --strategy.record_autonomous=False"
                )
            # capture only HIL corrections where each correction is an episode
            self._run_corrections_only(ctx)

    def teardown(self, ctx: RolloutContext) -> None:
        """Stop listeners, finalise the dataset, and disconnect hardware."""
        play_sounds = ctx.runtime.cfg.play_sounds
        logger.info("Stopping DAgger recording")
        log_say("Stopping DAgger recording", play_sounds)

        if self._listener is not None:
            logger.info("Stopping keyboard listener")
            self._listener.stop()

        # Flush any queued/running push cleanly
        if self._push_executor is not None:
            logger.info("Shutting down push executor (waiting for pending pushes)...")
            self._push_executor.shutdown(wait=True)
            self._push_executor = None

        if ctx.data.dataset is not None:
            logger.info("Finalizing dataset...")
            ctx.data.dataset.finalize()
            if self._needs_push.is_set() and ctx.runtime.cfg.dataset and ctx.runtime.cfg.dataset.push_to_hub:
                logger.info("Pushing final dataset to hub...")
                if safe_push_to_hub(
                    ctx.data.dataset,
                    tags=ctx.runtime.cfg.dataset.tags,
                    private=ctx.runtime.cfg.dataset.private,
                ):
                    logger.info("Dataset uploaded to hub")
                    log_say("Dataset uploaded to hub", play_sounds)

        self._teardown_hardware(
            ctx.hardware,
            return_to_initial_position=ctx.runtime.cfg.return_to_initial_position,
        )
        logger.info("DAgger strategy teardown complete")

    # ------------------------------------------------------------------
    # run HIL episodically where it records everything
    # ------------------------------------------------------------------

    def _run_episodic(self, ctx: RolloutContext) -> None:
        """follow episodic with DAgger phases"""

        engine = self._require_engine()
        cfg = ctx.runtime.cfg
        dataset_cfg = self._require_dataset_cfg(cfg)
        robot = ctx.hardware.robot_wrapper
        teleop = self._require_teleop(ctx.hardware)
        dataset = self._require_dataset(ctx.data)
        events = self._events
        interpolator = self._require_interpolator()
        features = ctx.data.dataset_features

        task_str = cfg.dataset.single_task if cfg.dataset else cfg.task
        timer = CycleTimer(cfg.fps, interpolator.multiplier)
        play_sounds = cfg.play_sounds
        record_stride = max(1, cfg.interpolation_multiplier)
        episode_time_s = dataset_cfg.episode_time_s

        fps = cfg.fps
        reset_time_s = dataset_cfg.reset_time_s
        display_compressed = (
            True
            if (cfg.display_data and cfg.display_ip is not None and cfg.display_port is not None)
            else cfg.display_compressed_images
        )

        num_episodes = self.config.num_episodes
        if num_episodes is None:
            raise RuntimeError(f"{type(self).__name__}: num_episodes not resolved; call setup() first")

        # # hardware setup
        # engine = self._engine
        # cfg = ctx.runtime.cfg
        # robot = ctx.hardware.robot_wrapper
        # teleop = ctx.hardware.teleop

        # # dataset (created in background)
        # dataset = ctx.data.dataset

        # # phases stored in events.phase, arrow key (attributes) as events.<attribute>
        # events = self._events

        # interpolator = self._interpolator
        # features = ctx.data.dataset_features

        # # timing setup
        # task_str = cfg.dataset.single_task if cfg.dataset else cfg.task
        # timer = CycleTimer(cfg.fps, interpolator.multiplier)

        # # noises
        # play_sounds = cfg.play_sounds

        # # timing
        # record_stride = max(1, cfg.interpolation_multiplier)

        # # TODO: the use of cfg.dataset.episode_time_s -> episode_time_s -> control_time_s is redundant? and confusing
        # #   i left like this to mimic the variable structure in episodic.py that follows the same pathing pretty much
        # episode_time_s = cfg.dataset.episode_time_s

        # # used in reset "phase" (not DAggerPhase)
        # fps = cfg.fps
        # reset_time_s = cfg.dataset.reset_time_s
        # display_compressed = (
        #     True
        #     if (cfg.display_data and cfg.display_ip is not None and cfg.display_port is not None)
        #     else cfg.display_compressed_images
        # )

        # num_episodes = self.config.num_episodes

        """
        instead of the _run_continuous continuous running loop, loop on episodes with recording loop inside:
        TODO: add cfg.resume
        """

        # loop functionality inspired by loop in episodic.py which seems to be from lerobot_record.py + a try block
        with VideoEncodingManager(dataset):
            try:
                # loop thru episodes
                recorded_episodes = 0
                while recorded_episodes < num_episodes and not events.stop_recording.is_set():
                    if ctx.runtime.shutdown_event.is_set():
                        break

                    engine.reset()
                    interpolator.reset()
                    events.reset()  # clears phase back to AUTONOMOUS, clears upload_requested
                    timer.restart()

                    episode_interventions = 0
                    # correction_tick = 0

                    # reset this each time
                    rerecord_occurred_during_main_loop = False

                    # per episode last_action and ticks (strides stay the same, instantiated earlier)
                    # NOTE: used for pause phase, can use for rewinding phase
                    last_action: RobotAction | None = None
                    record_tick = 0

                    # breaking condition per episode loop (besides previous stop_recording and shutdown events only)
                    episode_start = time.perf_counter()

                    timestamp = 0.0
                    control_time_s = episode_time_s

                    # while loop from continuous/corrections functions WITH timestamp and control time functionality from episodic.py _policy_loop
                    log_say(f"Recording episode {recorded_episodes + 1}", play_sounds)

                    engine.resume()

                    while (
                        not events.stop_recording.is_set()
                        and not ctx.runtime.shutdown_event.is_set()
                        and timestamp < control_time_s
                    ):
                        if cfg.duration > 0 and (time.perf_counter() - episode_start) >= cfg.duration:
                            logger.info("Duration limit reached (%.0fs)", cfg.duration)
                            break

                        # loop_start = time.perf_counter()
                        timer.tick(new_cycle=interpolator.needs_new_action())

                        # keyboard event handler for "_DAGGER_TRANSITIONS"
                        transition = events.consume_transition()

                        if transition is not None:
                            old_phase, new_phase = transition
                            self._apply_transition(
                                old_phase, new_phase, engine, interpolator, teleop, ctx, last_action, timer
                            )
                            if new_phase == DAggerPhase.AUTONOMOUS:
                                last_action = None
                            if new_phase == DAggerPhase.CORRECTING:
                                episode_interventions += 1

                        #
                        obs = robot.get_observation()

                        # phase handling:
                        phase = events.phase

                        if phase == DAggerPhase.CORRECTING:
                            # arrow key functionality should be listened for here BUT NOT BE ALLOWED (confusing)
                            if events.exit_early.is_set():
                                logger.info(
                                    "Cannot break during CORRECTING phase, transition to PAUSED phase"
                                )  # TODO: make cli more specific
                                events.exit_early.clear()
                            if events.rerecord_episode.is_set():
                                logger.info(
                                    "Cannot re-record during CORRECTING phase, transition to PAUSED phase"
                                )  # TODO: make cli more specific
                                events.rerecord_episode.clear()

                            obs_processed = ctx.processors.robot_observation_processor(obs)

                            teleop_action = teleop.get_action()
                            processed_teleop = ctx.processors.teleop_action_processor((teleop_action, obs))

                            robot_action_to_send = ctx.processors.robot_action_processor(
                                (processed_teleop, obs)
                            )
                            robot.send_action(robot_action_to_send)

                            last_action = robot_action_to_send

                            # create data frame and add to episode
                            self._log_telemetry(obs_processed, processed_teleop, ctx.runtime)
                            if record_tick % record_stride == 0:
                                obs_frame = build_dataset_frame(features, obs_processed, prefix=OBS_STR)
                                action_frame = build_dataset_frame(features, processed_teleop, prefix=ACTION)
                                frame = {
                                    **obs_frame,
                                    **action_frame,
                                    "task": task_str,
                                    "intervention": np.array([True], dtype=bool),
                                }
                                dataset.add_frame(frame)

                            record_tick += 1

                        elif phase == DAggerPhase.PAUSED:
                            # arrow key functioning enabled during this phase
                            # break out of recording loop via right arrow key
                            if events.exit_early.is_set():
                                logger.info("Exiting recording loop...")
                                events.exit_early.clear()
                                break
                            # break out of recording loop via left arrow key
                            if events.rerecord_episode.is_set():
                                logger.info("Rerecording...")
                                rerecord_occurred_during_main_loop = True
                                events.rerecord_episode.clear()
                                break

                            if last_action:
                                robot.send_action(last_action)
                            else:
                                # previously no else here but i think better practice to have one?
                                logger.info("Invalid last_action, breaking out of the loop.")
                                break

                        else:  # defaults to AUTONOMOUS ... TODO: should be explicit???
                            # stop the teleop at the same place TODO: return to home?
                            # this is done to prevent the teleoperator just dropping onto the table and breaking hardware
                            if teleop_supports_feedback(teleop):
                                teleop.enable_torque()

                            # arrow key functioning enabled during this phase
                            # break out of recording loop via right arrow key
                            if events.exit_early.is_set():
                                logger.info("Exiting recording loop...")
                                events.exit_early.clear()
                                break
                            # break out of recording loop via left arrow key
                            if events.rerecord_episode.is_set():
                                logger.info("Rerecording...")
                                rerecord_occurred_during_main_loop = True
                                events.rerecord_episode.clear()
                                break

                            # NOTE: this uses a different function for getting obs_processed specifically because of RTC i think
                            obs_processed = self._process_observation_and_notify(ctx.processors, obs)

                            #
                            if self._handle_warmup(cfg.use_torch_compile, timer):
                                logger.info("Running warmup")
                                continue

                            # obs sent to inference engine and then robot all-in-one
                            #   (calls "ctx.hardware.robot_wrapper.send_action(processed))
                            # action_dict = send_next_action(obs_processed, obs, ctx, interpolator)
                            action_dict = send_next_action(obs_processed, obs, ctx, interpolator, timer)

                            # create data frame and add to episode
                            #   TODO: add else guard??
                            if action_dict is not None:
                                self._log_telemetry(obs_processed, action_dict, ctx.runtime)

                                # TODO: dict for rewind phase can be filled here maybe
                                last_action = ctx.processors.robot_action_processor((action_dict, obs))

                                if record_tick % record_stride == 0:
                                    obs_frame = build_dataset_frame(features, obs_processed, prefix=OBS_STR)
                                    action_frame = build_dataset_frame(features, action_dict, prefix=ACTION)
                                    frame = {
                                        **obs_frame,
                                        **action_frame,
                                        "task": task_str,
                                        "intervention": np.array([False], dtype=bool),
                                    }
                                    dataset.add_frame(frame)
                                record_tick += 1

                        timer.wait()

                    # end of recording loop
                    logger.info(
                        f"End of recording loop for episode {recorded_episodes + 1}"
                    )  # TODO: define standard convention for episode counting
                    logger.info(f"Interventions: {episode_interventions}")
                    timer.log_episode_summary(f"episode {recorded_episodes}")

                    # unconditionally home the follower
                    self.return_to_initial_position(hw=ctx.hardware, duration_s=3)

                    # unconditionally home teleop too if possible by sending it to the returned teleop position
                    if teleop_supports_feedback(teleop):
                        obs = robot.get_observation()
                        home_pos = {k: v for k, v in obs.items() if k.endswith(".pos")}

                        # add warning for user sattyamjjain in issues/4626 thread
                        logger.warning(
                            "\n\n\nMoving teleoperation (leader) arm, REMOVE HANDS FROM DEVICE, CHECK THAT SPACE IS CLEAR.\n\nWaiting 10 seconds...\n\n"
                        )
                        time.sleep(10)

                        teleop_smooth_move_to(teleop, home_pos, duration_s=5)
                        teleop.disable_torque()

                    # must unconditionally run reset_loop(), inner logic affects other parts of the code so we capture results in its bool return
                    rerecord_occurred_during_reset = self._reset_loop(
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

                    if rerecord_occurred_during_main_loop or rerecord_occurred_during_reset:
                        logger.info("Rerecord has been triggered, resetting buffer and flags")
                        events.rerecord_episode.clear()
                        events.exit_early.clear()
                        dataset.clear_episode_buffer()

                        # returns to its initial joint positions captured at startup
                        if self.config.reset_to_initial_position:
                            self.return_to_initial_position(hw=ctx.hardware, duration_s=1)

                    else:
                        dataset.save_episode()
                        recorded_episodes += 1

            finally:
                timer.log_run_summary()
                logger.info("DAgger episodic control loop ended")
                engine.pause()

                # guarantee final episode saves data if crash occurs
                with contextlib.suppress(Exception):
                    with self._episode_lock:
                        dataset.save_episode()
                    logger.info("Final in-progress episode saved")

                # NOTE: this variable set here but still checks for CLI arg --dataset.push_to_hub=T/F in teardown()
                self._needs_push.set()

    # copied mostly from episodic.py, meant to allow teleop usage for resetting the environment between episodes
    # arguably should be named something like "_teleop_reset_loop()"?
    def _reset_loop(
        self,
        ctx: RolloutContext,
        robot,
        teleop,
        events: DAggerEvents,
        fps: float,
        control_time_s: float,
        display_data: bool,
        display_mode: str,
        display_compressed: bool,
        timer: CycleTimer | None = None,
    ) -> bool:
        logger.info(f"Starting reset loop, running for {control_time_s} seconds...")

        processors = ctx.processors

        if timer is None:
            timer = CycleTimer(fps, 1)

        timestamp = 0.0
        start_t = time.perf_counter()

        # reset attributes before entering loop to avoid instant loop exit
        #   NOTE: we still need them in this loop since they are what triggers on key presses and the break conditions to the loop
        events.exit_early.clear()
        events.rerecord_episode.clear()

        rerecord_during_reset = False

        while timestamp < control_time_s:
            timer.tick(new_cycle=True)

            # trigger exit or re-record from during the reset loop like lerobot-record
            if events.exit_early.is_set():
                logger.info("Exiting reset loop early.")
                events.exit_early.clear()
                break
            if events.rerecord_episode.is_set():
                logger.info("Rerecording previous episode")
                rerecord_during_reset = True
                events.rerecord_episode.clear()
                break

            if ctx.runtime.shutdown_event.is_set():
                break

            # standard teleop loop
            obs = robot.get_observation()

            if teleop is not None:
                act = teleop.get_action()
                act_teleop = processors.teleop_action_processor((act, obs))
                robot_action = processors.robot_action_processor((act_teleop, obs))
                robot.send_action(robot_action)

                if display_data:
                    obs_processed = processors.robot_observation_processor(obs)
                    log_visualization_data(
                        display_mode,
                        observation=obs_processed,
                        action=act_teleop,
                        compress_images=display_compressed,
                    )

            timestamp = time.perf_counter() - start_t

        timer.log_run_summary()
        return rerecord_during_reset

    # ------------------------------------------------------------------
    # Continuous recording mode (record_autonomous=True)
    # ------------------------------------------------------------------

    def _run_continuous(self, ctx: RolloutContext) -> None:
        """Sentry-like continuous recording with intervention tagging.

        Episodes are auto-rotated every ``episode_time_s`` seconds and
        uploaded in the background every ``upload_every_n_episodes`` episodes.
        Both autonomous and correction frames are recorded; corrections are
        tagged with ``intervention=True``.
        """
        engine = self._require_engine()
        cfg = ctx.runtime.cfg
        robot = ctx.hardware.robot_wrapper
        teleop = self._require_teleop(ctx.hardware)
        dataset = self._require_dataset(ctx.data)
        events = self._events
        interpolator = self._require_interpolator()
        features = ctx.data.dataset_features

        timer = CycleTimer(cfg.fps, interpolator.multiplier)
        correction_stride = interpolator.multiplier
        task_str = cfg.dataset.single_task if cfg.dataset else cfg.task
        play_sounds = cfg.play_sounds

        engine.reset()
        interpolator.reset()
        events.reset()
        engine.resume()

        last_action: RobotAction | None = None
        correction_tick = 0
        start_time = time.perf_counter()
        episode_start = time.perf_counter()
        episodes_since_push = 0
        episode_duration_s = self._episode_duration_s
        logger.info("DAgger continuous recording started (episode_duration=%.0fs)", episode_duration_s)

        with VideoEncodingManager(dataset):
            try:
                while not events.stop_recording.is_set() and not ctx.runtime.shutdown_event.is_set():
                    self._tick(timer, new_cycle=interpolator.needs_new_action())

                    if cfg.duration > 0 and (time.perf_counter() - start_time) >= cfg.duration:
                        logger.info("Duration limit reached (%.0fs)", cfg.duration)
                        break

                    # Process transitions
                    transition = events.consume_transition()
                    if transition is not None:
                        old_phase, new_phase = transition
                        self._apply_transition(
                            old_phase,
                            new_phase,
                            engine,
                            interpolator,
                            teleop,
                            ctx,
                            last_action,
                            timer,
                        )
                        if new_phase == DAggerPhase.AUTONOMOUS:
                            last_action = None
                        elif new_phase == DAggerPhase.CORRECTING:
                            # Corrections carry their own recording phase: each
                            # intervention opens with a recorded frame and then
                            # records every ``multiplier``-th tick.  Autonomous
                            # frames are gated by the interpolator instead, so
                            # the two cadences never share a counter whose parity
                            # one could shift under the other.
                            correction_tick = 0

                    phase = events.phase
                    with timer.section("observe"):
                        obs = robot.get_observation()

                    # --- CORRECTING: human teleop control ---
                    # TODO(Steven): teleop runs at the same FPS as the policy. To
                    # decouple the two, sample teleop at its native rate and
                    # interpolate to the control loop's tick rate.
                    if phase == DAggerPhase.CORRECTING:
                        with timer.section("process_obs"):
                            obs_processed = ctx.processors.robot_observation_processor(obs)
                        with timer.section("teleop"):
                            teleop_action = teleop.get_action()
                            processed_teleop = ctx.processors.teleop_action_processor((teleop_action, obs))
                            robot_action_to_send = ctx.processors.robot_action_processor(
                                (processed_teleop, obs)
                            )
                        with timer.section("send"):
                            robot.send_action(robot_action_to_send)
                        last_action = robot_action_to_send
                        with timer.section("telemetry"):
                            self._log_telemetry(
                                obs_processed, robot_action_to_transition(processed_teleop), ctx.runtime
                            )
                        if correction_tick % correction_stride == 0:
                            with timer.section("record"):
                                obs_frame = build_dataset_frame(features, obs_processed, prefix=OBS_STR)
                                action_frame = build_dataset_frame(features, processed_teleop, prefix=ACTION)
                                frame = {
                                    **obs_frame,
                                    **action_frame,
                                    "task": task_str,
                                    "intervention": np.array([True], dtype=bool),
                                }
                                dataset.add_frame(frame)
                        correction_tick += 1

                    # --- PAUSED: hold position ---
                    elif phase == DAggerPhase.PAUSED:
                        if last_action:
                            with timer.section("send"):
                                if robot.supports_hold:
                                    robot.hold()
                                else:
                                    robot.send_action(last_action)

                    # --- AUTONOMOUS: policy control ---
                    else:
                        with timer.section("process_obs"):
                            obs_processed = self._process_observation_and_notify(ctx.processors, obs)

                        if self._handle_warmup(cfg.use_torch_compile, timer):
                            continue

                        step = send_next_action(obs_processed, obs, ctx, interpolator, timer)
                        if step is not None:
                            action_dict = transition_to_robot_action(step)
                            with timer.section("telemetry"):
                                self._log_telemetry(obs_processed, step, ctx.runtime)
                            last_action = ctx.processors.robot_action_processor((action_dict, obs))
                            if interpolator.emitted_policy_action:
                                with timer.section("record"):
                                    obs_frame = build_dataset_frame(features, obs_processed, prefix=OBS_STR)
                                    action_frame = build_dataset_frame(features, action_dict, prefix=ACTION)
                                    frame = {
                                        **obs_frame,
                                        **action_frame,
                                        "task": engine.dispatched_task,
                                        "intervention": np.array([False], dtype=bool),
                                    }
                                    dataset.add_frame(frame)

                        engine.pump_query(obs_processed)

                    # Episode rotation derived from the video file-size target.
                    # Saving is deferred while a correction is ongoing so the
                    # episode boundary lands on a clean autonomous frame.
                    elapsed = time.perf_counter() - episode_start
                    if elapsed >= episode_duration_s and phase != DAggerPhase.CORRECTING:
                        with (
                            self._pause_for_recording(ctx, resume_allowed=events.permits_autonomous_motion),
                            self._episode_lock,
                        ):
                            dataset.save_episode()
                        episodes_since_push += 1
                        self._needs_push.set()
                        logger.info(
                            "Episode saved (total: %d, elapsed: %.1fs)",
                            dataset.num_episodes,
                            elapsed,
                        )
                        log_say(f"Episode {dataset.num_episodes} saved", play_sounds)
                        # ``save_episode`` blocks inside the timed loop body: report
                        # the episode, then drop the partial group and the gap it
                        # opened, which are finalisation rather than cadence.
                        timer.log_episode_summary(f"episode {dataset.num_episodes}")
                        timer.restart()

                        if episodes_since_push >= self.config.upload_every_n_episodes:
                            self._background_push(dataset, cfg)
                            episodes_since_push = 0

                        episode_start = time.perf_counter()

                    timer.wait()

            finally:
                logger.info("DAgger continuous control loop ended — pausing engine")
                timer.log_run_summary()
                engine.pause()
                with contextlib.suppress(Exception):
                    with self._episode_lock:
                        dataset.save_episode()
                    self._needs_push.set()
                    logger.info("Final in-progress episode saved")

    # ------------------------------------------------------------------
    # Corrections-only mode (record_autonomous=False)
    # ------------------------------------------------------------------

    def _run_corrections_only(self, ctx: RolloutContext) -> None:
        """Record only human correction windows.  Each correction = one episode.

        The policy runs autonomously without recording.  When the user
        pauses and starts a correction, frames are recorded with
        ``intervention=True``.  Stopping the correction saves the episode.
        The dataset can be uploaded on demand via the upload key/pedal.
        """
        engine = self._require_engine()
        cfg = ctx.runtime.cfg
        robot = ctx.hardware.robot_wrapper
        teleop = self._require_teleop(ctx.hardware)
        dataset = self._require_dataset(ctx.data)
        events = self._events
        interpolator = self._require_interpolator()
        features = ctx.data.dataset_features
        num_episodes = self.config.num_episodes
        if num_episodes is None:  # resolved from --dataset.num_episodes in setup()
            raise RuntimeError(f"{type(self).__name__}: num_episodes not resolved; call setup() first")

        timer = CycleTimer(cfg.fps, interpolator.multiplier)
        correction_stride = interpolator.multiplier
        task_str = cfg.dataset.single_task if cfg.dataset else cfg.task
        play_sounds = cfg.play_sounds

        engine.reset()
        interpolator.reset()
        events.reset()
        engine.resume()

        last_action: RobotAction | None = None
        start_time = time.perf_counter()
        correction_tick = 0
        recorded = 0
        logger.info("DAgger corrections-only recording started (target: %d episodes)", num_episodes)

        with VideoEncodingManager(dataset):
            try:
                while (
                    recorded < num_episodes
                    and not events.stop_recording.is_set()
                    and not ctx.runtime.shutdown_event.is_set()
                ):
                    self._tick(timer, new_cycle=interpolator.needs_new_action())

                    if cfg.duration > 0 and (time.perf_counter() - start_time) >= cfg.duration:
                        logger.info("Duration limit reached (%.0fs)", cfg.duration)
                        break

                    # Process transitions
                    transition = events.consume_transition()
                    if transition is not None:
                        old_phase, new_phase = transition
                        self._apply_transition(
                            old_phase,
                            new_phase,
                            engine,
                            interpolator,
                            teleop,
                            ctx,
                            last_action,
                            timer,
                        )
                        if new_phase == DAggerPhase.AUTONOMOUS:
                            last_action = None
                        elif new_phase == DAggerPhase.CORRECTING:
                            # Every intervention opens with a recorded frame and
                            # then records every ``multiplier``-th tick, so each
                            # correction episode holds ``fps`` frames per second
                            # whatever the phase the autonomous run left behind.
                            correction_tick = 0

                        # Correction ended -> save episode (blocking if not streaming)
                        if old_phase == DAggerPhase.CORRECTING and new_phase == DAggerPhase.PAUSED:
                            with (
                                self._pause_for_recording(
                                    ctx, resume_allowed=events.permits_autonomous_motion
                                ),
                                self._episode_lock,
                            ):
                                dataset.save_episode()
                            recorded += 1
                            self._needs_push.set()
                            logger.info("Correction %d/%d saved", recorded, num_episodes)
                            log_say(f"Correction {recorded} saved", play_sounds)
                            # ``save_episode`` blocks inside the timed loop body: report
                            # the correction, then drop the partial group and the gap it
                            # opened, which are finalisation rather than cadence.
                            timer.log_episode_summary(f"correction {recorded}")
                            timer.restart()

                    # On-demand upload
                    if events.upload_requested.is_set():
                        events.upload_requested.clear()
                        logger.info("Upload requested by user")
                        self._background_push(dataset, cfg)

                    phase = events.phase
                    with timer.section("observe"):
                        obs = robot.get_observation()

                    # --- CORRECTING: human teleop control + recording ---
                    # TODO(Steven): teleop runs at the same FPS as the policy. To
                    # decouple the two, sample teleop at its native rate and
                    # interpolate to the control loop's tick rate.
                    if phase == DAggerPhase.CORRECTING:
                        with timer.section("process_obs"):
                            obs_processed = ctx.processors.robot_observation_processor(obs)
                        with timer.section("teleop"):
                            teleop_action = teleop.get_action()
                            processed_teleop = ctx.processors.teleop_action_processor((teleop_action, obs))
                            robot_action_to_send = ctx.processors.robot_action_processor(
                                (processed_teleop, obs)
                            )
                        with timer.section("send"):
                            robot.send_action(robot_action_to_send)
                        last_action = robot_action_to_send
                        with timer.section("telemetry"):
                            self._log_telemetry(
                                obs_processed, robot_action_to_transition(processed_teleop), ctx.runtime
                            )

                        if correction_tick % correction_stride == 0:
                            with timer.section("record"):
                                obs_frame = build_dataset_frame(features, obs_processed, prefix=OBS_STR)
                                action_frame = build_dataset_frame(features, processed_teleop, prefix=ACTION)
                                dataset.add_frame(
                                    {
                                        **obs_frame,
                                        **action_frame,
                                        "task": task_str,
                                        "intervention": np.array([True], dtype=bool),
                                    }
                                )
                        correction_tick += 1

                    # --- PAUSED: hold position ---
                    elif phase == DAggerPhase.PAUSED:
                        if last_action:
                            with timer.section("send"):
                                if robot.supports_hold:
                                    robot.hold()
                                else:
                                    robot.send_action(last_action)

                    # --- AUTONOMOUS: policy control (no recording) ---
                    else:
                        with timer.section("process_obs"):
                            obs_processed = self._process_observation_and_notify(ctx.processors, obs)

                        if self._handle_warmup(cfg.use_torch_compile, timer):
                            continue

                        step = send_next_action(obs_processed, obs, ctx, interpolator, timer)
                        if step is not None:
                            action_dict = transition_to_robot_action(step)
                            with timer.section("telemetry"):
                                self._log_telemetry(obs_processed, step, ctx.runtime)
                            last_action = ctx.processors.robot_action_processor((action_dict, obs))

                        engine.pump_query(obs_processed)

                    timer.wait()

            finally:
                logger.info("DAgger corrections-only loop ended — pausing engine")
                timer.log_run_summary()
                engine.pause()
                with contextlib.suppress(Exception):
                    with self._episode_lock:
                        dataset.save_episode()
                    self._needs_push.set()
                    logger.info("Final in-progress episode saved")

    # ------------------------------------------------------------------
    # State-machine transition side-effects
    # ------------------------------------------------------------------

    def _apply_transition(
        self,
        old_phase: DAggerPhase,
        new_phase: DAggerPhase,
        engine: InferenceEngine,
        interpolator: ActionInterpolator,
        teleop: Teleoperator,
        ctx: RolloutContext,
        prev_action: RobotAction | None,
        timer: CycleTimer | None = None,
    ) -> None:
        """Execute side-effects for a validated phase transition, including smooth handovers.

        The smooth handovers below can be disabled with
        ``--strategy.smooth_handover=false`` (useful for clutch-style teleops
        that re-reference at the current robot pose on engage).

        AUTONOMOUS -> PAUSED (actuated teleop):
            Pause the engine, then drive the leader arm to the follower's last
            commanded position so the operator takes over without a jerk.

        PAUSED -> CORRECTING (non-actuated teleop):
            Slide the follower to the teleop's current pose so the robot meets
            the operator's hand rather than jumping to it on the first frame.

        CORRECTING -> PAUSED (actuated teleop):
            Re-enable torque to hold position after correction.
            This will be potentially useful if cancelling the correction recording

        PAUSED -> AUTONOMOUS:
            Reset and resume the inference engine.
        """
        robot = ctx.hardware.robot_wrapper

        logger.info("Phase transition: %s -> %s", old_phase.value, new_phase.value)
        if old_phase == DAggerPhase.AUTONOMOUS and new_phase == DAggerPhase.PAUSED:
            logger.info("Pausing engine - robot holds position")
            engine.pause()
            self.hold_control_state(ctx.hardware)

            if self.config.smooth_handover and teleop_supports_feedback(teleop) and prev_action is not None:
                # TODO(Maxime): prev_action is in robot action key space (output of robot_action_processor).
                # send_feedback expects teleop feedback key space. For homogeneous setups (e.g. SO-101
                # leader + SO-101 follower) the keys are identical so this works. If the processor pipeline
                # does non-trivial key renaming (e.g. a rename_map on action keys), the interpolation in
                # teleop_smooth_move_to silently no-ops and the arm doesn't move.

                # add warning for user sattyamjjain in issues/4626 thread
                logger.warning(
                    "\n\n\nMoving teleoperation (leader) arm, REMOVE HANDS FROM DEVICE, CHECK THAT SPACE IS CLEAR.\n\nWaiting 10 seconds...\n\n"
                )
                time.sleep(10)

                teleop_smooth_move_to(teleop, prev_action)

        elif old_phase == DAggerPhase.PAUSED and new_phase == DAggerPhase.CORRECTING:
            logger.info("Entering correction mode - human teleop control")
            # The policy may have moved the robot: drop targets held from the previous correction.
            ctx.processors.teleop_action_processor.reset()
            if (
                self.config.smooth_handover
                and not teleop_supports_feedback(teleop)
                and prev_action is not None
            ):
                logger.info("Smooth handover: sliding follower to teleop position")
                obs = robot.get_observation()
                teleop_action = teleop.get_action()
                processed = ctx.processors.teleop_action_processor((teleop_action, obs))
                target = ctx.processors.robot_action_processor((processed, obs))
                follower_smooth_move_to(robot, prev_action, target)

            # unlock the teleop for human control
            if teleop_supports_feedback(teleop):
                teleop.disable_torque()

        elif old_phase == DAggerPhase.CORRECTING and new_phase == DAggerPhase.PAUSED:
            if teleop_supports_feedback(teleop):
                teleop.enable_torque()

        elif new_phase == DAggerPhase.AUTONOMOUS:
            logger.info("Resuming autonomous mode - resetting engine and interpolator")
            interpolator.reset()
            engine.reset()
            engine.resume()

            # release teleop before resuming the policy
            if teleop_supports_feedback(teleop):
                teleop.disable_torque()

        # Transitions are one-off operator events that run inside the control
        # loop's timed body, and the smooth-handover ramps above block for a
        # good fraction of a second.  Left in the timer's accumulator they would
        # blow the group's budget and report a healthy loop as slow, so drop the
        # partial group that contains the transition.  This also re-arms the
        # start-up exemption, which returning to AUTONOMOUS needs anyway: the
        # reset interpolator re-primes over two ticks, exactly like loop
        # start-up, so the group spanning them legitimately runs over.
        if timer is not None:
            timer.restart()

    # ------------------------------------------------------------------
    # Background push (shared by both modes)
    # ------------------------------------------------------------------

    def _background_push(self, dataset, cfg) -> None:
        """Queue a Hub push on the single-worker executor.

        The executor's max_workers=1 guarantees at most one push runs at
        a time; submitted tasks are queued rather than dropped.  Pushes
        are blocked while the operator is mid-correction to avoid
        uploading a partially-recorded episode.
        """
        if self._push_executor is None:
            return

        if self._events.phase == DAggerPhase.CORRECTING:
            logger.info("Skipping push — correction in progress")
            return

        if self._pending_push is not None and not self._pending_push.done():
            logger.info("Previous push still in progress; queueing next")

        def _push() -> None:
            try:
                with self._episode_lock:
                    if safe_push_to_hub(
                        dataset,
                        tags=cfg.dataset.tags if cfg.dataset else None,
                        private=cfg.dataset.private if cfg.dataset else False,
                    ):
                        self._needs_push.clear()
                        logger.info("Background push to hub complete")
            except Exception as e:
                logger.error("Background push failed: %s", e)

        self._pending_push = self._push_executor.submit(_push)
        logger.info("Background push task submitted")
