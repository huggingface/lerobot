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

"""Synchronous inference: predict a chunk inline when the previous one has executed.

One engine runs every synchronous loop: robot rollouts (``get_action``), simulated
evaluation over batched environments and user scripts (``step``). It drives the
:class:`~lerobot.inference.execution.ChunkRuntime` and
:func:`~lerobot.inference.prediction.predict_chunk` the asynchronous engines use,
on the caller's clock: each chunk executes completely before the next is predicted.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Generator, Mapping
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch
from torch import Tensor

from lerobot.lerobot_types import EnvTransition, PolicyPrediction
from lerobot.policies import PreTrainedPolicy, prepare_observation_for_inference
from lerobot.processor import (
    PolicyProcessorPipeline,
    RenameObservationsProcessorStep,
    create_transition,
)
from lerobot.utils.constants import ACTION, OBS_ACTION, OBS_PREFIX, OBS_STR, TASK
from lerobot.utils.feature_utils import build_dataset_frame

from .base import InferenceEngine, InferenceRobot, PolicyQuery
from .contracts import ActionChunk, ActionProvenance, ChunkPolicySpec, ExecutionMode, ObservationSnapshot
from .execution import ChunkRuntime
from .history import ExecutionRecord, apply_history, history_tensor, policy_history, recorded_names
from .prediction import chunk_inference_context, predict_chunk, rename_prediction

logger = logging.getLogger(__name__)


@runtime_checkable
class _StreamingPolicy(Protocol):
    """Optional for action-only policies whose postprocessor can process independent blocks."""

    def iter_action_blocks(self, batch: dict[str, Any], steps: int) -> Generator[Tensor]:
        """Yield exactly ``steps`` actions in ordered [B, T, A] blocks. Release resources on close."""
        ...


@dataclass
class _ActionStream:
    blocks: Generator[Tensor]
    prepared: dict[str, Any]
    remaining: int


class SyncInferenceEngine(InferenceEngine):
    """Record every tick, predict a chunk inline when the previous one has executed, play it back.

    ``step`` takes batched observations (``[B, ...]``, any number of environments) and
    returns ``[B, A]``; ``get_action`` serves one robot from its observation frame. Each
    chunk uses one preprocessed observation window. A streaming policy can deliver
    the actions in blocks, each validated and postprocessed before playback.
    """

    def __init__(
        self,
        policy: PreTrainedPolicy,
        preprocessor: PolicyProcessorPipeline,
        postprocessor: PolicyProcessorPipeline,
        *,
        fps: float | None = None,
        observation_keys: list[str] | None = None,
        task: str = "",
        device: str | None = None,
        dataset_features: dict | None = None,
        robot_type: str = "",
        robot_wrapper: InferenceRobot | None = None,
    ) -> None:
        """Own the policy and its processors.

        Args:
            policy: The policy; its ``chunk_inference_spec`` and config say what to sample.
            preprocessor: Its saved preprocessor; runs once per chunk.
            postprocessor: Its saved postprocessor; runs on whole chunks or streamed blocks.
            fps: Ticks per unit of the times passed to ``step``: the control rate for times in
                seconds. ``None`` counts times in ticks (e.g. simulation steps).
            observation_keys: Keys of the observations passed to ``step``, before any rename;
                defaults to the observation keys of ``dataset_features``, else the policy's
                input features.
            task: The initial instruction (``get_action``).
            device: Where ``get_action`` places observations.
            dataset_features: The robot's dataset features (``get_action`` and text queries).
            robot_type: The robot type passed to the policy (``get_action``).
            robot_wrapper: The robot, whose capture times sample past observations.
        """
        super().__init__(task=task)
        self._policy = policy
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self._dataset_features = dataset_features or {}
        self._device = torch.device(device or "cpu")
        self._robot_type = robot_type
        self._robot = robot_wrapper
        self._spec = policy.chunk_inference_spec()
        self._stream: _ActionStream | None = None
        if observation_keys is None:
            observation_keys = [key for key in self._dataset_features if key.startswith(OBS_STR)] or list(
                policy.config.input_features or {}
            )
        names = recorded_names(
            observation_keys,
            (
                step.rename_map
                for step in preprocessor.steps
                if isinstance(step, RenameObservationsProcessorStep)
            ),
        )
        self._recorded_names = names
        action_feature = (getattr(policy.config, "output_features", None) or {}).get(ACTION)
        self._action_dim = action_feature.shape[0] if action_feature is not None else None
        self._model_action_dim: int | None = None
        self._batch_size: int | None = None
        self._pending_dispatch: Tensor | None = None
        self._instructions: tuple[str, ...] | None = None
        interval = 1 / fps if fps else 1.0
        self._record = ExecutionRecord(
            policy_history(policy.config, names),
            interval=interval,
            action_padding_value=self._padding_action,
        )
        # Inference is inline and on the caller's clock: no age or deadline applies.
        self._now = 0.0
        self._runtime = ChunkRuntime(
            mode=ExecutionMode.CHUNK,
            action_interval=interval,
            refill_seconds=0.0,
            max_observation_age_s=math.inf,
            action_timeout_s=math.inf,
            startup_timeout_s=math.inf,
            complete_execution=True,
            clock=lambda: self._now,
        )
        self._runtime.activate()
        self.prediction: PolicyPrediction | None = None
        if self._record.active:
            logger.info("Sampling the policy's past inputs by capture time at %.1f Hz", 1 / interval)
        logger.info("SyncInferenceEngine initialized (device=%s)", self._device)

    def _padding_action(self) -> Tensor:
        if self._action_dim is None or self._batch_size is None:
            raise ValueError("Command history padding needs the policy's action feature.")
        return torch.zeros(self._batch_size, self._action_dim)

    def start(self) -> None:
        """No background resources to start."""
        logger.info("SyncInferenceEngine started (inline mode — no background thread)")

    def stop(self) -> None:
        """Release any generation still in progress."""
        self.drop_queued_actions()
        logger.info("SyncInferenceEngine stopped")

    def _close_stream(self) -> None:
        if self._stream is not None:
            stream, self._stream = self._stream, None
            stream.blocks.close()

    def reset(self) -> None:
        """Start a new episode: reset the policy, its processors, the record and the chunk."""
        logger.info("Resetting sync inference state (policy + processors)")
        self._close_stream()
        self._policy.reset()
        self._preprocessor.reset()
        self._postprocessor.reset()
        self._record.clear()
        self._pending_dispatch = None
        self._instructions = None
        self._batch_size = None
        self._runtime.invalidate()
        self.prediction = None
        # The policy was just reset, so a pending task change has nothing stale to flush.
        self._discard_task_change()

    @property
    def queued_actions(self) -> int:
        """Actions ready for playback, excluding blocks still being generated."""
        return self._runtime.queue.qsize()

    def drop_queued_actions(self) -> None:
        """Discard the remaining actions, e.g. after an instruction change.

        A policy fed back its complete chunks cannot continue after an interrupted
        one, so for it this starts a new episode.
        """
        if self._spec.complete_execution and (
            self.queued_actions or self._pending_dispatch is not None or self._stream is not None
        ):
            self.reset()
            return
        self._close_stream()
        self._pending_dispatch = None
        self._runtime.invalidate()

    def acknowledge_hold(self) -> None:
        """Plan from a fresh observation when motion resumes."""
        self.drop_queued_actions()

    def record_dispatch(self) -> None:
        """Confirm the last proposed command after a successful send or environment step."""
        super().record_dispatch()
        if self._pending_dispatch is not None:
            self._record.dispatched(self._pending_dispatch)
            self._pending_dispatch = None

    def step(
        self, observation: dict[str, Any], time: float, recorded: Mapping[str, Any] | None = None
    ) -> Tensor:
        """Record this tick and return its postprocessed action ``[B, A]``.

        Call :meth:`record_dispatch` after the environment accepts the command.
        Keep the batch size and environment order fixed until :meth:`reset`.
        When this tick starts a new chunk, :attr:`prediction` holds what the policy predicted
        besides it (``None`` otherwise).

        Args:
            observation: The batch the policy preprocessor receives this tick.
            time: The tick's capture time, increasing within an episode.
            recorded: The values to record for this tick (e.g. compact camera frames);
                defaults to the observation's tensors.
        """
        tensors = {key: value for key, value in observation.items() if isinstance(value, Tensor)}
        sizes = {
            value.shape[0] for key, value in tensors.items() if key.startswith(OBS_PREFIX) and value.ndim
        }
        if len(sizes) > 1:
            raise ValueError(f"Observation batch sizes disagree: {sorted(sizes)}.")
        batch_size = next(iter(sizes), 1)
        if self._batch_size is not None and batch_size != self._batch_size:
            raise ValueError(
                "Batch size changed within an episode. Reset the engine before changing environments."
            )
        if self._pending_dispatch is not None:
            # A failed send or step left a gap in the sequence this policy depends on.
            self.drop_queued_actions()
        tasks = observation.get(TASK)
        instructions = (tasks,) if isinstance(tasks, str) else tuple(tasks) if tasks is not None else ()
        if self._instructions is not None and self._instructions != instructions:
            # The queue holds one chunk for the whole batch.
            self.drop_queued_actions()
        self._instructions = instructions
        self._batch_size = batch_size
        self._now = time
        self._record.observe(time, tensors if recorded is None else recorded)
        if self._runtime.should_request():
            try:
                with chunk_inference_context(ExecutionMode.CHUNK):
                    self._predict(observation, time)
            except Exception:
                self.drop_queued_actions()
                raise
        queued = self._runtime.pop()
        if queued is None:
            raise RuntimeError("The policy returned no action to execute.")
        action, provenance = queued
        if OBS_ACTION in self._record.history or self._spec.complete_execution:
            self._pending_dispatch = action
        self.prediction = self._runtime.take_prediction()
        return action

    def _predict(self, observation: dict[str, Any], time: float) -> None:
        if self._stream is not None:
            # Later blocks belong to the same observation and request as the first.
            source = self._runtime.current
            if source is None:
                raise RuntimeError("Missing origin of a streamed action block.")
            actions, _ = self._actions(self._stream.prepared)
            self._runtime.queue.merge(actions, actions, 0, task=source.task, provenance=source)
            return

        # One snapshot labels the chunk: an instruction changed during inference is the next chunk's.
        task, task_version = self.task, self.task_version
        request = self._runtime.begin(ObservationSnapshot({}, time, task, task_version))
        if request is None:
            raise RuntimeError("The synchronous runtime refused a chunk request.")
        history = self._record.sample(time)
        batch = apply_history(
            dict(observation), history, lambda name, value: history_tensor(name, value, self._device)
        )
        prepared = self._preprocessor(batch)
        if isinstance(self._policy, _StreamingPolicy) and not self._policy.config.prediction_features:
            steps = self._spec.execution_steps
            self._stream = _ActionStream(self._policy.iter_action_blocks(prepared, steps), prepared, steps)
        actions, prediction = self._actions(prepared)
        chunk = ActionChunk(
            model_actions=None,
            canonical_actions=actions,
            provenance=ActionProvenance(time, task, task_version),
            execution_steps=len(actions),
            prediction=rename_prediction(prediction, self._recorded_names) if prediction else None,
        )
        if not self._runtime.accept(request, chunk, task_version=task_version):
            raise RuntimeError(self._runtime.failure or "The synchronous runtime rejected a chunk.")

    def _actions(self, prepared: dict[str, Any]) -> tuple[Tensor, PolicyPrediction | None]:
        spec, block = self._spec, None
        if self._stream is not None:
            stream = self._stream
            block = next(stream.blocks, None)
            if not isinstance(block, Tensor) or block.ndim != 3 or not 0 < block.shape[1] <= stream.remaining:
                raise ValueError(f"Expected an action block with 1 to {stream.remaining} steps.")
            stream.remaining -= block.shape[1]
            spec = ChunkPolicySpec(block.shape[1], block.shape[1])
            if not stream.remaining:
                self._close_stream()
        prediction = predict_chunk(
            self._policy,
            self._postprocessor,
            prepared,
            spec=spec,
            action_block=block,
            batch_size=self._batch_size,
            mode=ExecutionMode.CHUNK,
            canonical_action_dim=self._action_dim or 0,
            model_action_dim=self._model_action_dim,
            device=self._device,
        )
        self._model_action_dim = prediction.model_actions.shape[2]
        # The runtime queues time first: [T, B, A].
        return prediction.canonical_actions.transpose(0, 1).to("cpu"), prediction.prediction

    @staticmethod
    def observation_keys(observation: Mapping[str, Any]) -> list[str]:
        """The observation keys of a batch, for ``observation_keys``."""
        return [key for key in observation if key.startswith(OBS_PREFIX)]

    def get_action(self, obs_frame: dict | None) -> torch.Tensor | EnvTransition | None:
        """Record ``obs_frame`` and return this tick's action tensor.

        When this tick starts a chunk that came with a prediction, returns it with the action
        as a transition.
        """
        if obs_frame is None:
            return None
        # Shallow copy is intentional: the caller (`send_next_action`) builds
        # ``obs_frame`` fresh per tick via ``build_dataset_frame``, so the
        # tensor/array values are not shared with any other reader.
        observation = copy(obs_frame)
        autocast_ctx = (
            torch.autocast(device_type=self._device.type)
            if self._device.type == "cuda" and self._policy.config.use_amp
            else nullcontext()
        )
        task, task_changed = self._take_task()
        if task_changed:
            # The queued actions were computed under the previous instruction; drop them so the
            # new one takes effect on this tick.
            logger.info("Task changed to '%s': dropping precomputed actions", task)
            self.drop_queued_actions()
        captured = getattr(self._robot, "observation_time", None)
        recorded = dict(observation)
        measure = self.latency.interval_s > 0 and not self.queued_actions
        started = time.monotonic() if measure else 0.0
        with autocast_ctx:
            batch = prepare_observation_for_inference(observation, self._device, task, self._robot_type)
            action = self.step(
                batch, captured if captured is not None else time.monotonic(), recorded=recorded
            )
        if measure:
            completed = time.monotonic()
            self.latency.record(completed - started, completed)
        # ``task`` is the pre-inference snapshot: a /subtask landing mid-inference must
        # not relabel this action.
        self._set_dispatched_task(task)
        # Policy's own dimension order — the order ``send_next_action`` labels it with.
        action_tensor = action.squeeze(0).cpu()
        if self.prediction is None:
            return action_tensor
        return create_transition(action=action_tensor, prediction=self.prediction)

    def dispatch_allowed(self) -> bool:
        """Permit dispatch unless an external planner has yet to issue its first instruction.

        Inline inference has no worker to pause, so the planner hold is applied here: the
        control loop clears interpolation and holds the robot until the first reply.
        """
        return not self.hold_for_planner()

    # ------------------------------------------------------------------
    # Text queries
    # ------------------------------------------------------------------

    @property
    def supports_text_queries(self) -> bool:
        """True when an external text backend is attached or the policy has a text head."""
        return super().supports_text_queries or self._policy.supports_text_generation()

    @property
    def control_thread_owns_policy(self) -> bool:
        """Inference runs inline on the control thread, so queries are served there too."""
        return True

    def _generate_text(self, obs_processed: dict, query: PolicyQuery) -> str:
        """Run the policy's text head on the current observation."""
        obs_frame = build_dataset_frame(self._dataset_features, obs_processed, prefix=OBS_STR)
        autocast_ctx = (
            torch.autocast(device_type=self._device.type)
            if self._device.type == "cuda" and self._policy.config.use_amp
            else nullcontext()
        )
        # Live task, read without consuming the task-changed edge (the action path needs it).
        task = self.task
        # Generation blocks the control thread, so any precomputed chunk is stale by its
        # full duration afterwards. Drop it and resume from fresh inference, matching the
        # hold-and-invalidate rule of the asynchronous backends.
        self.drop_queued_actions()
        with torch.inference_mode(), autocast_ctx:
            observation = prepare_observation_for_inference(obs_frame, self._device, task, self._robot_type)
            observation = self._mark_query(observation, query)
            # Reusing the action path's preprocessor is safe only while its steps are
            # stateless per call; the one that is not (an enabled RelativeActionsProcessorStep)
            # is rejected for this backend at context-build time.
            observation = self._preprocessor(observation)
            # No str() coercion: _service_query validates the return value.
            return self._policy.generate_text(observation)
