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

"""Composition of independently processed local and remote autonomous policies."""

from __future__ import annotations

import logging
import math
import time
import traceback
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from threading import Event

import torch

from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.processor import policy_output_to_transition, transition_to_policy_action
from lerobot.utils.constants import OBS_STATE

from .base import InferenceEngine
from .factory import RemoteInferenceConfig

logger = logging.getLogger(__name__)


@dataclass
class PolicyComponentConfig:
    """One local checkpoint or remote deployment and its ordered robot channels."""

    path: str | None = None
    action_names: list[str] = field(default_factory=list)
    state_names: list[str] = field(default_factory=list)
    # Checkpoint image feature -> robot dataset image feature (identity is allowed).
    image_map: dict[str, str] = field(default_factory=dict)
    revision: str | None = None
    device: str | None = None
    remote: RemoteInferenceConfig | None = None

    def __post_init__(self) -> None:
        """Reject ambiguous channel declarations."""
        if bool(self.path) == (self.remote is not None) or not self.action_names:
            raise ValueError(
                "Each component requires exactly one path or remote deployment and ordered action_names"
            )
        if self.remote is not None:
            if self.device is not None or self.revision is not None:
                raise ValueError("A remote component owns its checkpoint revision and device on the server")
            if self.remote.mode != "chunk":
                raise ValueError("Composite remote components support chunk mode only")
        for names in (self.action_names, self.state_names):
            if len(names) != len(set(names)) or any(not name for name in names):
                raise ValueError("Component channel names must be nonempty and unique")


@dataclass
class CompositePolicyConfig:
    """Deployment composition, not a trainable policy or checkpoint format."""

    policies: list[PolicyComponentConfig]
    # Bounds capture-to-dispatch age, including both inline inference calls.
    max_observation_age_s: float = 0.5

    def __post_init__(self) -> None:
        """Reject collisions and invalid freshness bounds."""
        if len(self.policies) < 2:
            raise ValueError("A composite requires at least two policies")
        if not math.isfinite(self.max_observation_age_s) or self.max_observation_age_s <= 0:
            raise ValueError("max_observation_age_s must be finite and positive")
        names = [name for policy in self.policies for name in policy.action_names]
        if len(names) != len(set(names)):
            raise ValueError("Composite policies have overlapping action ownership")


class PolicyObservationView:
    """Validate and copy a child view from the shared, robot-processed dataset frame."""

    def __init__(self, component: PolicyComponentConfig, policy: PreTrainedConfig, features: dict) -> None:
        """Check input selection and checkpoint action order before hardware connects."""
        self._configure(
            component,
            policy.input_features or {},
            policy.action_feature,
            getattr(policy, "action_feature_names", None),
            features,
        )

    @classmethod
    def from_features(
        cls,
        component: PolicyComponentConfig,
        input_features: dict[str, PolicyFeature],
        action_feature: PolicyFeature,
        action_names: list[str],
        features: dict,
    ) -> PolicyObservationView:
        """Validate a deployment's declared inputs without loading a local checkpoint."""
        view = cls.__new__(cls)
        view._configure(component, input_features, action_feature, action_names, features)
        return view

    def _configure(
        self,
        component: PolicyComponentConfig,
        expected: dict[str, PolicyFeature],
        action: PolicyFeature | None,
        checkpoint_names: list[str] | None,
        features: dict,
    ) -> None:
        supported = {OBS_STATE, *component.image_map}
        if set(expected) != (supported if component.state_names else set(component.image_map)):
            raise ValueError("Declare every checkpoint input using state_names and image_map")
        if any(expected[key].type != FeatureType.VISUAL for key in component.image_map):
            raise ValueError("image_map only supports visual checkpoint inputs")
        for target, source in component.image_map.items():
            if source not in features or features[source]["dtype"] not in ("image", "video"):
                raise ValueError(f"Missing robot image feature: {source}")
            shape = expected[target].shape
            if len(shape) != 3 or tuple(features[source]["shape"]) != (shape[1], shape[2], shape[0]):
                raise ValueError(f"Robot image shape differs from checkpoint: {target}")
        state = features.get(OBS_STATE, {})
        source_names = list(state.get("names") or [])
        if not set(component.state_names).issubset(source_names):
            raise ValueError("Component state_names are missing from the robot observation")
        if component.state_names and (
            expected[OBS_STATE].type != FeatureType.STATE
            or tuple(expected[OBS_STATE].shape) != (len(component.state_names),)
        ):
            raise ValueError("Component state_names do not match the checkpoint state dimension")
        if action is None or tuple(action.shape) != (len(component.action_names),):
            raise ValueError("Component action_names do not match the checkpoint action dimension")
        if checkpoint_names and list(checkpoint_names) != component.action_names:
            raise ValueError("Component action_names differ from checkpoint action_feature_names order")
        if (
            set(component.state_names) == set(component.action_names)
            and component.state_names != component.action_names
        ):
            raise ValueError("Matching state and action channels must have the same order")
        self._indices = [source_names.index(name) for name in component.state_names]
        self._images = dict(component.image_map)

    def __call__(self, frame: dict) -> dict:
        """Build an isolated child observation in checkpoint coordinates."""
        # A processor may mutate its input in place. Neither child may affect the
        # other's input or the observation retained for recording.
        selected = {target: deepcopy(frame[source]) for target, source in self._images.items()}
        if self._indices:
            selected[OBS_STATE] = frame[OBS_STATE][self._indices].copy()
        return selected


class CompositeInferenceEngine(InferenceEngine):
    """Evaluate every child on one capture and publish only a complete finite command.

    Local calls run on the control thread; remote workers own network inference.
    Every child supplies one endpoint at the shared control cadence. Remote source
    age is checked by each child, including after local processing. A late local
    result is dropped; deadlines cannot interrupt a blocked local model call.
    """

    def __init__(
        self,
        components: Sequence[tuple[InferenceEngine, PolicyObservationView, list[str]]],
        ordered_action_keys: list[str],
        *,
        task: str,
        max_observation_age_s: float,
        observation_time: Callable[[], float | None],
        shutdown_event: Event,
        observation_frame: Callable[[dict], dict] | None = None,
        observation_publishers: dict[InferenceEngine, Callable[[dict, float], None]] | None = None,
    ) -> None:
        """Own child engines with exclusive, complete action ownership."""
        super().__init__(task=task)
        names = [name for _, _, keys in components for name in keys]
        if (
            len(components) < 2
            or len(names) != len(set(names))
            or len(ordered_action_keys) != len(set(ordered_action_keys))
            or set(names) != set(ordered_action_keys)
        ):
            raise ValueError("Composite action ownership must cover every robot action exactly once")
        if not math.isfinite(max_observation_age_s) or max_observation_age_s <= 0:
            raise ValueError("max_observation_age_s must be finite and positive")
        self._components = list(components)
        self._observation_frame = observation_frame
        self._publishers = observation_publishers or {}
        self._waiting = False
        self._has_dispatched = False
        if self._publishers and observation_frame is None:
            raise ValueError("Remote components require an observation frame builder")
        self._order = list(ordered_action_keys)
        self._max_age = max_observation_age_s
        self._observation_time = observation_time
        self._shutdown = shutdown_event
        self._failure: str | None = None
        self._active = False
        self._needs_reset = True
        self._sampled_at: float | None = None
        self._last_capture: float | None = None
        self._result_version: int | None = None

    @property
    def control_thread_owns_policy(self) -> bool:
        """Report whether all children run inline; mixed runs pause during blocking saves."""
        return not self._publishers

    @property
    def failed(self) -> bool:
        """Report a latched child or freshness failure."""
        return self._failure is not None or any(engine.failed for engine, _, _ in self._components)

    @property
    def failure_traceback(self) -> str | None:
        """Describe the terminal fault without clearing it."""
        return self._failure or next(
            (engine.failure_traceback for engine, _, _ in self._components if engine.failed), None
        )

    def start(self) -> None:
        """Start child resources without enabling dispatch."""
        try:
            for engine, _, _ in self._components:
                engine.start()
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        """Revoke dispatch and release every child, including unstarted remote sessions."""
        self.pause()
        for engine, _, _ in self._components:
            try:
                engine.stop()
            except Exception:
                logger.exception("Could not stop a composite child")

    def pause(self) -> None:
        """Revoke dispatch and require a fresh reset on resumption."""
        self._active = False
        self._needs_reset = True
        self._sampled_at = None
        self._result_version = None
        self._waiting = False
        self._has_dispatched = False
        for engine in self._publishers:
            engine.pause()

    def resume(self) -> None:
        """Enable a healthy composite without clearing terminal faults."""
        if not self.failed:
            self._active = True
            if self._publishers:
                # reset() may have been called while paused. Activate workers only
                # after resetting them against the next captured observation.
                self._needs_reset = True

    def set_task(self, task: str) -> bool:
        """Accept only instructions every deployment can represent."""
        for engine in self._publishers:
            if error := engine.text_input_error(task, instruction=True):
                logger.warning("Composite instruction rejected: %s", error)
                return False
        return super().set_task(task)

    def reset(self) -> None:
        """Reset every child's policy and processors; terminal faults remain latched."""
        self._sampled_at = None
        self._result_version = None
        self._last_capture = None
        self._needs_reset = True
        if self.failed:
            return
        for engine, _, _ in self._components:
            engine.reset()
            if engine in self._publishers and self._active:
                engine.resume()
        self._waiting = False
        self._has_dispatched = False
        self._needs_reset = False

    def dispatch_allowed(self) -> bool:
        """Gate complete commands on task version, freshness and session health."""
        if self.failed or not self._active or self._shutdown.is_set() or self._waiting:
            return False
        if self._result_version is not None and self._result_version != self.task_version:
            self._result_version = None
            self._sampled_at = None
            self._needs_reset = True
            return False
        # A late command stays denied until the dispatcher's hold drops it.
        children_allowed = all(engine.dispatch_allowed() for engine in self._publishers)
        return not self._late() and children_allowed

    def acknowledge_hold(self) -> None:
        """End a faulted run, or drop an undispatched command, once the dispatcher has held."""
        for engine in self._publishers:
            engine.acknowledge_hold()
        if self._publishers and (self._result_version is not None or self._has_dispatched):
            self._needs_reset = True
            self._has_dispatched = False
        self._waiting = False
        if self.failed:
            self._shutdown.set()
        elif self._late():
            # The next capture is then more than max_age after this one, so get_action
            # resets the children before recomputing (e.g. after a slow first call).
            logger.warning("Dropped a composite command older than max_observation_age_s")
            self._sampled_at = None
            self._result_version = None

    def _late(self) -> bool:
        return self._sampled_at is not None and time.monotonic() - self._sampled_at > self._max_age

    def record_dispatch(self) -> None:
        """Complete this command and permit the next fresh capture."""
        super().record_dispatch()
        self._has_dispatched = True
        for engine in self._publishers:
            engine.record_dispatch()
        # The next tick must be allowed to acquire a fresh command, even after a
        # blocking recording save. get_action resets queued child work after a gap.
        self._sampled_at = None
        self._result_version = None

    def applied_action(self, applied: dict) -> dict[str, float] | None:
        """Return the driver-reported command in robot order, or latch a fault if it is incomplete."""
        try:
            action = {key: float(applied[key]) for key in self._order}
        except (KeyError, TypeError, ValueError):
            action = None
        if action is None or not all(math.isfinite(value) for value in action.values()):
            self._failure = "Robot send_action did not return every action channel as a finite value"
            return None
        return action

    def _prepare_capture(self, sampled_at: float) -> tuple[str, int]:
        with self._task_lock:
            task, version = self._task, self._task_version
            changed = self._task_changed
            self._task_changed = False
        gap = self._last_capture is not None and sampled_at - self._last_capture > self._max_age
        if self._needs_reset or changed or gap:
            self.reset()
        for engine, _, _ in self._components:
            engine.set_task(task)
            if engine.task != task:
                raise ValueError("A composite child rejected the shared instruction")
        self._last_capture = sampled_at
        return task, version

    def notify_observation(self, obs: dict) -> None:
        """Publish isolated captures to remote workers, including while waiting for actions."""
        if not self._publishers or not self._active or self.failed:
            return
        try:
            sampled_at = self._observation_time()
            if sampled_at is None or not math.isfinite(sampled_at):
                raise ValueError("Composite inference requires a timestamped robot observation")
            self._prepare_capture(sampled_at)
            assert self._observation_frame is not None
            frame = self._observation_frame(obs)
            for engine, view, _ in self._components:
                if publish := self._publishers.get(engine):
                    publish(view(frame), sampled_at)
        except Exception:
            self._failure = traceback.format_exc()

    def get_action(self, obs_frame: dict | None) -> torch.Tensor | None:
        """Merge one endpoint per child; never cache an incomplete combined command."""
        if obs_frame is None or not self.dispatch_allowed():
            return None
        try:
            sampled_at = self._observation_time()
            if sampled_at is None or not math.isfinite(sampled_at):
                raise ValueError("Composite inference requires a timestamped robot observation")
            task, version = self._prepare_capture(sampled_at)
            self._sampled_at = sampled_at
            self._result_version = version
            command: dict[str, torch.Tensor] = {}
            started = time.monotonic()
            # Remote endpoints are pulled first, so local queues do not advance while
            # a remote child is still starting or waiting for its next prediction.
            ordered = sorted(self._components, key=lambda item: item[0] not in self._publishers)
            for engine, view, keys in ordered:
                if not self.dispatch_allowed():
                    return None
                result = engine.get_action(view(obs_frame))
                if result is None:
                    if engine in self._publishers and not engine.failed:
                        self._waiting = True
                        # If no endpoint was consumed, preserve pending remote work.
                        if not command:
                            self._sampled_at = self._result_version = None
                        return None
                    raise ValueError("A composite child produced no action")
                action = transition_to_policy_action(policy_output_to_transition(result))
                if action.shape != (len(keys),) or not torch.isfinite(action).all():
                    raise ValueError("A composite child produced an invalid action shape or non-finite value")
                command.update(zip(keys, action.detach().cpu().clone(), strict=True))
            if not self.dispatch_allowed():
                return None
            self._set_dispatched_task(task)
            completed = time.monotonic()
            self.latency.record(completed - started, completed)
            return torch.stack([command[key] for key in self._order])
        except Exception:
            self._failure = traceback.format_exc()
            return None
