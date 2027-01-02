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

"""Canonical, transport-independent contracts for asynchronous inference.

Feature order is explicit. RGB observations use HWC uint8; arbitrary tensors are
never implicitly treated as images. Action values are canonical processor outputs,
before robot-side processing. Client monotonic capture times are opaque on a server.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

import numpy as np
import torch

from lerobot.lerobot_types import PolicyPrediction
from lerobot.policies import ChunkPolicySpec as ChunkPolicySpec, ExecutionMode as ExecutionMode
from lerobot.utils.constants import OBS_ACTION
from lerobot.utils.feature_spec import FeatureSpec as FeatureSpec

DEFAULT_MAX_TEXT_INPUT_CHARS = 4096
DEFAULT_MAX_TEXT_OUTPUT_CHARS = 8192


class QueryKind(Enum):
    """What the policy's text head is being asked for."""

    VQA = "vqa"
    """A free-form question about the current scene; the reply goes to the operator."""

    NEXT_SUBTASK = "next_subtask"
    """A high-level goal; the reply is the next subtask and is fed to ``set_task``."""


@dataclass(frozen=True)
class PolicyCapabilities:
    """Immutable serving contract advertised before session admission."""

    modes: tuple[ExecutionMode, ...]
    prediction_steps: int
    execution_steps: int
    action_interval: float
    features: tuple[FeatureSpec, ...]
    action_feature: FeatureSpec
    language: bool = False
    training_max_delay: int = 0
    rtc_horizon: int = 0
    retains_session_state: bool = True
    action_representation: str = "canonical"
    model_action_dim: int | None = None
    complete_execution: bool = False
    # Offsets before the current frame of each windowed input (see ``policy_history``).
    history: Mapping[str, tuple[int, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate lengths, interval, feature identity and the declared history."""
        if not math.isfinite(self.action_interval) or self.action_interval <= 0:
            raise ValueError("Policy action interval must be finite and positive.")
        if not self.modes or not 0 < self.execution_steps <= self.prediction_steps:
            raise ValueError("A valid mode and execution length are required.")
        if len({feature.name for feature in self.features}) != len(self.features):
            raise ValueError("Duplicate observation feature names.")
        names = {feature.name for feature in self.features}
        if missing := set(self.history) - {OBS_ACTION} - names:
            raise ValueError(f"History features are not served observations: {sorted(missing)}.")
        if self.complete_execution and (
            self.modes != (ExecutionMode.CHUNK,) or self.execution_steps != self.prediction_steps
        ):
            raise ValueError("Complete execution runs whole plain chunks.")
        if self.model_action_dim is not None and (
            type(self.model_action_dim) is not int or self.model_action_dim <= 0
        ):
            raise ValueError("Model action dimension must be a positive integer.")


@dataclass(frozen=True)
class ObservationSnapshot:
    """Owned immutable current observations with original capture provenance."""

    features: Mapping[str, np.ndarray]
    capture_time: float
    task: str
    task_version: int = 0
    observation_id: str = ""
    action_cursor: int | None = None
    execution_generation: int | None = None
    # Sampled from immutable recorded captures; never mutated after sampling.
    history: Mapping[str, tuple[Any, ...]] | None = None

    def __post_init__(self) -> None:
        """Copy camera buffers so asynchronous encoding sees a stable frame."""
        if not math.isfinite(self.capture_time):
            raise ValueError("Observation capture time must be finite.")
        for anchor in (self.action_cursor, self.execution_generation):
            if anchor is not None and (type(anchor) is not int or anchor < 0):
                raise ValueError("Observation action anchors must be nonnegative integers.")
        # Cameras commonly recycle their arrays. Own exactly one bounded request
        # snapshot; copies remain read-only until the runner creates its batch.
        owned: dict[str, np.ndarray] = {}
        for name, value in self.features.items():
            array = np.array(value, copy=True, order="C")
            array.setflags(write=False)
            owned[name] = array
        object.__setattr__(self, "features", MappingProxyType(owned))


@dataclass(frozen=True)
class ActionProvenance:
    """Incoming source identity, with the oldest contributing capture time after blending."""

    capture_time: float
    task: str
    task_version: int = 0
    observation_id: str = ""
    request_id: str = ""
    generation: int = 0
    session_id: str = ""
    server_instance_id: str = ""
    artifact_identity: str = ""


@dataclass(frozen=True)
class ActionChunk:
    """A runner result in canonical coordinates plus optional RTC model values."""

    model_actions: torch.Tensor | None
    canonical_actions: torch.Tensor
    provenance: ActionProvenance
    execution_steps: int
    server_durations: dict[str, float] = field(default_factory=dict)
    prediction: PolicyPrediction | None = None
