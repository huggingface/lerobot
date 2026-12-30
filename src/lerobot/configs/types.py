# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
# Note: We subclass str so that serialization is straightforward
# https://stackoverflow.com/questions/24481852/serialising-an-enum-member-to-json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

from lerobot.utils.constants import ACTION, OBS_ACTION, OBS_PREFIX, REWARD


class FeatureType(str, Enum):
    STATE = "STATE"
    VISUAL = "VISUAL"
    ENV = "ENV"
    ACTION = "ACTION"
    REWARD = "REWARD"
    LANGUAGE = "LANGUAGE"


class PipelineFeatureType(str, Enum):
    ACTION = "ACTION"
    OBSERVATION = "OBSERVATION"


class NormalizationMode(str, Enum):
    MIN_MAX = "MIN_MAX"
    MEAN_STD = "MEAN_STD"
    IDENTITY = "IDENTITY"
    QUANTILES = "QUANTILES"
    QUANTILE10 = "QUANTILE10"


@dataclass(frozen=True)
class FrameOffsets:
    """Frame indices relative to the training anchor or current inference tick.

    A declared feature arrives as ``[B, T, ...]`` with ``pad.time.{key}`` (true where the
    frame falls outside the episode); an undeclared observation arrives as the current
    frame alone, without a time axis. Offsets are in dataset frames: one frame per action
    interval at inference. For example, at frame 10, ``(-10, -5, 0)`` reads frames 0, 5 and 10.
    A singleton ``(0,)`` keeps the time axis. Offsets may repeat during training.

    Attributes:
        observation: Offsets per observation feature type: ``VISUAL`` (every camera),
            ``STATE`` (``observation.state`` and other vector observations), ``ENV``
            (``observation.environment_state``) and ``ACTION`` (``observation.action``, the
            commands executed at those frames, read from the dataset's ``action`` column).
            An observation key (``"observation.images.top"``) declares that feature alone and
            overrides the offsets of its type, e.g. a history for one camera only.
        action: Offsets of ``action``: the targets a policy is trained to predict.
        reward: Offsets of the reward.
    """

    observation: Mapping[FeatureType, Sequence[int]] | Mapping[str, Sequence[int]] = field(
        default_factory=dict
    )
    action: Sequence[int] | None = None
    reward: Sequence[int] | None = None

    def __post_init__(self) -> None:
        """Store offsets as tuples of integers."""
        allowed = {FeatureType.VISUAL, FeatureType.STATE, FeatureType.ENV, FeatureType.ACTION}
        for key in self.observation:
            if isinstance(key, FeatureType):
                if key not in allowed:
                    raise ValueError(f"Observation offsets cannot declare {key}.")
            elif not isinstance(key, str) or not key.startswith(OBS_PREFIX) or key == OBS_ACTION:
                raise ValueError(
                    f"Observation offsets take feature types or observation keys, got {key!r} "
                    "(past commands are FeatureType.ACTION)."
                )
        object.__setattr__(
            self,
            "observation",
            MappingProxyType({kind: _offsets(kind, offsets) for kind, offsets in self.observation.items()}),
        )
        for name in ("action", "reward"):
            if (offsets := getattr(self, name)) is not None:
                object.__setattr__(self, name, _offsets(name, offsets))

    def __reduce__(self) -> tuple[type, tuple]:
        # Rebuild the read-only mapping when a DataLoader spawns workers.
        return type(self), (dict(self.observation), self.action, self.reward)

    def of(self, key: str, feature_type: FeatureType | None = None) -> tuple[int, ...] | None:
        """The offsets of feature ``key`` (of type ``feature_type``), or ``None`` when undeclared."""
        if key == ACTION:
            return self.action  # type: ignore[return-value]
        if key == REWARD:
            return self.reward  # type: ignore[return-value]
        observation: Mapping[Any, tuple[int, ...]] = self.observation  # type: ignore[assignment]
        if key == OBS_ACTION:
            return observation.get(FeatureType.ACTION)
        if key in observation:
            return observation[key]
        if key.startswith(OBS_PREFIX) and feature_type is not None:
            return observation.get(feature_type)
        return None

    def windows(self, features: Mapping[str, FeatureType | None]) -> dict[str, tuple[int, ...]]:
        """The offsets of every declared feature of ``features`` (key -> type), and of ``observation.action``.

        Raises:
            ValueError: If a window declared for one key has no feature, which would drop it silently.
        """
        named = [key for key in self.observation if not isinstance(key, FeatureType)]
        if missing := sorted(key for key in named if key not in features):
            raise ValueError(
                f"The offsets declare frames of {missing}, which no feature maps to. Features: {sorted(features)}; "
                "rename them with `--rename_map`."
            )
        windows = {
            key: offsets for key, kind in features.items() if (offsets := self.of(key, kind)) is not None
        }
        if (offsets := self.of(OBS_ACTION)) is not None:
            windows[OBS_ACTION] = offsets
        return windows


REMOVED_DELTA_PROPERTIES = (
    "observation_delta_indices",
    "image_observation_delta_indices",
    "state_observation_delta_indices",
    "action_delta_indices",
    "reward_delta_indices",
)


def reject_removed_delta_properties(cls: type, *, policy: bool) -> None:
    """Fail at class definition for configs still declaring the removed ``*_delta_indices``."""
    if removed := [name for name in REMOVED_DELTA_PROPERTIES if name in vars(cls)]:
        message = (
            f"{cls.__name__} defines removed properties: {', '.join(removed)}. "
            "Declare training samples with `training_sampler` (lerobot.configs.sampling)."
        )
        if policy:
            message += (
                " Declare policy inputs with `inference_frame_offsets` (lerobot.configs.types.FrameOffsets)."
            )
        raise TypeError(message)


def _offsets(name: object, offsets: Sequence[int]) -> tuple[int, ...]:
    values = tuple(offsets)
    if not values or any(type(v) is not int for v in values):
        raise ValueError(f"FrameOffsets of {name} must be a nonempty sequence of integers; got {values}.")
    return values


@dataclass
class PolicyFeature:
    type: FeatureType
    shape: tuple[int, ...]


class RTCAttentionSchedule(str, Enum):
    ZEROS = "ZEROS"
    ONES = "ONES"
    LINEAR = "LINEAR"
    EXP = "EXP"


class StreamingSamplingStrategy(str, Enum):
    """How the episode pool picks the next anchor among resident episodes."""

    # Pick an episode proportionally to its remaining anchors.
    REMAINING = "remaining"
    # Shuffle resident episodes each round and draw one anchor from each.
    ROUND_ROBIN = "round_robin"
