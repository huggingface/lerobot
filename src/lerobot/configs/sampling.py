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
"""What a training sample holds, declared by each policy (``PreTrainedConfig.training_sampler``).

A sampler only decides what one sample reads and how many samples each episode gives. Datasets
own the rest (shuffling, data-parallel sharding, resume, decoding), so every sampler works with
every dataset reader.

Samplers read the dataset's episode metadata, ``meta.episodes``: row ``i`` describes episode ``i``
(``episode_index``, ``length``, ``tasks``, ...).
"""

import abc
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

from .types import FeatureType, FrameOffsets

if TYPE_CHECKING:
    import datasets


class SampleKey(NamedTuple):
    """One training sample: sample ``sample_index`` of episode ``episode_index``, in ``epoch``."""

    episode_index: int
    sample_index: int
    epoch: int = 0


@dataclass(frozen=True)
class Sample:
    """The frames a sample reads: ``offsets`` around frame ``anchor`` of its episode.

    ``anchor`` is episode-local and can lie outside the episode. As for any window, the positions
    outside the episode repeat its first or last frame and are flagged in ``pad.time.{key}``; an
    undeclared feature is read at the anchor, clamped to the episode.
    """

    anchor: int
    offsets: FrameOffsets


class TrainingSampler(abc.ABC):
    """What one training sample holds and how many samples each episode gives per epoch.

    Both methods get ``episodes``, the dataset's episode metadata (``meta.episodes``, row ``i`` for
    episode ``i``), and are only called for the episodes the dataset trains on. Read an episode's
    values from its row (``episodes[episode_index]["length"]``): indexing a column
    (``episodes["length"][i]``) reads the whole column. Implementations read metadata only (no
    I/O, no global random state) and must be picklable: the same key gives the same sample in
    every process.
    """

    @abc.abstractmethod
    def count(self, episodes: "datasets.Dataset", episode_index: int) -> int:
        """How many samples episode ``episode_index`` gives per epoch; 0 skips it."""

    @abc.abstractmethod
    def sample(self, episodes: "datasets.Dataset", key: SampleKey) -> Sample:
        """The frames sample ``key`` reads."""


@dataclass(frozen=True)
class FrameSampler(TrainingSampler):
    """One sample per eligible anchor frame. Each sample can contain several frames.

    Attributes:
        offsets: The windows around each frame.
        drop_n_first_frames: Frames at the start of each episode that never anchor a sample.
        drop_n_last_frames: Frames at the end of each episode that never anchor a sample.
    """

    offsets: FrameOffsets = field(default_factory=FrameOffsets)
    drop_n_first_frames: int = 0
    drop_n_last_frames: int = 0

    def __post_init__(self) -> None:
        if any(
            not isinstance(n, int) or isinstance(n, bool)
            for n in (self.drop_n_first_frames, self.drop_n_last_frames)
        ):
            raise TypeError("Dropped frame counts must be integers.")
        if self.drop_n_first_frames < 0 or self.drop_n_last_frames < 0:
            raise ValueError(
                f"Dropped frames must be >= 0, got {self.drop_n_first_frames} and {self.drop_n_last_frames}."
            )

    def count(self, episodes: "datasets.Dataset", episode_index: int) -> int:
        return max(0, episodes[episode_index]["length"] - self.drop_n_first_frames - self.drop_n_last_frames)

    def sample(self, episodes: "datasets.Dataset", key: SampleKey) -> Sample:
        return Sample(self.drop_n_first_frames + key.sample_index, self.offsets)


@dataclass(frozen=True)
class EpisodeSampler(TrainingSampler):
    """One sample per start: every ``stride``-th frame from the start to the end of the episode.

    Samples of different episodes have different lengths; the collate pads them to the longest
    of the batch and flags the padding in ``pad.time.{key}``.

    Attributes:
        observation_strides: Stride per observation feature type or key, as in
            :class:`~lerobot.configs.types.FrameOffsets`; undeclared observations are read at the start.
        action_stride: Stride of ``action``, or ``None`` to read it at the start only.
        reward_stride: Stride of the reward, or ``None`` to read it at the start only.
        starts: Episode frames samples start from, one sample each. A start before frame 0 (e.g.
            ``range(-31, 1)``) shifts every position of the sample: the positions before the episode
            repeat its first frame and are flagged as padding.
    """

    observation_strides: Mapping[FeatureType, int] | Mapping[str, int] = field(default_factory=dict)
    action_stride: int | None = None
    reward_stride: int | None = None
    starts: Sequence[int] = (0,)

    def __post_init__(self) -> None:
        strides = [*self.observation_strides.values(), self.action_stride, self.reward_stride]
        if any(s is not None and (type(s) is not int or s <= 0) for s in strides):
            raise ValueError(f"Strides must be positive integers, got {strides}.")
        object.__setattr__(self, "starts", tuple(self.starts))
        if not self.starts or any(type(s) is not int for s in self.starts):
            raise ValueError(f"starts must be a nonempty sequence of integers, got {self.starts}.")

    def count(self, episodes: "datasets.Dataset", episode_index: int) -> int:
        return len(self._starts(episodes[episode_index]["length"]))

    def sample(self, episodes: "datasets.Dataset", key: SampleKey) -> Sample:
        length = episodes[key.episode_index]["length"]
        start = self._starts(length)[key.sample_index]
        span = length - start
        observation = {kind: range(0, span, stride) for kind, stride in self.observation_strides.items()}
        action = range(0, span, self.action_stride) if self.action_stride is not None else None
        reward = range(0, span, self.reward_stride) if self.reward_stride is not None else None
        return Sample(start, FrameOffsets(observation=observation, action=action, reward=reward))

    def _starts(self, length: int) -> tuple[int, ...]:
        """The starts that leave at least one frame of an episode of ``length`` frames."""
        return tuple(start for start in self.starts if start < length)
