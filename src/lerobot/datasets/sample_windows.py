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
"""A training sampler bound to one dataset: the rows every sample reads, by dataset key.

Every dataset reader (map-style, streaming, Lance) builds its samples from :class:`SampleWindows`,
so a policy's :class:`~lerobot.configs.sampling.TrainingSampler` reads the same frames everywhere.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import numpy as np
import torch

from lerobot.configs import FeatureType, FrameOffsets, SampleKey, TrainingSampler
from lerobot.processor import rename_keys
from lerobot.utils.constants import ACTION, OBS_ACTION, OBS_ENV_STATE, OBS_IMAGE, OBS_STR, PAD_TIME

from .dataset_metadata import LeRobotDatasetMetadata
from .feature_utils import check_delta_timestamps, get_delta_indices
from .utils import delta_window

logger = logging.getLogger(__name__)


def episode_bounds(meta: LeRobotDatasetMetadata) -> tuple[np.ndarray, np.ndarray]:
    """The first dataset row and the number of frames of every episode of ``meta``."""
    if meta.episodes is None:  # metadata of a dataset without episodes yet
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    bounds = meta.episodes.select_columns(["dataset_from_index", "dataset_to_index"]).with_format(None)[:]
    starts = np.asarray(bounds["dataset_from_index"], dtype=np.int64)
    return starts, np.asarray(bounds["dataset_to_index"], dtype=np.int64) - starts


def _observation_type(policy_key: str, feature: Mapping) -> FeatureType | None:
    """The type a dataset feature has as the policy's observation ``policy_key``."""
    if feature.get("dtype") in ("image", "video") or policy_key.startswith(OBS_IMAGE):
        return FeatureType.VISUAL
    if policy_key == OBS_ENV_STATE:
        return FeatureType.ENV
    if policy_key.startswith(OBS_STR + "."):
        return FeatureType.STATE
    return None


class SampleWindows:
    """The samples of a dataset: how many each episode gives and the rows each one reads.

    Built from a policy's training ``sampler`` (offsets by feature type or policy key, resolved
    through ``rename_map``) or from ``delta_timestamps`` (seconds by dataset key, one sample per
    frame). Without either, every frame is one sample without windows.
    """

    def __init__(
        self,
        meta: LeRobotDatasetMetadata,
        episodes: Sequence[int] | None,
        *,
        sampler: TrainingSampler | None = None,
        rename_map: Mapping[str, str] | None = None,
        delta_timestamps: dict[str, list[float]] | None = None,
        tolerance_s: float = 1e-4,
    ):
        if sampler is not None and delta_timestamps is not None:
            raise ValueError("Pass either a training sampler or delta_timestamps, not both.")
        self.starts, self.lengths = episode_bounds(meta)
        self.indices = (
            np.arange(len(self.lengths))
            if episodes is None
            else np.unique(np.asarray(episodes, dtype=np.int64))
        )
        self.sampler = sampler
        # The episode metadata samplers read (row ``i`` for episode ``i``).
        self._episodes = meta.episodes
        # Without a sampler: the windows of ``delta_timestamps``, the same around every frame.
        self._fixed: dict[str, tuple[int, ...]] = {}
        if delta_timestamps:
            check_delta_timestamps(delta_timestamps, meta.fps, tolerance_s)
            indices = get_delta_indices(delta_timestamps, meta.fps)
            self._fixed = {key: tuple(offsets) for key, offsets in indices.items()}
        self._columns = rename_keys({key: key for key in meta.features}, dict(rename_map or {}))
        self._types = {
            key: _observation_type(key, meta.features[column]) for key, column in self._columns.items()
        }
        self._cached: tuple[FrameOffsets, dict[str, tuple[int, ...]]] | None = None

        if sampler is None:  # one sample per frame
            self.counts = self.lengths[self.indices]
        else:
            counts = [sampler.count(self._episodes, int(episode_index)) for episode_index in self.indices]
            self.counts = np.asarray(counts, dtype=np.int64)
        self._ends = np.cumsum(self.counts)
        if not len(self) and len(self.indices):
            raise ValueError(f"{type(sampler).__name__} takes no sample from any selected episode.")
        if skipped := int((self.counts == 0).sum()):
            logger.warning(
                "%d of %d episodes give no sample to %s (too short?)",
                skipped,
                len(self.counts),
                type(sampler).__name__,
            )
        if len(self):
            # Resolve one sample now, so a window the dataset cannot supply fails here and not in a worker.
            self.windows(self.key_at(0))

    def column_of(self, key: str) -> str:
        """Read past commands and action targets from the same physical column."""
        return self._columns[ACTION] if key == OBS_ACTION else key

    def video_frames(self, key: str, frames: torch.Tensor, item: Mapping) -> torch.Tensor:
        """Keep a declared time axis even when a decoder returns one frame."""
        if self.sampler is not None and f"pad.time.{key}" in item and frames.ndim == 3:
            return frames.unsqueeze(0)
        return frames

    def __len__(self) -> int:
        return int(self._ends[-1]) if len(self._ends) else 0

    @property
    def sample_counts(self) -> dict[int, int]:
        """Samples per dataset episode, for the episodes that give any."""
        return {int(ep): int(n) for ep, n in zip(self.indices, self.counts, strict=True) if n}

    def key_at(self, position: int, epoch: int = 0) -> SampleKey:
        """The ``position``-th sample, episodes in ascending order (negative counts from the end)."""
        total = len(self)
        if position < 0:
            position += total
        if not 0 <= position < total:
            raise IndexError(f"Sample {position} is out of range for a dataset of {total} samples.")
        slot = int(np.searchsorted(self._ends, position, side="right"))
        first = int(self._ends[slot - 1]) if slot else 0
        return SampleKey(int(self.indices[slot]), position - first, epoch)

    def windows(self, key: SampleKey) -> tuple[int, dict[str, tuple[int, ...]]]:
        """The anchor of sample ``key`` in its episode, and its offsets by dataset key."""
        if self.sampler is None:  # one sample per frame
            return key.sample_index, self._fixed
        sample = self.sampler.sample(self._episodes, key)
        # Read the cache once: streaming decode threads share it.
        cached = self._cached
        if cached is None or cached[0] is not sample.offsets:
            cached = (sample.offsets, _resolve_windows(sample.offsets, self._columns, self._types))
            self._cached = cached
        return sample.anchor, cached[1]

    def rows(
        self, key: SampleKey, start: int | None = None
    ) -> tuple[int, dict[str, list[int]], dict[str, torch.Tensor]]:
        """The rows sample ``key`` reads, counted from row ``start`` of its episode.

        ``start`` defaults to the episode's first dataset row (absolute rows); streaming passes 0
        (rows within the episode). Returns the row of the sample's own values (its anchor, clamped
        to the episode), the rows of every window and their ``pad.time.{key}`` masks.
        """
        if start is None:
            start = int(self.starts[key.episode_index])
        end = start + int(self.lengths[key.episode_index])
        anchor, windows = self.windows(key)
        rows: dict[str, list[int]] = {}
        padding: dict[str, torch.Tensor] = {}
        for name, offsets in windows.items():
            rows[name], padding[f"{PAD_TIME}.{name}"] = delta_window(start + anchor, offsets, start, end)
        return min(max(start + anchor, start), end - 1), rows, padding


def resolve_windows(
    frame_offsets: FrameOffsets, features: Mapping[str, Mapping], rename_map: Mapping[str, str] | None = None
) -> dict[str, tuple[int, ...]]:
    """The offsets of ``frame_offsets`` by dataset key (see :class:`~lerobot.configs.types.FrameOffsets`).

    ``features`` are the dataset's, named by dataset key; ``rename_map`` renames them to the
    policy keys ``frame_offsets`` uses. ``observation.action`` reads the ``action`` column.
    """
    columns = rename_keys({key: key for key in features}, dict(rename_map or {}))
    types = {key: _observation_type(key, features[column]) for key, column in columns.items()}
    return _resolve_windows(frame_offsets, columns, types)


def _resolve_windows(
    frame_offsets: FrameOffsets, dataset_keys: dict[str, str], types: dict[str, FeatureType | None]
) -> dict[str, tuple[int, ...]]:
    windows = frame_offsets.windows(types)
    if OBS_ACTION in windows and ACTION not in dataset_keys:
        raise ValueError("The training sampler reads observation.action but the dataset has no action.")
    # A camera history that no dataset key can supply would train on single frames silently.
    if len(frame_offsets.observation.get(FeatureType.VISUAL, ())) > 1 and not any(
        key in windows and kind is FeatureType.VISUAL for key, kind in types.items()
    ):
        raise ValueError(
            "The training sampler requests several frames per camera, but no dataset feature maps to an image "
            f"key. Dataset features: {sorted(dataset_keys.values())}. Map raw cameras to observation keys "
            'with `--rename_map=\'{"image":"observation.images.front"}\'`.'
        )
    return {dataset_keys.get(key, key): offsets for key, offsets in windows.items()}
