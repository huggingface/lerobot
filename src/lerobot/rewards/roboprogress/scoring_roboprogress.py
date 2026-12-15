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

"""RoboProgress scorer for the shared offline frame-scoring workflow."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray

from lerobot.processor import PolicyProcessorPipeline

from ..scoring import FrameSignals, SignalDescriptor, interpolate_progress, scoring_options
from .configuration_roboprogress import (
    ROBOPROGRESS_PROGRESS_SIGNAL,
    ROBOPROGRESS_SIGNAL_DESCRIPTORS,
    ROBOPROGRESS_SUBTASK_SIGNAL,
    ROBOPROGRESS_SUCCESS_PROBABILITY_SIGNAL,
)
from .modeling_roboprogress import RoboProgressRewardModel
from .processor_roboprogress import make_roboprogress_pre_post_processors

if TYPE_CHECKING:
    from lerobot.datasets import LeRobotDataset


def _sample_prefix_indices(frame_index: int, num_subsampled_frames: int) -> NDArray[np.int64]:
    """Sample ``num_subsampled_frames`` indices over ``[0, frame_index]``, matching RoboProgress's protocol.

    When the prefix is shorter than ``num_subsampled_frames``, all prefix frames are kept and the
    target frame is repeated to pad up to ``num_subsampled_frames``.
    """
    prefix_len = frame_index + 1
    if prefix_len <= num_subsampled_frames:
        indices = list(range(prefix_len)) + [frame_index] * (num_subsampled_frames - prefix_len)
        return np.asarray(indices, dtype=np.int64)

    sampled = np.rint(np.linspace(0, frame_index, num_subsampled_frames)).astype(np.int64)
    sampled[0] = 0
    sampled[-1] = frame_index
    for k in range(1, len(sampled)):
        sampled[k] = min(max(sampled[k], sampled[k - 1]), frame_index)
    return sampled


def _select_target_frames(num_frames: int, stride: int) -> NDArray[np.int64]:
    """Return frame indices to score (always including the final frame)."""
    if stride <= 1 or num_frames <= 1:
        return np.arange(num_frames, dtype=np.int64)
    targets = list(range(0, num_frames, stride))
    if targets[-1] != num_frames - 1:
        targets.append(num_frames - 1)
    return np.asarray(targets, dtype=np.int64)


def _nearest_fill(
    computed_indices: NDArray[np.int64],
    computed_values: NDArray[np.int64],
    all_indices: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Fill categorical frame predictions onto ``all_indices`` using nearest scored frame."""
    pos = np.searchsorted(computed_indices, all_indices)
    right = np.clip(pos, 0, len(computed_indices) - 1)
    left = np.clip(pos - 1, 0, len(computed_indices) - 1)
    choose_right = np.abs(computed_indices[right] - all_indices) < np.abs(
        all_indices - computed_indices[left]
    )
    nearest = np.where(choose_right, right, left)
    return computed_values[nearest].astype(np.int64)


class RoboProgressFrameScorer:
    """Score each frame with RoboProgress's prediction for the prefix ending at it."""

    name = "roboprogress"

    def __init__(
        self,
        model: RoboProgressRewardModel,
        preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
        *,
        batch_size: int = 8,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.model = model
        self.preprocessor = preprocessor
        self.batch_size = batch_size

    @property
    def descriptors(self) -> dict[str, SignalDescriptor]:
        """Describe the per-frame progress, success, and subtask signals."""
        return ROBOPROGRESS_SIGNAL_DESCRIPTORS

    @property
    def provenance(self) -> dict[str, Any]:
        """Describe the checkpoint and the settings that change the signals."""
        config = self.model.config
        return {
            "model": {
                "type": config.type,
                "id": config.pretrained_path,
                "revision": config.pretrained_revision,
            },
            "scorer": {
                "version": 1,
                "options": scoring_options(config),
            },
        }

    def score_episode(self, dataset: LeRobotDataset, episode_index: int) -> FrameSignals:
        config = self.model.config
        episode = dataset.meta.episodes[episode_index]
        episode_start = int(episode["dataset_from_index"])
        episode_end = int(episode["dataset_to_index"])
        num_frames = episode_end - episode_start

        mapping = dataset.absolute_to_relative_idx
        positions = [
            index if mapping is None else mapping[index] for index in range(episode_start, episode_end)
        ]
        task = dataset[positions[0]].get(config.task_key)
        episode_frames = torch.stack([dataset[position][config.image_key] for position in positions])

        target_frames = _select_target_frames(num_frames, config.stride)
        subsample_indices = [
            _sample_prefix_indices(int(frame_idx), config.num_subsampled_frames)
            for frame_idx in target_frames
        ]

        scored_progress: NDArray[np.float32] = np.empty(len(target_frames), dtype=np.float32)
        scored_success: NDArray[np.float32] = np.empty(len(target_frames), dtype=np.float32)
        scored_subtask: NDArray[np.int64] = np.empty(len(target_frames), dtype=np.int64)

        self.model.eval()
        with torch.inference_mode():
            for start in range(0, len(target_frames), self.batch_size):
                end = min(start + self.batch_size, len(target_frames))
                prefixes = torch.stack([episode_frames[subsample_indices[i]] for i in range(start, end)])
                encoded = self.preprocessor({config.image_key: prefixes, config.task_key: task})
                prediction = self.model.predict_progress(encoded)
                scored_progress[start:end] = prediction.progress[:, -1].cpu().numpy()
                scored_success[start:end] = prediction.success_probability[:, -1].cpu().numpy()
                scored_subtask[start:end] = prediction.subtask_indices[:, -1].cpu().numpy()

        all_indices: NDArray[np.int64] = np.arange(num_frames, dtype=np.int64)
        if len(target_frames) == num_frames:
            progress = scored_progress
            success_probability = scored_success
            subtask = scored_subtask
        else:
            progress = interpolate_progress(target_frames, scored_progress, all_indices)
            success_probability = interpolate_progress(target_frames, scored_success, all_indices)
            subtask = _nearest_fill(target_frames, scored_subtask, all_indices)

        return FrameSignals(
            frame_indices=all_indices,
            signals={
                ROBOPROGRESS_PROGRESS_SIGNAL: progress,
                ROBOPROGRESS_SUCCESS_PROBABILITY_SIGNAL: success_probability,
                ROBOPROGRESS_SUBTASK_SIGNAL: subtask,
            },
        )


def make_roboprogress_frame_scorer(
    model: RoboProgressRewardModel, *, batch_size: int = 8
) -> RoboProgressFrameScorer:
    """Construct the standard RoboProgress offline frame scorer."""
    preprocessor, _ = make_roboprogress_pre_post_processors(replace(model.config, max_frames=None))
    return RoboProgressFrameScorer(model, preprocessor, batch_size=batch_size)
