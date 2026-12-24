#!/usr/bin/env python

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
"""Where the pipeline reads frames from and writes annotations to.

The pipeline only talks to :class:`AnnotationStorage`; :func:`make_annotation_storage` is the one place that
picks an implementation from the dataset's storage format.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

import torch

from lerobot.datasets import LANCE_STORAGE_FORMAT, decode_video_frames, load_info

from .reader import EpisodeRecord, iter_episodes
from .writer import LanguageColumnsWriter

if TYPE_CHECKING:
    from lerobot.datasets import LeRobotDatasetMetadata


class AnnotationStorage(ABC):
    """What the pipeline needs from the storage format of a dataset."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @abstractmethod
    def iter_episodes(self, only_episodes: tuple[int, ...] | None = None) -> Iterator[EpisodeRecord]:
        """Yield the episodes in ascending ``episode_index`` order."""

    @abstractmethod
    def write(
        self, writer: LanguageColumnsWriter, records: Sequence[EpisodeRecord], staging_dir: Path
    ) -> list[Path]:
        """Write the staged annotations of ``records`` and return the paths written."""

    @abstractmethod
    def open_video(
        self, meta: LeRobotDatasetMetadata, episode_index: int, camera_key: str
    ) -> Path | BinaryIO:
        """Return the video that holds the episode."""

    @abstractmethod
    def decode_frames(
        self,
        meta: LeRobotDatasetMetadata,
        episode_index: int,
        camera_key: str,
        timestamps: list[float],
        tolerance_s: float,
        backend: str | None,
    ) -> torch.Tensor:
        """Decode the frames at ``timestamps`` of the episode's video as ``(N, C, H, W)`` uint8."""

    def info_updated(self) -> None:  # noqa: B027  (optional hook)
        """Called after ``meta/info.json`` was updated, for formats that keep another copy of it."""


class ParquetAnnotationStorage(AnnotationStorage):
    """The default format: ``data/**/*.parquet`` and mp4 files."""

    def iter_episodes(self, only_episodes: tuple[int, ...] | None = None) -> Iterator[EpisodeRecord]:
        return iter_episodes(self.root, only_episodes=only_episodes)

    def write(
        self, writer: LanguageColumnsWriter, records: Sequence[EpisodeRecord], staging_dir: Path
    ) -> list[Path]:
        return writer.write_all(records, staging_dir, self.root)

    def open_video(self, meta: LeRobotDatasetMetadata, episode_index: int, camera_key: str) -> Path:
        return self.root / meta.get_video_file_path(episode_index, camera_key)

    def decode_frames(
        self,
        meta: LeRobotDatasetMetadata,
        episode_index: int,
        camera_key: str,
        timestamps: list[float],
        tolerance_s: float,
        backend: str | None,
    ) -> torch.Tensor:
        video = self.open_video(meta, episode_index, camera_key)
        return decode_video_frames(video, timestamps, tolerance_s, backend=backend, return_uint8=True)


def make_annotation_storage(root: Path) -> AnnotationStorage:
    """Return the storage of the dataset under ``root``."""
    if (root / "frames.lance").exists() and load_info(root).storage_format == LANCE_STORAGE_FORMAT:
        from .lance_storage import LanceAnnotationStorage  # noqa: PLC0415  (loads lancedb)

        return LanceAnnotationStorage(root)
    return ParquetAnnotationStorage(root)
