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
"""Annotation storage of datasets stored as Lance tables. Imported by ``make_annotation_storage`` when needed."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np
import torch

from lerobot.datasets import decode_video_frames_pyav
from lerobot.datasets.lance_annotations import (
    EpisodeRows,
    open_video_blob,
    read_frame_index,
    replace_language_columns,
    sync_meta_file,
)

from .reader import EpisodeRecord, _load_tasks_lookup
from .storage import AnnotationStorage
from .writer import LanguageColumnsWriter

if TYPE_CHECKING:
    from lerobot.datasets import LeRobotDatasetMetadata


class LanceAnnotationStorage(AnnotationStorage):
    """Frames in ``frames.lance``, videos in ``videos.lance``, and a copy of ``meta/`` in ``meta.lance``.

    Writing replaces only the two language columns, and episodes without a record keep their annotations.
    """

    def iter_episodes(self, only_episodes: tuple[int, ...] | None = None) -> Iterator[EpisodeRecord]:
        tasks = _load_tasks_lookup(self.root)
        only_set = set(only_episodes) if only_episodes is not None else None
        index = read_frame_index(self.root)
        for i, episode in enumerate(index.episodes.tolist()):
            if only_set is None or episode in only_set:
                start, stop = index.starts[i : i + 2].tolist()
                yield EpisodeRecord(
                    episode_index=episode,
                    episode_task=tasks.get(int(index.tasks[i]), ""),
                    frame_timestamps=_ArrayView(index.timestamps[start:stop]),
                    frame_indices=_ArrayView(index.frame_indices[start:stop]),
                    data_path=self.root / "frames.lance",
                    row_offset=start,
                    row_count=stop - start,
                )

    def write(
        self, writer: LanguageColumnsWriter, records: Sequence[EpisodeRecord], staging_dir: Path
    ) -> list[Path]:
        by_episode = {record.episode_index: record for record in records}

        def rows_of(episode: int) -> EpisodeRows:
            persistent, events = writer.collect_rows([by_episode[episode]], staging_dir)
            return persistent[episode], events[episode]

        replace_language_columns(self.root, by_episode, rows_of)
        return [self.root / "frames.lance"]

    def open_video(self, meta: LeRobotDatasetMetadata, episode_index: int, camera_key: str) -> BinaryIO:
        episode = meta.episodes[episode_index]
        chunk, file = (int(episode[f"videos/{camera_key}/{name}"]) for name in ("chunk_index", "file_index"))
        return open_video_blob(self.root, camera_key, chunk, file)

    def decode_frames(
        self,
        meta: LeRobotDatasetMetadata,
        episode_index: int,
        camera_key: str,
        timestamps: list[float],
        tolerance_s: float,
        backend: str | None,
    ) -> torch.Tensor:
        # Only PyAV reads from a file object, so ``backend`` does not apply.
        video = self.open_video(meta, episode_index, camera_key)
        return decode_video_frames_pyav(video, timestamps, tolerance_s, return_uint8=True)

    def info_updated(self) -> None:
        # Remote readers load ``meta/`` from ``meta.lance``.
        sync_meta_file(self.root, "info.json")


class _ArrayView(Sequence):
    """Tuple-like view of an array slice. A tuple would hold one Python object per frame of the dataset."""

    def __init__(self, values: np.ndarray) -> None:
        self._values = values

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, item: Any) -> Any:
        values = self._values[item].tolist()
        return tuple(values) if isinstance(item, slice) else values

    def __iter__(self) -> Iterator[Any]:
        return iter(self._values.tolist())
