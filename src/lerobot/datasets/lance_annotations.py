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

"""In-place annotation of local Lance datasets.

Only the two language columns are written. Lance keeps a new column in files of its own,
so the videos and every other frame column stay untouched.
"""

from __future__ import annotations

import importlib.metadata
import itertools
import json
from collections import deque
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, NamedTuple

import numpy as np
import packaging.version
import pyarrow as pa

from lerobot.utils.constants import LANGUAGE_COLUMNS, LANGUAGE_EVENTS, LANGUAGE_PERSISTENT
from lerobot.utils.import_utils import _lancedb_available

if TYPE_CHECKING or _lancedb_available:
    from lancedb.table import LanceTable

from .lance_utils import FRAMES_TABLE, META_TABLE, VIDEO_BLOB_COLUMN, VIDEOS_TABLE, _connect
from .language import language_event_row_arrow_type, language_persistent_row_arrow_type

# First release whose ``add_columns`` accepts data. Reading a Lance dataset works with older ones.
_MIN_LANCEDB_VERSION = "0.42.0"

# Frames written at once, and threads that prepare them while Lance encodes the previous ones.
_BATCH_FRAMES = 8192
_SCAN_FRAMES = 131072
_WORKERS = 8

# An episode's persistent rows, and its event rows keyed by frame timestamp.
EpisodeRows = tuple[Sequence[dict[str, Any]], Mapping[float, Sequence[dict[str, Any]]]]

_STAGED = {key: f"{key}__staged" for key in LANGUAGE_COLUMNS}


def _column_type(row_type: pa.StructType) -> pa.ListType:
    """Type of a language column in Lance: ``tool_calls`` is JSON text, parsed by ``LanceDatasetReader``."""
    return pa.list_(
        pa.struct(
            [
                pa.field("tool_calls", pa.list_(pa.string())) if field.name == "tool_calls" else field
                for field in row_type
            ]
        )
    )


def _to_column(frames: Sequence[Sequence[dict[str, Any]] | None], column_type: pa.ListType) -> pa.Array:
    """Build a language column from the rows of each frame."""

    def encode(row: dict[str, Any]) -> dict[str, Any]:
        calls = row["tool_calls"]
        if calls is not None:
            calls = [call if isinstance(call, str) else json.dumps(call) for call in calls]
        return {**row, "tool_calls": calls}

    # Few frames have events, so convert the rows alone rather than one list per frame.
    values = pa.array([encode(row) for rows in frames if rows for row in rows], type=column_type.value_type)
    offsets = np.cumsum([0, *(len(rows) if rows else 0 for rows in frames)], dtype=np.int32)
    missing = pa.array([rows is None for rows in frames], type=pa.bool_())
    return pa.ListArray.from_arrays(offsets, values, type=column_type, mask=missing)


class FrameIndex(NamedTuple):
    """Where each episode's frames are in ``frames.lance``. Holds one timestamp and one index per frame."""

    episodes: np.ndarray  # episode_index of each episode, in table order
    starts: np.ndarray  # first row of each episode, then the number of rows
    tasks: np.ndarray  # task_index of each episode's first frame
    timestamps: np.ndarray
    frame_indices: np.ndarray


def read_frame_index(root: Path) -> FrameIndex:
    """Read the frame index of ``frames.lance`` and check that row N holds frame N."""
    table = _connect(str(root), None).open_table(FRAMES_TABLE)
    # The pipeline starts here: fail before it spends hours generating annotations it cannot write.
    installed = importlib.metadata.version("lancedb")
    if packaging.version.parse(installed) < packaging.version.parse(_MIN_LANCEDB_VERSION):
        raise ImportError(
            f"Annotating a Lance dataset needs lancedb>={_MIN_LANCEDB_VERSION}, found {installed}. "
            f"Upgrade it with: pip install -U 'lancedb>={_MIN_LANCEDB_VERSION}'"
        )
    parts: list[tuple[np.ndarray, ...]] = []
    seen, previous = 0, -1
    columns = ["episode_index", "task_index", "timestamp", "frame_index"]
    for batch in _scan(table, columns, 0, table.count_rows()):
        episodes, tasks, timestamps, frame_indices = (batch.column(name).to_numpy() for name in columns)
        first = np.flatnonzero(np.diff(episodes, prepend=previous))
        parts.append(
            (episodes[first], first + seen, tasks[first], timestamps.copy(), frame_indices.astype(np.int32))
        )
        seen, previous = seen + len(episodes), episodes[-1]
    if not parts:
        raise ValueError(f"{FRAMES_TABLE}.lance under {root} is empty.")
    episodes, starts, tasks, timestamps, frame_indices = map(np.concatenate, zip(*parts, strict=True))
    return FrameIndex(episodes, np.append(starts, seen), tasks, timestamps, frame_indices)


def _scan(table: LanceTable, columns: list[str], start: int, stop: int) -> Iterator[pa.RecordBatch]:
    """Stream rows ``[start, stop)`` in order, and check that each row holds the frame of its position."""
    # A single scan reads ahead of a slower consumer without a bound, so scan one window at a time.
    for first in range(start, stop, _SCAN_FRAMES):
        last = min(first + _SCAN_FRAMES, stop)
        query = table.search().select(["index", *columns]).offset(first).limit(last - first)
        for batch in query.to_batches(_BATCH_FRAMES):
            # Annotations are written back by position, so misplaced rows would label the wrong frames.
            if not np.array_equal(batch.column("index"), np.arange(first, first + batch.num_rows)):
                raise ValueError(
                    f"{FRAMES_TABLE}.lance is not in frame order: row N must hold frame N. "
                    "Row-level updates move rows; re-convert the dataset."
                )
            first += batch.num_rows
            yield batch
        if first != last:
            raise ValueError(f"{FRAMES_TABLE}.lance ended at row {first}, expected {last}.")


def open_video_blob(root: Path, video_key: str, chunk_index: int, file_index: int) -> BinaryIO:
    """Open one mp4 of ``videos.lance`` as a seekable file that reads only the bytes requested."""
    table = _connect(str(root), None).open_table(VIDEOS_TABLE)
    row_ids = (
        table.search()
        .where(f"video_key = '{video_key}' AND chunk_index = {chunk_index} AND file_index = {file_index}")
        .select(["video_key"])
        .with_row_id(True)
        .to_arrow()["_rowid"]
        .to_pylist()
    )
    if len(row_ids) != 1:
        raise FileNotFoundError(f"No video {video_key}/{chunk_index}/{file_index} in {VIDEOS_TABLE}.lance.")
    return table.fetch_blob_files(VIDEO_BLOB_COLUMN, row_ids)[0]


def replace_language_columns(
    root: Path, episodes: Collection[int], rows_of: Callable[[int], EpisodeRows]
) -> None:
    """Replace the language columns of ``frames.lance``.

    The new columns are written under staged names, then swapped in by one commit. An
    interrupted run therefore leaves either the old or the new annotations, never none.
    Annotations are streamed: memory does not grow with their number.

    Args:
        root: Local root of the dataset.
        episodes: The annotated episodes. Other episodes keep the annotations they have.
        rows_of: Returns the persistent rows of an episode, and its event rows keyed by frame
            timestamp. Called once per annotated episode, from several threads.
    """
    index = read_frame_index(root)
    table = _connect(str(root), None).open_table(FRAMES_TABLE)
    if leftovers := [name for name in _STAGED.values() if name in table.schema.names]:
        table.drop_columns(leftovers)

    types = {
        LANGUAGE_PERSISTENT: _column_type(language_persistent_row_arrow_type()),
        LANGUAGE_EVENTS: _column_type(language_event_row_arrow_type()),
    }
    schema = pa.schema([pa.field(_STAGED[key], types[key]) for key in LANGUAGE_COLUMNS])
    current = [key for key in LANGUAGE_COLUMNS if key in table.schema.names]

    def annotate(first: int, last: int) -> pa.RecordBatch:
        """Build the columns of the episodes at positions ``[first, last)``."""
        rows = [rows_of(int(episode)) for episode in index.episodes[first:last]]
        bounds = index.starts[first : last + 1]
        repeats: np.ndarray = np.repeat(np.arange(last - first), np.diff(bounds))
        events = [
            by_timestamp.get(timestamp, ())
            for (_, by_timestamp), start, stop in zip(rows, bounds[:-1], bounds[1:], strict=True)
            for timestamp in index.timestamps[start:stop].tolist()
        ]
        persistent = _to_column([persistent for persistent, _ in rows], types[LANGUAGE_PERSISTENT])
        return pa.record_batch(
            [persistent.take(pa.array(repeats)), _to_column(events, types[LANGUAGE_EVENTS])], schema=schema
        )

    def keep(batch: pa.RecordBatch, key: str) -> pa.Array:
        if key not in current:
            return _to_column([()] * batch.num_rows, types[key])
        column = batch.column(key)
        try:
            # Converted datasets keep the types inferred from Parquet, which vary with the content.
            return column.cast(types[key])
        except (pa.ArrowNotImplementedError, pa.ArrowInvalid, pa.ArrowTypeError):  # structured ``tool_calls``
            return _to_column(column.to_pylist(), types[key])

    def batches() -> Iterator[pa.RecordBatch]:
        annotated = np.isin(index.episodes, list(episodes))
        runs = np.append(np.flatnonzero(np.diff(annotated, prepend=~annotated[0])), len(annotated)).tolist()
        with ThreadPoolExecutor(_WORKERS) as pool:
            for first, last in itertools.pairwise(runs):
                if not annotated[first]:
                    for batch in _scan(table, current, *index.starts[[first, last]].tolist()):
                        yield pa.record_batch([keep(batch, key) for key in LANGUAGE_COLUMNS], schema=schema)
                    continue
                pending: deque[Future[pa.RecordBatch]] = deque()
                while first < last:
                    end = int(np.searchsorted(index.starts, index.starts[first] + _BATCH_FRAMES))
                    end = min(max(end, first + 1), last)
                    pending.append(pool.submit(annotate, first, end))
                    first = end
                    if len(pending) > _WORKERS:
                        yield pending.popleft().result()
                while pending:
                    yield pending.popleft().result()

    table.add_columns(pa.RecordBatchReader.from_batches(schema, batches()))
    table.alter_columns(
        *({"path": key, "rename": _STAGED[key]} for key in current),
        *({"path": _STAGED[key], "rename": key} for key in LANGUAGE_COLUMNS),
    )
    if current:
        table.drop_columns([_STAGED[key] for key in current])


def sync_meta_file(root: Path, name: str) -> None:
    """Copy ``meta/<name>`` into ``meta.lance``, which remote readers load ``meta/`` from."""
    if not (root / f"{META_TABLE}.lance").exists():
        return
    table = _connect(str(root), None).open_table(META_TABLE)
    row = pa.table({"path": [name], "data": [(root / "meta" / name).read_bytes()]}, schema=table.schema)
    table.merge_insert("path").when_matched_update_all().when_not_matched_insert_all().execute(row)
