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

"""Lance storage backend for :class:`~lerobot.datasets.lerobot_dataset.LeRobotDataset`.

Serves datasets whose ``meta/info.json`` declares ``"storage_format": "lance"``:
tabular features live in a ``frames.lance`` table and mp4 files in a blob-encoded
``videos.lance`` table, next to the standard ``meta/`` directory. Tables are read
in place — locally, from the Hub (``hf://``), or from any object store.

Everything here is an implementation detail of the ``"lance"`` storage format;
the public entry point is ``LeRobotDataset`` (see :mod:`lerobot.datasets.storage`).
"""

from __future__ import annotations

import contextlib
import itertools
import json
import logging
import math
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast

import numpy as np
import pyarrow as pa
import torch

from lerobot.configs import DEFAULT_DEPTH_UNIT, DepthEncoderConfig
from lerobot.streaming import hf_dataset_uri
from lerobot.utils.constants import ACTION, OBS_STATE, PAD_TIME
from lerobot.utils.errors import HubRateLimitError  # noqa: F401
from lerobot.utils.import_utils import _lancedb_available, is_torchcodec_available, require_package

if TYPE_CHECKING:
    from .lerobot_dataset import LeRobotDataset

if TYPE_CHECKING or _lancedb_available:
    from lancedb.permutation import Permutation
    from lancedb.table import Table

from .compute_stats import (
    aggregate_stats,
    compute_episode_stats,
    compute_relative_action_stats_from_arrays,
)
from .dataset_metadata import LeRobotDatasetMetadata
from .dataset_reader import BaseDatasetReader
from .depth_utils import dequantize_depth
from .feature_utils import check_delta_timestamps, get_delta_indices
from .io_utils import write_stats

# Re-exported: storage.py resolves localize_root on this module; build_video_byte_index
# and lance_mp_context are this format's public helpers (converters, DataLoader worker context).
from .lance_utils import (
    _OPEN_PROBE_BYTES,
    _RANGE_SLACK,
    FRAMES_TABLE,
    META_TABLE,
    VIDEO_BLOB_COLUMN,
    VIDEO_INDEX_COLUMNS,
    VIDEOS_TABLE,
    _connect,
    _materialize_meta,
    _merge_spans,
    _open_meta_table,
    _RangeReader,
    _remote_cache_root,
    _SparseBlobSource,
    _translate_lance_hub_rate_limit,
    _upsert_meta_file,
    _VideoDecoderLRU,
    assert_lance_writable,
    build_video_byte_index,  # noqa: F401
    lance_mp_context,  # noqa: F401
    localize_root,  # noqa: F401
    resolve_lance_uri,
    to_lance_column,
)
from .storage import is_remote_uri
from .utils import STATS_PATH, resolve_episode_indices, serialize_dict
from .video_utils import FrameTimestampError, decode_video_frames_pyav, resolve_video_backend

logger = logging.getLogger(__name__)

_STATS_BATCH_SIZE = 16_384
_META_STATS_REL_PATH = Path(STATS_PATH).relative_to("meta").as_posix()

# Per-call limits for multi-sample RGB decoding within each DataLoader worker.
# Concurrent file decodes have independent budgets; final sample outputs,
# scatter copies, and decoder-internal memory are excluded from the byte estimate.
_RGB_DECODE_MAX_FRAMES = 64
_RGB_DECODE_MAX_BYTES = 64 << 20

# Limit the temporal span when merging multiple depth windows, further bounded
# by the byte budget. Individual windows keep the direct decode path; these
# limits do not split an individual window.
_DEPTH_DECODE_MAX_SPAN_FRAMES = 64
_DEPTH_DECODE_MAX_BYTES = 64 << 20
# PyAV retains decoded uint16 frames while dequantization creates float32 output.
# Leave extra headroom for the selected-frame stack and allocator overhead.
_DEPTH_DECODE_BYTES_PER_VALUE = 8


def _is_list_type(arrow_type: pa.DataType) -> bool:
    """True for Arrow fixed-size, variable-length, and list-view array types."""
    return (
        pa.types.is_fixed_size_list(arrow_type)
        or pa.types.is_list(arrow_type)
        or pa.types.is_large_list(arrow_type)
        or pa.types.is_list_view(arrow_type)
        or pa.types.is_large_list_view(arrow_type)
    )


def _unpack_list_column(
    array: pa.Array | pa.ChunkedArray,
    *,
    key: str,
    expected_shape: tuple[int, ...] = (),
) -> np.ndarray:
    """Recursively unpack a (possibly nested) Arrow list column into a dense numpy array.

    Supports arbitrary-depth ``FixedSizeList`` columns as well as uniform-width
    variable-length list columns, raising ``ValueError`` on nulls, ragged rows,
    non-primitive leaf types, or shape mismatches instead of silently misaligning rows.
    """
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()
    num_rows = len(array)
    current = array
    inferred_dims: list[int] = []
    depth = 0

    while _is_list_type(current.type):
        if current.null_count > 0:
            raise ValueError(
                f"Column {key!r} contains {current.null_count} null list value(s) at nesting depth "
                f"{depth} (type {array.type}); cannot unpack into a dense array."
            )
        if pa.types.is_fixed_size_list(current.type):
            inferred_dims.append(int(current.type.list_size))
        elif len(current) == 0:
            inferred_dims.append(expected_shape[depth] if depth < len(expected_shape) else 0)
        else:
            if pa.types.is_list_view(current.type) or pa.types.is_large_list_view(current.type):
                lengths = current.sizes.to_numpy(zero_copy_only=False)
            else:
                offsets = current.offsets.to_numpy(zero_copy_only=False)
                lengths = np.diff(offsets)
            width = int(lengths[0])
            if not np.all(lengths == width):
                raise ValueError(
                    f"Column {key!r} has ragged list lengths at nesting depth {depth} "
                    f"(type {array.type}); cannot unpack into a dense array."
                )
            inferred_dims.append(width)
        current = current.flatten()
        depth += 1

    if current.null_count > 0:
        raise ValueError(
            f"Column {key!r} contains {current.null_count} null leaf value(s) "
            f"(type {array.type}); cannot unpack into a dense numeric array."
        )
    if pa.types.is_nested(current.type):
        raise ValueError(
            f"Column {key!r} has unsupported nested leaf type {current.type} "
            f"(from {array.type}); expected a primitive array."
        )

    values = current.to_numpy(zero_copy_only=False)
    inferred_shape = tuple(inferred_dims)
    inferred_row_size = math.prod(inferred_shape)

    if expected_shape:
        expected_row_size = math.prod(expected_shape)
        if inferred_row_size != expected_row_size:
            raise ValueError(
                f"Column {key!r} unpacked row width {inferred_row_size} (list dims {inferred_shape}) "
                f"does not match feature shape {expected_shape} (expected {expected_row_size} values/row)."
            )
        if len(inferred_shape) > 1 and inferred_shape != expected_shape:
            raise ValueError(
                f"Column {key!r} nested list dims {inferred_shape} do not match feature shape "
                f"{expected_shape}."
            )
        target_shape = expected_shape
        row_size = expected_row_size
    else:
        target_shape = inferred_shape
        row_size = inferred_row_size

    expected_total = num_rows * row_size
    if len(values) != expected_total:
        raise ValueError(
            f"Column {key!r} flattened to {len(values)} value(s), expected {expected_total} "
            f"for {num_rows} row(s) of shape {target_shape}."
        )
    return values.reshape((num_rows, *target_shape))


def _unpack_numeric_column(
    array: pa.Array | pa.ChunkedArray,
    *,
    key: str,
    expected_shape: tuple[int, ...] = (),
) -> np.ndarray:
    """Unpack an Arrow scalar or (possibly nested) list column into a dense numpy array."""
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()
    if _is_list_type(array.type):
        return _unpack_list_column(array, key=key, expected_shape=expected_shape)
    if array.null_count > 0:
        raise ValueError(
            f"Column {key!r} contains {array.null_count} null value(s) "
            f"(type {array.type}); cannot unpack into a dense numeric array."
        )
    return array.to_numpy(zero_copy_only=False)


def _decode_frame_limit(
    shape: Sequence[int] | None,
    *,
    max_frames: int,
    max_bytes: int,
    bytes_per_value: int,
) -> int:
    """Bound frame capacity by estimated memory, allowing at least one frame.

    Missing or zero-sized shapes fall back to the frame cap. Callers apply the
    capacity to unique RGB frames or the temporal span of merged depth windows.
    """
    frame_values = int(np.prod(shape)) if shape else 0
    if not frame_values:
        return max_frames
    return min(max_frames, max(1, max_bytes // (frame_values * bytes_per_value)))


class _SamplePlan(TypedDict):
    """Frames-table rows one sample needs, plus its per-key delta windows and padding masks."""

    abs_idx: int
    ep_idx: int
    video_locations: dict[str, tuple[tuple[str, int, int], float]]
    rows: set[int]
    windows: dict[str, list[int]]
    padding: dict[str, torch.Tensor]


class _EpisodeSubsetIndexMapping(Mapping[int, int]):
    """Map absolute frame indices to relative Lance rows using selected episode intervals.

    Stores O(num_episodes) boundaries; both lookup directions use binary search.
    Keys follow storage order, and unselected frames raise KeyError.
    """

    def __init__(self, episode_starts: np.ndarray, episode_ends: np.ndarray) -> None:
        """Build from ascending, non-overlapping absolute [start, end) intervals."""
        self._episode_starts = np.ascontiguousarray(episode_starts, dtype=np.int64)
        self._episode_ends = np.ascontiguousarray(episode_ends, dtype=np.int64)
        self._relative_episode_ends = np.cumsum(self._episode_ends - self._episode_starts)
        self._num_frames = int(self._relative_episode_ends[-1]) if len(self._relative_episode_ends) else 0

    def rel_to_abs(self, rel_idx: int) -> int:
        """Map a relative row in [0, len(self)) to its absolute frame index."""
        block = int(np.searchsorted(self._relative_episode_ends, rel_idx, side="right"))
        relative_base = int(self._relative_episode_ends[block - 1]) if block > 0 else 0
        return int(self._episode_starts[block]) + (rel_idx - relative_base)

    def __getitem__(self, abs_idx: int) -> int:
        block = int(np.searchsorted(self._episode_starts, abs_idx, side="right")) - 1
        if block < 0 or abs_idx >= int(self._episode_ends[block]):
            raise KeyError(abs_idx)
        relative_base = int(self._relative_episode_ends[block - 1]) if block > 0 else 0
        return relative_base + (abs_idx - int(self._episode_starts[block]))

    def __len__(self) -> int:
        return self._num_frames

    def __iter__(self) -> Iterator[int]:
        for start, end in zip(self._episode_starts.tolist(), self._episode_ends.tolist(), strict=True):
            yield from range(start, end)

    def __eq__(self, other: object) -> bool:
        # Mapping.__eq__ materializes per-frame dicts; compare items incrementally instead.
        if isinstance(other, Mapping):
            if len(self) != len(other):
                return False
            try:
                return all(other[key] == value for key, value in self.items())
            except KeyError:
                return False
        return NotImplemented


def _opened[T](resource: T | None) -> T:
    """Return a lazily-opened reader resource, raising if ``_ensure_open()`` has not run."""
    if resource is None:
        raise RuntimeError("LanceDatasetReader is not open; call _ensure_open() first.")
    return resource


class LanceDatasetReader(BaseDatasetReader):
    """Dataset reader serving Lance-formatted LeRobot datasets.

    Instantiated by :class:`LeRobotDataset` through the reader lookup table
    (see :mod:`lerobot.datasets.storage`); returns the same item dicts as the
    default parquet/mp4 pipeline.

    Args:
        meta: Already-loaded dataset metadata (never rebuilt or mutated here).
        root: Local dir with ``meta/`` and ``.lance`` tables, or an object-store
            URI with the same layout. ``None`` streams the tables from the Hub
            repo ``meta.repo_id`` over ``hf://``.
        episodes: Episode indices to select. ``None`` means all.
        image_transforms: Optional torchvision v2 transform for camera frames.
        delta_timestamps: Feature key -> relative timestamp offsets (seconds), as
            in :class:`LeRobotDataset`.
        tolerance_s: Timestamp synchronization tolerance in seconds.
        revision: Hub revision, as passed to :class:`LeRobotDataset`.
        return_uint8: Return RGB frames as raw uint8 instead of normalized float32.
        depth_output_unit: Unit depth features dequantize to (``'mm'`` or ``'m'``).
            Depth decodes through pyav (16-bit planes torchcodec cannot emit).
        video_backend: RGB decoder, ``'torchcodec'`` or ``'pyav'``. ``None`` uses
            torchcodec when it can load FFmpeg and pyav otherwise. An explicitly
            requested torchcodec that cannot decode on this platform fails at open.
        storage_options: Extra options forwarded to ``lancedb.connect``.
        video_decoder_cache_size: Max open video decoders per worker (default 256, also
            bounded by a 2 GiB per-worker byte budget). Each cached decoder costs a few MB, so
            on datasets with more video files than this, RAM grows with the cache times the
            number of workers.
    """

    def __init__(
        self,
        meta: LeRobotDatasetMetadata,
        root: str | Path | None = None,
        episodes: list[int] | None = None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[str, list[float]] | None = None,
        tolerance_s: float = 1e-4,
        revision: str | None = None,
        return_uint8: bool = False,
        depth_output_unit: str = DEFAULT_DEPTH_UNIT,
        video_backend: str | None = None,
        storage_options: dict[str, str] | None = None,
        video_decoder_cache_size: int | None = None,
        token: str | bool | None = None,
    ):
        require_package("lancedb", extra="lancedb")
        self.meta = meta
        self.repo_id = meta.repo_id
        self.tolerance_s = tolerance_s
        self._storage_options = dict(storage_options) if storage_options is not None else None
        self._revision = revision
        self._token = token

        self._db_uri = resolve_lance_uri(self.repo_id, root)
        self._hub_revision = meta.revision if self._db_uri == hf_dataset_uri(self.repo_id) else None

        if self.meta.image_keys:
            raise NotImplementedError(
                f"Image-backed features are not supported by the lance backend: {self.meta.image_keys}. "
                "Re-encode them as video."
            )
        self._video_backend = resolve_video_backend(video_backend)
        # Depth videos always decode through pyav and never need torchcodec, so only
        # an RGB camera backed by torchcodec has to prove the decoder can load.
        if (
            self._video_backend == "torchcodec"
            and any(key not in self.meta.depth_keys for key in self.meta.video_keys)
            and not is_torchcodec_available()
        ):
            raise ImportError(
                "video_backend='torchcodec' was requested, but TorchCodec cannot decode videos "
                "on this platform. Pass video_backend='pyav' to decode RGB video with PyAV."
            )
        # Depth videos decode through pyav over the same prefetched sources.
        self._depth_output_unit = depth_output_unit
        self._depth_encoder_configs = {
            key: DepthEncoderConfig.from_video_info(self.meta.features[key].get("info"))
            for key in self.meta.depth_keys
        }
        self.set_image_transforms(image_transforms)
        self.return_uint8 = return_uint8

        episodes = resolve_episode_indices(episodes, meta.total_episodes)
        if episodes is not None and not episodes:
            raise ValueError("None of the requested episodes are in the dataset.")
        self.episodes = episodes
        self.delta_indices = None
        if delta_timestamps is not None:
            check_delta_timestamps(delta_timestamps, self.meta.fps, tolerance_s)
            self.delta_indices = get_delta_indices(delta_timestamps, self.meta.fps)

        self._ep_from = self._episode_numpy("dataset_from_index", np.int64)
        self._ep_to = self._episode_numpy("dataset_to_index", np.int64)
        # episode ranges must tile [0, total_frames) exactly
        if len(self._ep_from) and (
            int(self._ep_from[0]) != 0
            or int(self._ep_to[-1]) != self.meta.total_frames
            or (self._ep_from[1:] != self._ep_to[:-1]).any()
        ):
            raise ValueError(
                "Episode boundaries in meta do not tile [0, total_frames) contiguously; "
                "the dataset metadata is inconsistent."
            )

        self._subset_index_mapping: _EpisodeSubsetIndexMapping | None = None
        if self.episodes is not None:
            # Rows are served in storage order regardless of the episodes list
            # order, matching the default reader's parquet predicate pushdown;
            # likewise a duplicated episode is served once, as its isin() filter does.
            # The index keeps only per-episode bounds (O(num_episodes)) and resolves
            # either direction with a binary search instead of one entry per frame.
            selected = sorted(set(self.episodes))
            self._subset_index_mapping = _EpisodeSubsetIndexMapping(
                self._ep_from[selected], self._ep_to[selected]
            )

        self._task_names = list(self.meta.tasks.index)

        self._tabular_keys = [
            key
            for key in self.meta.features
            if key not in self.meta.video_keys and key not in self.meta.image_keys
        ]
        self._fetch_columns = [to_lance_column(key) for key in self._tabular_keys]
        self._feature_shapes = {
            key: tuple(self.meta.features[key].get("shape") or ()) for key in self._tabular_keys
        }
        # String features pass through as python strings, language columns
        # (list<struct>, lerobot#3467) as python lists of dicts, like upstream.
        self._string_keys = {
            key for key in self._tabular_keys if self.meta.features[key].get("dtype") == "string"
        }
        self._language_keys = {
            key for key in self._tabular_keys if self.meta.features[key].get("dtype") == "language"
        }

        # Resolved once here so DataLoader workers inherit the map instead of each
        # scanning the videos table.
        self._video_row_ids: dict[tuple, int] = {}
        if self.meta.video_keys:
            with _translate_lance_hub_rate_limit(self.repo_id, self._db_uri):
                db = _connect(
                    self._db_uri, self._storage_options, revision=self._hub_revision, token=self._token
                )
                index = (
                    db.open_table(VIDEOS_TABLE)
                    .search()
                    .select(["video_key", "chunk_index", "file_index"])
                    .with_row_id(True)
                    .to_arrow()
                )
                self._video_row_ids = {
                    (row["video_key"], row["chunk_index"], row["file_index"]): row["_rowid"]
                    for row in index.to_pylist()
                }
            referenced = {
                (key, int(chunk), int(file))
                for key in self.meta.video_keys
                for chunk, file in zip(
                    self._episode_numpy(f"videos/{key}/chunk_index", np.int64),
                    self._episode_numpy(f"videos/{key}/file_index", np.int64),
                    strict=True,
                )
            }
            missing = referenced - self._video_row_ids.keys()
            if missing:
                raise ValueError(
                    f"videos table is missing {len(missing)} file(s) referenced by episode "
                    f"metadata, e.g. {sorted(missing)[:3]}. The dataset is incomplete or "
                    "was converted against different metadata."
                )

        # Opened lazily by ``_ensure_open()``; reset by ``close()`` and when pickled.
        self._frames_perm: Permutation | None = None
        self._videos_table: Table | None = None
        self._file_meta: OrderedDict[tuple, dict] = OrderedDict()
        self._prefetch_pool: ThreadPoolExecutor | None = None
        self._decode_pool: ThreadPoolExecutor | None = None
        if video_decoder_cache_size is None:
            video_decoder_cache_size = 256
        self._decoder_cache = _VideoDecoderLRU(video_decoder_cache_size, byte_budget=2 << 30)  # 2GB cap

    def _episode_numpy(self, name: str, dtype: type[np.generic]) -> np.ndarray:
        # Read straight from the underlying Arrow column, not HF Dataset __getitem__
        column = self.meta.episodes.data.column(name).to_numpy(zero_copy_only=False)
        return column.astype(dtype, copy=False)

    def _episode_video_location(self, key: str, ep_idx: int) -> tuple[tuple[str, int, int], float]:
        """Read one episode's video location from Arrow-backed metadata.

        ``meta.episodes`` is loaded from Parquet as a memory-mapped Arrow table.
        Keeping the location there avoids copying three arrays per camera into the
        reader and serializing those arrays into every DataLoader worker.
        """
        episodes = self.meta.episodes
        if episodes is None:
            raise ValueError("Video features require episode metadata.")
        columns = episodes.data
        prefix = f"videos/{key}"
        chunk = int(columns.column(f"{prefix}/chunk_index")[ep_idx].as_py())
        file = int(columns.column(f"{prefix}/file_index")[ep_idx].as_py())
        from_timestamp = float(columns.column(f"{prefix}/from_timestamp")[ep_idx].as_py())
        return (key, chunk, file), from_timestamp

    def _ensure_open(self) -> None:
        if self._frames_perm is not None:
            return
        with _translate_lance_hub_rate_limit(self.repo_id, self._db_uri):
            db = _connect(self._db_uri, self._storage_options, revision=self._hub_revision, token=self._token)
            table = db.open_table(FRAMES_TABLE)
            n_rows = table.count_rows()
            if n_rows != self.meta.total_frames:
                raise ValueError(
                    f"frames table has {n_rows} rows but meta declares "
                    f"{self.meta.total_frames} frames; the dataset is truncated or corrupt."
                )
            frames_perm = Permutation.identity(table).select_columns(self._fetch_columns).with_format("arrow")
            if self.meta.video_keys:
                self._videos_table = db.open_table(VIDEOS_TABLE)
                self._prefetch_pool = ThreadPoolExecutor(max_workers=1)
                self._decode_pool = ThreadPoolExecutor(max_workers=16)
            # Publish last: a failure above leaves the reader closed rather than half-open.
            self._frames_perm = frames_perm

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_frames_perm"] = None
        state["_videos_table"] = None
        state["_file_meta"] = OrderedDict()
        state["_prefetch_pool"] = None
        state["_decode_pool"] = None
        state["_decoder_cache"] = _VideoDecoderLRU(
            self._decoder_cache.capacity, byte_budget=self._decoder_cache.byte_budget
        )
        return state

    def close(self) -> None:
        """Shut down worker threads and drop table handles; reads reopen lazily."""
        for name in ("_prefetch_pool", "_decode_pool"):
            pool = getattr(self, name, None)
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
            setattr(self, name, None)
        self._frames_perm = None
        self._videos_table = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    @property
    def num_frames(self) -> int:
        return (
            len(self._subset_index_mapping)
            if self._subset_index_mapping is not None
            else self.meta.total_frames
        )

    @property
    def num_episodes(self) -> int:
        return len(self.episodes) if self.episodes is not None else self.meta.total_episodes

    @property
    def absolute_to_relative_idx(self) -> Mapping[int, int] | None:
        return self._subset_index_mapping

    def get_item(self, idx: int) -> dict:
        return self.get_items([idx])[0]

    def get_items(self, indices: list[int]) -> list[dict]:
        """Batched fetch: one deduplicated frames-table read and one blob fetch per batch."""
        with _translate_lance_hub_rate_limit(self.repo_id, self._db_uri):
            self._ensure_open()
            plans = self._plan_batch(indices)
            rows, row_pos = self._batch_rows(plans)

            # Video prep (byte-index, header ranges, decoder creation, frame-window fetch)
            # needs only the batch's files, so it overlaps the frames-table fetch. A wrong
            # speculative range costs a re-fetch via the ranged-read fallback, never a wrong frame.
            prepared_future: Future[dict[tuple, tuple]] | None = None
            if self.meta.video_keys:
                windows = self._plan_file_windows(plans)
                prefetch_pool = _opened(self._prefetch_pool)
                prepared_future = prefetch_pool.submit(self._prepare_files, sorted(windows), windows)

            columns = self._fetch_rows(rows)
            items = [self._build_item(plan, columns, row_pos) for plan in plans]

            if prepared_future is not None:
                decoded = self._decode_videos(plans, columns, row_pos, prepared_future.result())
                for item, frames in zip(items, decoded, strict=True):
                    item.update(frames)
            if self._image_transforms is not None:
                for item in items:
                    for cam_key in self.meta.camera_keys:
                        if cam_key in self.meta.depth_keys:
                            continue
                        item[cam_key] = self._image_transforms(item[cam_key])
            return items

    def _plan_file_windows(self, plans: list[_SamplePlan]) -> dict[tuple, list[tuple[int, int]]]:
        """Map each batch sample's video windows to (file key -> frame spans).

        Positions come from episode metadata alone; stage 2 re-derives ranges
        from real timestamps and fetches anything missed.
        """
        fps = float(self.meta.fps)
        windows: dict[tuple, list[tuple[int, int]]] = {}
        for plan in plans:
            ep_idx = plan["ep_idx"]
            for key in self.meta.video_keys:
                file_key, span = self._planned_file_window(key, ep_idx, plan, fps)
                windows.setdefault(file_key, []).append(span)
        return windows

    def _plan_batch(self, indices: list[int]) -> list[_SamplePlan]:
        """Resolve each sample to the absolute rows it needs and its padding masks."""
        plans: list[_SamplePlan] = []
        video_locations_by_episode: dict[int, dict[str, tuple[tuple[str, int, int], float]]] = {}
        for idx in indices:
            abs_idx = self._resolve_abs_idx(idx)
            ep_idx = self._episode_index_for_abs_idx(abs_idx)
            start, end = self._episode_bounds(ep_idx)
            if ep_idx not in video_locations_by_episode:
                video_locations_by_episode[ep_idx] = {
                    key: self._episode_video_location(key, ep_idx) for key in self.meta.video_keys
                }
            plan: _SamplePlan = {
                "abs_idx": abs_idx,
                "ep_idx": ep_idx,
                "video_locations": video_locations_by_episode[ep_idx],
                "rows": {abs_idx},
                "windows": {},
                "padding": {},
            }
            if self.delta_indices is not None:
                for key, deltas in self.delta_indices.items():
                    window = [min(max(abs_idx + delta, start), end - 1) for delta in deltas]
                    plan["windows"][key] = window
                    plan["rows"].update(window)
                    plan["padding"][f"{PAD_TIME}.{key}"] = torch.BoolTensor(
                        [not (start <= abs_idx + delta < end) for delta in deltas]
                    )
            plans.append(plan)
        return plans

    def _resolve_abs_idx(self, idx: int) -> int:
        idx = int(idx)
        if idx < 0:
            idx += self.num_frames
        if not 0 <= idx < self.num_frames:
            raise IndexError(f"Index {idx} is out of range for a dataset of {self.num_frames} frames.")
        return self._subset_index_mapping.rel_to_abs(idx) if self._subset_index_mapping is not None else idx

    def _episode_index_for_abs_idx(self, abs_idx: int) -> int:
        return int(np.searchsorted(self._ep_from, abs_idx, side="right") - 1)

    def _episode_bounds(self, ep_idx: int) -> tuple[int, int]:
        return int(self._ep_from[ep_idx]), int(self._ep_to[ep_idx])

    def _batch_rows(self, plans: list[_SamplePlan]) -> tuple[list[int], dict[int, int]]:
        rows = sorted({row for plan in plans for row in plan["rows"]})
        return rows, {row: pos for pos, row in enumerate(rows)}

    def _planned_file_window(
        self, key: str, ep_idx: int, plan: _SamplePlan, fps: float
    ) -> tuple[tuple[str, int, int], tuple[int, int]]:
        ep_start, _ = self._episode_bounds(ep_idx)
        file_key, from_timestamp = plan["video_locations"][key]
        window = plan["windows"].get(key, [plan["abs_idx"]])
        base = round(from_timestamp * fps) - ep_start
        first = base + min(window) - (1 if key in self.meta.depth_keys else 0)
        return file_key, (first, base + max(window))

    def _fetch_rows(self, rows: list[int]) -> dict[str, Any]:
        batch = _opened(self._frames_perm).__getitems__(rows)
        columns: dict[str, Any] = {}
        for key, lance_name in zip(self._tabular_keys, self._fetch_columns, strict=True):
            array = batch.column(lance_name)
            if isinstance(array, pa.ChunkedArray):
                array = array.combine_chunks()
            if key in self._language_keys:
                language_rows = array.to_pylist()
                for row in language_rows:
                    for msg in row or ():
                        if msg.get("tool_calls"):
                            msg["tool_calls"] = [
                                json.loads(call) if isinstance(call, str) else call
                                for call in msg["tool_calls"]
                            ]
                columns[key] = language_rows
            elif key in self._string_keys:
                columns[key] = array.to_numpy(zero_copy_only=False)
            else:
                columns[key] = _unpack_numeric_column(
                    array, key=key, expected_shape=self._feature_shapes[key]
                )
        return columns

    def _decode_videos(
        self,
        plans: list[_SamplePlan],
        columns: dict[str, np.ndarray],
        row_pos: dict[int, int],
        prepared: dict[tuple, tuple],
    ) -> list[dict[str, torch.Tensor]]:
        """Decode the camera frames a batch needs.

        TorchCodec reuses a decoder across a file's RGB samples. PyAV opens a
        container per RGB sample over the same prefetched blob ranges.
        """
        requests = self._build_video_requests(plans, columns["timestamp"], row_pos)
        entries = prepared

        results: list[dict[str, torch.Tensor]] = [{} for _ in plans]

        def _decode_file(file_key: tuple, file_requests: list[tuple[int, list[float]]]) -> None:
            key, chunk_idx, file_idx = file_key
            decoder, source = entries[file_key]
            if key in self.meta.depth_keys:
                for sample_idx, frames in self._decode_depth_file_requests(source, file_requests, file_key):
                    results[sample_idx][key] = frames
                return
            if self._video_backend == "pyav":
                for sample_idx, shifted_ts in file_requests:
                    # A fresh container reads the same blob stream from the start; the
                    # sparse source keeps already-fetched ranges, so only new bytes hit
                    # the blob's ranged-read fallback.
                    source.seek(0)
                    results[sample_idx][key] = decode_video_frames_pyav(
                        source, shifted_ts, self.tolerance_s, return_uint8=self.return_uint8
                    ).squeeze(0)
                return
            fps = decoder.metadata.average_fps
            request_indices = [[round(ts * fps) for ts in shifted_ts] for _, shifted_ts in file_requests]

            def _finish_request(
                sample_idx: int, shifted_ts: list[float], frames: torch.Tensor, loaded_pts: torch.Tensor
            ) -> None:
                distance = (
                    torch.tensor(shifted_ts, dtype=torch.float64, device=loaded_pts.device) - loaded_pts
                ).abs()
                if (distance > self.tolerance_s).any():
                    raise FrameTimestampError(
                        f"Query timestamps violate tolerance_s={self.tolerance_s} for video "
                        f"'{key}' (chunk {chunk_idx}, file {file_idx}): queried {shifted_ts}, "
                        f"loaded {loaded_pts.tolist()}."
                    )
                results[sample_idx][key] = frames.squeeze(0)

            # Avoid set/map construction and an advanced-index copy when this file
            # contributes to only one sample in the batch. The decoded tensor is
            # the final sample output, so splitting it would add another full-size
            # output allocation without reducing the required result memory.
            if len(file_requests) == 1:
                sample_idx, shifted_ts = file_requests[0]
                batch = decoder.get_frames_at(indices=request_indices[0])
                frames = batch.data
                if not self.return_uint8:
                    frames = (frames / 255.0).type(torch.float32)
                _finish_request(sample_idx, shifted_ts, frames, batch.pts_seconds)
                return

            unique_indices = sorted({index for indices in request_indices for index in indices})
            # Normalization allocates float32 output while ``batch`` still owns the
            # decoder's uint8 tensor, so both storages contribute to peak decode memory.
            value_bytes = np.dtype(np.uint8).itemsize
            if not self.return_uint8:
                value_bytes += np.dtype(np.float32).itemsize
            decode_batch_size = _decode_frame_limit(
                self.meta.features[key].get("shape"),
                max_frames=_RGB_DECODE_MAX_FRAMES,
                max_bytes=_RGB_DECODE_MAX_BYTES,
                bytes_per_value=value_bytes,
            )

            # Keep the low-overhead gather/scatter path when all unique frames
            # already fit within the configured per-decode limits.
            if len(unique_indices) <= decode_batch_size:
                batch = decoder.get_frames_at(indices=unique_indices)
                frames = batch.data
                if not self.return_uint8:
                    frames = (frames / 255.0).type(torch.float32)
                positions = {index: position for position, index in enumerate(unique_indices)}
                for (sample_idx, shifted_ts), indices in zip(file_requests, request_indices, strict=True):
                    source_positions = [positions[index] for index in indices]
                    _finish_request(
                        sample_idx,
                        shifted_ts,
                        frames[source_positions],
                        batch.pts_seconds[source_positions],
                    )
                return

            index_batches = iter(batched(unique_indices, decode_batch_size))

            first_indices = list(next(index_batches))
            first_batch = decoder.get_frames_at(indices=first_indices)
            first_frames = first_batch.data
            if not self.return_uint8:
                first_frames = (first_frames / 255.0).type(torch.float32)
            sample_frames = [
                first_frames.new_empty((len(indices), *first_frames.shape[1:])) for indices in request_indices
            ]
            sample_pts = [first_batch.pts_seconds.new_empty(len(indices)) for indices in request_indices]

            def _scatter_batch(indices: list[int], frames: torch.Tensor, pts: torch.Tensor) -> None:
                positions = {index: position for position, index in enumerate(indices)}
                for request_pos, requested in enumerate(request_indices):
                    output_positions = [pos for pos, index in enumerate(requested) if index in positions]
                    if not output_positions:
                        continue
                    source_positions = [positions[requested[pos]] for pos in output_positions]
                    sample_frames[request_pos][output_positions] = frames[source_positions]
                    sample_pts[request_pos][output_positions] = pts[source_positions]

            _scatter_batch(first_indices, first_frames, first_batch.pts_seconds)
            del first_batch, first_frames
            for index_batch in index_batches:
                indices = list(index_batch)
                batch = decoder.get_frames_at(indices=indices)
                frames = batch.data
                if not self.return_uint8:
                    frames = (frames / 255.0).type(torch.float32)
                _scatter_batch(indices, frames, batch.pts_seconds)
                del batch, frames

            for (sample_idx, shifted_ts), frames, loaded_pts in zip(
                file_requests, sample_frames, sample_pts, strict=True
            ):
                _finish_request(sample_idx, shifted_ts, frames, loaded_pts)

        decode_pool = _opened(self._decode_pool)
        futures = [decode_pool.submit(_decode_file, k, r) for k, r in requests.items()]
        for future in futures:
            future.result()
        return results

    def _build_video_requests(
        self,
        plans: list[_SamplePlan],
        timestamps: np.ndarray,
        row_pos: dict[int, int],
    ) -> dict[tuple, list[tuple[int, list[float]]]]:
        requests: dict[tuple, list[tuple[int, list[float]]]] = defaultdict(list)
        for sample_idx, plan in enumerate(plans):
            for key in self.meta.video_keys:
                window = plan["windows"].get(key, [plan["abs_idx"]])
                file_key, from_timestamp = plan["video_locations"][key]
                requests[file_key].append(
                    (
                        sample_idx,
                        [from_timestamp + float(timestamps[row_pos[row]]) for row in window],
                    )
                )
        return requests

    def _prepare_files(
        self, file_keys: list[tuple], windows: dict[tuple, list[tuple[int, int]]] | None = None
    ) -> dict[tuple, tuple]:
        """Stage 1 of video decoding: everything that doesn't need timestamps"""
        file_meta = self._load_file_meta(file_keys)

        prepared: dict[tuple, tuple] = {}
        new_files = []
        for key in file_keys:
            if key in self._decoder_cache:
                prepared[key] = self._decoder_cache.get(key)
            else:
                new_files.append(key)

        if new_files:
            sources = {
                key: _SparseBlobSource(file_meta[key]["file_size"], partial(self._blob_handle, key))
                for key in new_files
            }
            spans_by_key: dict[tuple, list[tuple[int, int]]] = {}
            for key in new_files:
                meta = file_meta[key]
                spans = [
                    (0, min(_OPEN_PROBE_BYTES, meta["file_size"])),
                    # Slack past the moov covers the next box header ffmpeg reads.
                    (
                        meta["moov_offset"],
                        min(meta["moov_offset"] + meta["moov_size"] + _RANGE_SLACK, meta["file_size"]),
                    ),
                ]
                if len(meta["kf_positions"]):
                    first_packet = int(meta["kf_positions"][0])
                    spans.append((first_packet, min(first_packet + _OPEN_PROBE_BYTES, meta["file_size"])))
                spans_by_key[key] = spans
            self._fetch_spans(spans_by_key, sources)

            rgb_files = [key for key in new_files if key[0] not in self.meta.depth_keys]
            if rgb_files and self._video_backend == "torchcodec":
                from torchcodec.decoders import VideoDecoder  # noqa: PLC0415

                created = _opened(self._decode_pool).map(
                    lambda key: VideoDecoder(sources[key], seek_mode="approximate"), rgb_files
                )
                for key, decoder in zip(rgb_files, created, strict=True):
                    prepared[key] = (decoder, sources[key])
            else:
                # PyAV opens the blob per decode; the source carries the prefetched ranges.
                for key in rgb_files:
                    prepared[key] = (None, sources[key])
            for key in new_files:
                if key[0] in self.meta.depth_keys:
                    prepared[key] = (None, sources[key])

        if windows:
            window_spans: dict[tuple, list[tuple[int, int]]] = {}
            for key, frame_windows in windows.items():
                meta = file_meta[key]
                source = prepared[key][1]
                spans = [
                    span
                    for first, last in frame_windows
                    for span in [self._window_byte_range(key[0], meta, first, last)]
                    if not source.covers(*span)
                ]
                if spans:
                    window_spans[key] = spans
            self._fetch_spans(window_spans, {key: prepared[key][1] for key in window_spans})

        # Insert/refresh each file in the decoder cache.
        for key, (decoder, source) in prepared.items():
            self._decoder_cache.put(key, (decoder, source), nbytes=source.buffered)
        return prepared

    def _blob_handle(self, key: tuple) -> _RangeReader:
        videos_table = _opened(self._videos_table)
        return videos_table.fetch_blob_files(VIDEO_BLOB_COLUMN, [self._video_row_ids[key]])[0]

    def _decode_depth_frames(self, source, shifted_ts: list[float], file_key: tuple) -> torch.Tensor:
        """Decode and dequantize to (N, C, H, W), preserving timestamp order and the time axis."""
        source.seek(0)
        frames = decode_video_frames_pyav(
            source, shifted_ts, self.tolerance_s, return_uint8=False, is_depth=True
        )
        config = self._depth_encoder_configs[file_key[0]]
        return dequantize_depth(
            frames,
            depth_min=config.depth_min,
            depth_max=config.depth_max,
            shift=config.shift,
            use_log=config.use_log,
            output_unit=self._depth_output_unit,
        )

    def _decode_depth_file_requests(
        self, source, file_requests: list[tuple[int, list[float]]], file_key: tuple
    ) -> list[tuple[int, torch.Tensor]]:
        """Merge nearby sample windows so each depth span opens and seeks PyAV once."""
        if len(file_requests) == 1:
            sample_idx, shifted_ts = file_requests[0]
            return [(sample_idx, self._decode_depth_frames(source, shifted_ts, file_key).squeeze(0))]

        fps = float(self.meta.fps)
        max_span_frames = _decode_frame_limit(
            self.meta.features[file_key[0]].get("shape"),
            max_frames=_DEPTH_DECODE_MAX_SPAN_FRAMES,
            max_bytes=_DEPTH_DECODE_MAX_BYTES,
            bytes_per_value=_DEPTH_DECODE_BYTES_PER_VALUE,
        )
        merge_gap_s = 1.0 / fps + self.tolerance_s

        ordered = sorted(file_requests, key=lambda request: min(request[1]))
        groups: list[list[tuple[int, list[float]]]] = []
        group: list[tuple[int, list[float]]] = []
        group_start = group_end = 0.0
        for request in ordered:
            start, end = min(request[1]), max(request[1])
            merged_end = max(group_end, end)
            merged_span_frames = int(np.ceil((merged_end - group_start) * fps)) + 1
            if group and start <= group_end + merge_gap_s and merged_span_frames <= max_span_frames:
                group.append(request)
                group_end = merged_end
            else:
                if group:
                    groups.append(group)
                group = [request]
                group_start, group_end = start, end
        groups.append(group)

        decoded: list[tuple[int, torch.Tensor]] = []
        for group in groups:
            if len(group) == 1:
                sample_idx, timestamps = group[0]
                decoded.append(
                    (sample_idx, self._decode_depth_frames(source, timestamps, file_key).squeeze(0))
                )
                continue
            unique_ts = sorted({timestamp for _, timestamps in group for timestamp in timestamps})
            frames = self._decode_depth_frames(source, unique_ts, file_key)
            positions = {timestamp: position for position, timestamp in enumerate(unique_ts)}
            for sample_idx, timestamps in group:
                decoded.append(
                    (sample_idx, frames[[positions[timestamp] for timestamp in timestamps]].squeeze(0))
                )
        return decoded

    def _fetch_spans(
        self, spans_by_key: dict[tuple, list[tuple[int, int]]], sources: dict[tuple, _SparseBlobSource]
    ) -> None:
        range_requests: list[tuple[int, int, int]] = []
        range_targets: list[tuple[tuple, int]] = []
        for key, spans in spans_by_key.items():
            for start, end in _merge_spans(spans):
                range_requests.append((self._video_row_ids[key], start, end - start))
                range_targets.append((key, start))
        if not range_requests:
            return
        payloads = _opened(self._videos_table).fetch_blob_ranges(VIDEO_BLOB_COLUMN, range_requests)
        for (key, offset), payload in zip(range_targets, payloads, strict=True):
            sources[key].add(offset, payload.as_py())

    def _load_file_meta(self, file_keys: list[tuple]) -> dict[tuple, dict]:
        """Return the batch's byte indexes, retaining references across cache eviction."""
        file_meta = {key: self._file_meta[key] for key in file_keys if key in self._file_meta}
        missing = [key for key in file_keys if key not in file_meta]
        if not missing:
            return file_meta
        row_ids = [self._video_row_ids[file_key] for file_key in missing]
        batch = (
            _opened(self._videos_table)
            .take_row_ids(row_ids)
            .select(["video_key", "chunk_index", "file_index", *VIDEO_INDEX_COLUMNS])
            .to_arrow()
        )
        if batch.num_rows != len(missing):
            raise ValueError(
                "videos table is missing byte-index columns or rows "
                f"({batch.num_rows} matches for {len(missing)} files). Re-convert the dataset "
                f"with a converter that writes {VIDEO_INDEX_COLUMNS}."
            )
        scalars = {
            name: batch.column(name).to_pylist()
            for name in ("video_key", "chunk_index", "file_index", "file_size", "moov_offset", "moov_size")
        }
        kf_index_column = batch.column("kf_indices").combine_chunks()
        kf_position_column = batch.column("kf_positions").combine_chunks()
        index_offsets = kf_index_column.offsets.to_numpy(zero_copy_only=False)
        index_values = kf_index_column.values.to_numpy(zero_copy_only=False)
        position_offsets = kf_position_column.offsets.to_numpy(zero_copy_only=False)
        position_values = kf_position_column.values.to_numpy(zero_copy_only=False)
        for i in range(batch.num_rows):
            file_key = (scalars["video_key"][i], scalars["chunk_index"][i], scalars["file_index"][i])
            file_meta[file_key] = self._file_meta[file_key] = {
                "file_size": scalars["file_size"][i],
                "moov_offset": scalars["moov_offset"][i],
                "moov_size": scalars["moov_size"][i],
                "kf_indices": index_values[index_offsets[i] : index_offsets[i + 1]],
                "kf_positions": position_values[position_offsets[i] : position_offsets[i + 1]],
            }
        while len(self._file_meta) > 2048:
            self._file_meta.popitem(last=False)
        return file_meta

    def _window_byte_range(self, key: str, meta: dict, first_frame: int, last_frame: int) -> tuple[int, int]:
        """Byte range covering frames [first, last]: preceding keyframe to next keyframe."""
        kf_indices, kf_positions = meta["kf_indices"], meta["kf_positions"]
        start_idx = max(int(np.searchsorted(kf_indices, first_frame, side="right")) - 1, 0)
        end_idx = int(np.searchsorted(kf_indices, last_frame, side="right"))
        end = int(kf_positions[end_idx]) if end_idx < len(kf_positions) else meta["file_size"]
        slack = _RANGE_SLACK * 4 if key in self.meta.depth_keys else _RANGE_SLACK
        return int(kf_positions[start_idx]), min(end + slack, meta["file_size"])

    def _build_item(self, plan: _SamplePlan, columns: dict[str, Any], row_pos: dict[int, int]) -> dict:
        base = row_pos[plan["abs_idx"]]
        item: dict = {}
        for key in self._tabular_keys:
            data = columns[key]
            shape = self._feature_shapes[key]
            if key in self._language_keys:
                item[key] = data[base]
            elif key in self._string_keys:
                value = data[base]
                item[key] = value if isinstance(value, str) or value is None else str(value)
            elif key in plan["windows"]:
                window = data[[row_pos[row] for row in plan["windows"][key]]]
                if len(shape) > 1:
                    window = window.reshape(len(window), *shape)
                item[key] = torch.from_numpy(np.ascontiguousarray(window))
            elif data.ndim > 1:
                value = data[base]
                if len(shape) > 1:
                    value = value.reshape(shape)
                item[key] = torch.from_numpy(value.copy())
            else:
                item[key] = torch.tensor(data[base])
        item.update(plan["padding"])
        item["task"] = self._task_names[int(item["task_index"].item())]
        return item

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(\n"
            f"  repo_id={self.repo_id},\n"
            f"  uri={self._db_uri},\n"
            f"  episodes={self.num_episodes} selected / {self.meta.total_episodes} total,\n"
            f"  frames={self.num_frames},\n"
            f")"
        )


def recompute_stats(
    dataset: LeRobotDataset,
    *,
    skip_image_video: bool = True,
    relative_action: bool = False,
    relative_exclude_joints: list[str] | None = None,
    chunk_size: int = 50,
    num_workers: int = 0,
) -> LeRobotDataset:
    """Recompute ``stats.json`` directly from ``frames.lance`` using columnar projection.

    Refuses to modify read-only Hub repositories or revision-safe Hub snapshot
    caches. For writable local roots, writes ``meta/stats.json`` and performs a
    row-level upsert on ``meta.lance`` when present. For writable remote
    object-store roots, upserts ``stats.json`` in remote ``meta.lance`` and
    synchronizes the versioned local metadata cache.
    """
    require_package("lancedb", extra="lancedb")
    reader = dataset._ensure_reader()
    if not isinstance(reader, LanceDatasetReader):
        raise TypeError(f"Expected a LanceDatasetReader, got {type(reader).__name__}.")

    db_uri = reader._db_uri
    local_root = Path(dataset.root)
    assert_lance_writable(db_uri, local_root)

    features = dataset.meta.features
    meta_keys = {"index", "episode_index", "task_index", "frame_index", "timestamp"}
    numeric_features = {
        k: v
        for k, v in features.items()
        if v["dtype"] not in ["image", "video", "string", "language"] and k not in meta_keys
    }

    if skip_image_video:
        features_to_compute = dict(numeric_features)
    else:
        features_to_compute = {
            k: v
            for k, v in features.items()
            if v["dtype"] not in ["string", "language"] and k not in meta_keys
        }

    compute_relative = relative_action and ACTION in features and OBS_STATE in features
    if compute_relative:
        if relative_exclude_joints is None:
            relative_exclude_joints = ["gripper"]
        features_to_compute.pop(ACTION, None)

    logger.info(f"Recomputing Lance stats for features: {list(features_to_compute.keys())}")

    # TODO: enable image and video stats re-computation
    numeric_keys = [k for k, v in features_to_compute.items() if v["dtype"] not in ["image", "video"]]

    db = _connect(db_uri, reader._storage_options, revision=reader._hub_revision, token=reader._token)
    frames_table = db.open_table(FRAMES_TABLE)
    schema_names = set(frames_table.schema.names)

    ep_col = to_lance_column("episode_index")
    if ep_col not in schema_names:
        raise ValueError(f"'{FRAMES_TABLE}' table is missing required column '{ep_col}'.")

    present_numeric_keys = [k for k in numeric_keys if to_lance_column(k) in schema_names]

    projected_cols: list[str] = [ep_col]
    for key in present_numeric_keys:
        col = to_lance_column(key)
        if col not in projected_cols:
            projected_cols.append(col)

    action_col = to_lance_column(ACTION)
    state_col = to_lance_column(OBS_STATE)
    if compute_relative:
        for col in (action_col, state_col):
            if col not in schema_names:
                raise ValueError(
                    f"'{FRAMES_TABLE}' table is missing column '{col}' required for relative_action stats."
                )
            if col not in projected_cols:
                projected_cols.append(col)

    all_episode_stats: list[dict[str, dict[str, np.ndarray]]] = []
    rel_actions_chunks: list[np.ndarray] = []
    rel_states_chunks: list[np.ndarray] = []
    rel_episode_chunks: list[np.ndarray] = []

    n_rows = frames_table.count_rows()
    if n_rows > 0 and (present_numeric_keys or compute_relative):
        feature_shapes = {
            key: tuple(features[key].get("shape") or ())
            for key in {*present_numeric_keys, *([ACTION, OBS_STATE] if compute_relative else ())}
        }
        perm = Permutation.identity(frames_table).select_columns(projected_cols).with_format("arrow")

        pending_ep: int | None = None
        pending_buffers: dict[str, list[np.ndarray]] = {k: [] for k in present_numeric_keys}
        completed_episodes: set[int] = set()

        def _flush_pending() -> None:
            nonlocal pending_ep
            if pending_ep is None:
                return
            episode_data: dict[str, list[str] | np.ndarray] = {
                key: (chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0))
                for key, chunks in pending_buffers.items()
                if chunks
            }
            if episode_data:
                all_episode_stats.append(compute_episode_stats(episode_data, features_to_compute))
            completed_episodes.add(pending_ep)
            for chunks in pending_buffers.values():
                chunks.clear()
            pending_ep = None

        for batch in perm.iter(_STATS_BATCH_SIZE):
            if batch.num_rows == 0:
                continue
            ep_indices = _unpack_numeric_column(
                batch.column(ep_col), key="episode_index", expected_shape=()
            ).reshape(-1)

            unpacked: dict[str, np.ndarray] = {}
            for key in present_numeric_keys:
                unpacked[key] = _unpack_numeric_column(
                    batch.column(to_lance_column(key)),
                    key=key,
                    expected_shape=feature_shapes[key],
                )

            if compute_relative:
                action_arr = (
                    unpacked[ACTION]
                    if ACTION in unpacked
                    else _unpack_numeric_column(
                        batch.column(action_col), key=ACTION, expected_shape=feature_shapes[ACTION]
                    )
                )
                state_arr = (
                    unpacked[OBS_STATE]
                    if OBS_STATE in unpacked
                    else _unpack_numeric_column(
                        batch.column(state_col), key=OBS_STATE, expected_shape=feature_shapes[OBS_STATE]
                    )
                )
                rel_actions_chunks.append(action_arr.astype(np.float32, copy=False))
                rel_states_chunks.append(state_arr.astype(np.float32, copy=False))
                rel_episode_chunks.append(ep_indices)

            if present_numeric_keys:
                change_points = np.flatnonzero(ep_indices[1:] != ep_indices[:-1]) + 1
                boundaries = (0, *change_points.tolist(), len(ep_indices))
                for start, end in itertools.pairwise(boundaries):
                    ep_id = int(ep_indices[start])
                    if pending_ep is not None and ep_id != pending_ep:
                        _flush_pending()
                    if ep_id in completed_episodes:
                        raise ValueError(
                            f"Episode {ep_id} is not contiguous in '{FRAMES_TABLE}' table; "
                            "cannot stream episode statistics."
                        )
                    pending_ep = ep_id
                    for key in present_numeric_keys:
                        pending_buffers[key].append(unpacked[key][start:end])

        _flush_pending()

    relative_action_stats = None
    if compute_relative:
        action_dim = features[ACTION]["shape"][0]
        state_dim = features[OBS_STATE]["shape"][0]
        all_actions = (
            np.concatenate(rel_actions_chunks, axis=0)
            if rel_actions_chunks
            else np.empty((0, action_dim), dtype=np.float32)
        )
        all_states = (
            np.concatenate(rel_states_chunks, axis=0)
            if rel_states_chunks
            else np.empty((0, state_dim), dtype=np.float32)
        )
        all_episode_indices = (
            np.concatenate(rel_episode_chunks, axis=0)
            if rel_episode_chunks
            else np.empty((0,), dtype=np.int64)
        )
        relative_action_stats = compute_relative_action_stats_from_arrays(
            all_actions=all_actions,
            all_states=all_states,
            episode_indices=all_episode_indices,
            features=features,
            chunk_size=chunk_size,
            exclude_joints=relative_exclude_joints,
            num_workers=num_workers,
        )

    if numeric_keys and not all_episode_stats and relative_action_stats is None:
        logger.warning("No episode stats computed")
        return dataset

    new_stats = aggregate_stats(all_episode_stats) if all_episode_stats else {}

    if relative_action_stats is not None:
        new_stats[ACTION] = relative_action_stats

    # Merge: keep existing stats for features we didn't recompute
    if dataset.meta.stats:
        for key, value in dataset.meta.stats.items():
            if key not in new_stats:
                new_stats[key] = value

    serialized_stats = serialize_dict(cast(dict[str, Any], new_stats))
    stats_bytes = json.dumps(serialized_stats, indent=4, ensure_ascii=False).encode("utf-8")

    if is_remote_uri(db_uri):
        meta_table = _open_meta_table(db)
        new_version = _upsert_meta_file(meta_table, _META_STATS_REL_PATH, stats_bytes)
        new_local_root = _remote_cache_root(
            db_uri, reader._storage_options, reader._revision, meta_version=new_version
        )
        _materialize_meta(db, new_local_root, table=meta_table)
        dataset.meta.root = new_local_root
        dataset.root = new_local_root
    else:
        if (local_root / f"{META_TABLE}.lance").exists():
            meta_table = _open_meta_table(db)
            _upsert_meta_file(meta_table, _META_STATS_REL_PATH, stats_bytes)
        write_stats(new_stats, local_root)

    dataset.meta.stats = new_stats
    logger.info("Lance stats recomputed successfully")
    return dataset


# The class lerobot.datasets.storage instantiates for storage_format "lance".
DATASET_READER = LanceDatasetReader
