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

"""mcap storage backend for :class:`~lerobot.datasets.lerobot_dataset.LeRobotDataset`.

Serves datasets whose ``meta/info.json`` declares ``"storage_format": "mcap"``: one
``.mcap`` file per episode holds every feature as a per-message channel, next to the
standard ``meta/`` directory. mcap is async and per-message-timestamped — there is no
shared fixed-fps grid the way there is in the default parquet/mp4 or lance formats.

The alignment between mcap's real message timestamps and LeRobot's fixed ``fps`` grid
is resolved once, at conversion time (see :mod:`lerobot.datasets.mcap_convert`), and
stored as extra ``meta/episodes`` columns: a sorted ``log_time_ns`` array per channel
per episode (:func:`lerobot.datasets.mcap_utils.log_time_column`) and one
``episode_start_time_ns`` per episode (the grid's time origin). The reader never
rebuilds this index — it only ever reads it back from already-loaded Arrow columns
(see :meth:`McapDatasetReader.__init__`), mirroring how the lance backend's
``kf_indices``/``kf_positions`` byte-index is built once by the converter and only
ever read by :class:`~lerobot.datasets.lance_backend.LanceDatasetReader`.

Everything here is an implementation detail of the ``"mcap"`` storage format; the
public entry point is ``LeRobotDataset`` (see :mod:`lerobot.datasets.storage`).
"""

from __future__ import annotations

import base64
import contextlib
import functools
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import av
import numpy as np
import torch
from numpy.typing import DTypeLike

from lerobot.configs.video import DEFAULT_DEPTH_UNIT
from lerobot.utils.import_utils import (
    _mcap_available,
    _mcap_protobuf_available,
    get_safe_default_video_backend,
    require_package,
)

from .dataset_metadata import LeRobotDatasetMetadata
from .dataset_reader import BaseDatasetReader
from .feature_utils import check_delta_timestamps, get_delta_indices
from .io_utils import load_image_as_numpy

# Re-exported: storage.py resolves localize_root on this module.
from .mcap_utils import (  # noqa: F401
    EPISODE_START_TIME_COLUMN,
    MCAP_CHUNK_INDEX_COLUMN,
    MCAP_FILE_INDEX_COLUMN,
    episode_mcap_path,
    keyframe_index_column,
    load_topic_map,
    localize_root,
    log_time_column,
    mux_and_decode_by_position,
    mux_and_decode_by_position_torchcodec,
    topic_for_key,
    unpack_tensor,
)
from .utils import resolve_episode_indices
from .video_utils import FrameTimestampError

if TYPE_CHECKING or _mcap_available:
    from mcap.reader import make_reader
    from mcap.records import Schema
if TYPE_CHECKING or _mcap_protobuf_available:
    from mcap_protobuf.decoder import DecoderFactory

# Administrative columns that are pure functions of (episode metadata, grid index) —
# they're never stored as mcap messages, just computed on read (see _build_item).
_COMPUTED_KEYS = ("timestamp", "frame_index", "episode_index", "index")

# meta/episodes columns every mcap dataset must carry, checked up front with a clear
# error -- mirrors how the lance backend validates its own VIDEO_INDEX_COLUMNS/video
# files instead of letting a missing column surface as a raw pyarrow KeyError.
_REQUIRED_EPISODE_COLUMNS = (
    "dataset_from_index",
    "dataset_to_index",
    EPISODE_START_TIME_COLUMN,
    MCAP_CHUNK_INDEX_COLUMN,
    MCAP_FILE_INDEX_COLUMN,
)


class _GopFrameLRU:
    """Per-worker LRU of decoded GOP video frames, keyed by ``(episode_index, key,
    message log_time_ns)`` and bounded by total byte size (mirrors the lance backend's
    ``_VideoDecoderLRU``, adapted to cache decoded frames directly rather than open
    decoder handles: ``_decode_messages_muxed`` already decodes every frame in a
    window in one pass, so the only thing missing was persisting that output across
    calls instead of discarding it).

    This matters most for real recordings shorter than the encoder's keyframe interval
    (confirmed empirically on Labelbox/robotics-datasets: a 5s episode has exactly ONE
    keyframe for its ~140 frames, well under x265's observed 250-frame max interval).
    For a B-frame channel that forces every query's decode range to
    ``[preceding keyframe, next keyframe)`` -- with no second keyframe in the episode,
    that range is the ENTIRE remaining episode. Without this cache, a shuffled
    single-item DataLoader (batch_size=1, the realistic worst case) would re-decode
    that whole episode from scratch for every sample, confirmed to cost ~78s/item on
    real 1920x1080 content -- a ~390x slowdown against the default format's ~0.2s/item.
    With it, only the first sample touching a given (episode, key) pays that cost;
    every later sample into the same episode is a pure dict lookup.
    """

    def __init__(self, byte_budget: int):
        self.byte_budget = byte_budget
        self._items: OrderedDict[tuple[int, str, int], tuple[np.ndarray, int]] = OrderedDict()
        self._total_bytes = 0

    def __contains__(self, key: tuple[int, str, int]) -> bool:
        return key in self._items

    def get(self, key: tuple[int, str, int]) -> np.ndarray:
        self._items.move_to_end(key)
        return self._items[key][0]

    def put(self, key: tuple[int, str, int], frame: np.ndarray) -> None:
        nbytes = frame.nbytes
        if key in self._items:
            self._total_bytes -= self._items[key][1]
        self._items[key] = (frame, nbytes)
        self._items.move_to_end(key)
        self._total_bytes += nbytes
        while len(self._items) > 1 and self._total_bytes > self.byte_budget:
            _, (_, evicted_bytes) = self._items.popitem(last=False)
            self._total_bytes -= evicted_bytes


# Floor for _default_gop_frame_cache_bytes -- keeps _GopFrameLRU's eviction loop sane
# (and gives a tiny bit of headroom for numpy/dict overhead beyond raw pixel bytes) on
# a dataset with trivially small episodes; irrelevant once real per-episode sizes dominate.
_MIN_GOP_FRAME_CACHE_BYTES = 64 << 20  # 64MB

# How far above the served episodes' own combined working set to size the cache: a
# pure 1.0x bound of the SUM (not just one episode) is already sufficient to avoid any
# inter-episode eviction at all, but leaves zero room for numpy/dict bookkeeping
# overhead. 1.3x is cheap insurance for that, without reintroducing the old failure
# mode of guessing an absolute size unrelated to the dataset's own shape.
_GOP_FRAME_CACHE_MARGIN = 1.3

# Upper bound regardless of how large the dataset's combined working set computes to --
# without this, a dataset with many episodes would compute an unbounded, unusable cache
# size. Datasets whose served episodes exceed this will still see SOME cross-episode
# eviction (not a correctness issue, just reduced locality) -- an explicit
# gop_frame_cache_bytes override is the way to raise this for a specific workload.
_GOP_FRAME_CACHE_CEILING_BYTES = 24 << 30  # 24GB/worker


def _default_gop_frame_cache_bytes(
    log_time_ns: dict[str, list[np.ndarray]], frame_bytes: dict[str, int], episode_indices: Iterable[int]
) -> int:
    """The per-worker cache budget needed to hold EVERY served episode's decoded frames
    across every GOP-encoded video key at once, with headroom (see
    ``_GOP_FRAME_CACHE_MARGIN``), capped at ``_GOP_FRAME_CACHE_CEILING_BYTES`` --
    computed from the dataset's own per-episode frame counts (``log_time_ns``) and
    per-key frame byte sizes (``frame_bytes``), not guessed.

    Sizing for only the LARGEST single episode (an earlier version of this function)
    is NOT enough: a batch_size greater than 1 can need frames from several episodes
    live within the SAME ``get_items()`` call whenever batch_size is large relative to
    the dataset's total frame count (confirmed empirically: batch_size=32 against a
    3-episode, ~430-frame dataset touches most of the dataset within a handful of
    batches), causing real inter-episode eviction even though no single query ever asks
    for more than it needs. Summing every served episode's working set is what actually
    guarantees zero eviction, for datasets small enough that this sum stays under the
    ceiling -- which is also why this is capped: for a dataset with many episodes,
    summing all of them would be an unbounded, unusable cache size, so eviction becomes
    an accepted tradeoff there rather than something this default tries to eliminate.

    Scales correctly for whatever a given dataset's shape actually is (more cameras,
    higher resolution, more or fewer frames per episode, more or fewer episodes)
    instead of a constant tuned to one benchmark, which was confirmed to go wrong in
    multiple directions when datasets differ: too small defeats the cache outright
    (back to re-decoding whole episodes repeatedly, or thrashing between episodes);
    too large multiplies badly once several DataLoader workers each get their own copy,
    risking OOM on constrained instances.
    """
    if not frame_bytes:
        return 0
    total_bytes = sum(
        sum(len(log_time_ns[key][ep_idx]) * nbytes for key, nbytes in frame_bytes.items())
        for ep_idx in episode_indices
    )
    return min(int(total_bytes * _GOP_FRAME_CACHE_MARGIN), _GOP_FRAME_CACHE_CEILING_BYTES)


def _frame_to_uint8_chw(frame: av.VideoFrame) -> np.ndarray:
    """``av.VideoFrame`` -> channel-first uint8 numpy array (the compact, cacheable
    form -- see ``_GopFrameLRU``: a training reader's ``return_uint8=False`` would
    otherwise cache 4-byte-per-channel float32 frames, quartering how much decoded
    video fits in the same byte budget for no benefit, since the dtype/normalization
    conversion below is cheap and exact either way)."""
    return np.transpose(frame.to_ndarray(format="rgb24"), (2, 0, 1))


def _convert_frame_dtype(array_uint8_chw: np.ndarray, dtype: DTypeLike) -> np.ndarray:
    """Apply the reader's output dtype/scaling to an already-decoded uint8 frame,
    matching ``load_image_as_numpy``'s RGB layout/scaling exactly -- bit-identical to
    converting straight from the decoded frame, just deferred so the cache can hold the
    compact uint8 form regardless of what dtype callers ultimately want."""
    array: np.ndarray = array_uint8_chw.astype(dtype)
    if np.issubdtype(dtype, np.floating):
        array /= 255.0
    return array


def _resolve_field_path(msg: Any, path: str) -> float:
    """Dotted attribute path into a decoded foreign (e.g. protobuf) message object --
    see ``ChannelSpec.field_paths``, which fixes the order these get concatenated in."""
    return functools.reduce(getattr, path.split("."), msg)


class McapDatasetReader(BaseDatasetReader):
    """Dataset reader serving mcap-formatted LeRobot datasets.

    Instantiated by :class:`LeRobotDataset` through the reader lookup table
    (see :mod:`lerobot.datasets.storage`); returns the same item dicts as the
    default parquet/mp4 pipeline.

    Args:
        meta: Already-loaded dataset metadata (never rebuilt or mutated here).
        root: Local dir with ``meta/`` and per-episode ``.mcap`` files under ``data/``.
        episodes: Episode indices to select. ``None`` means all.
        features: Feature keys to actually fetch/decode. ``None`` (the default) means
            every feature the dataset declares, matching today's behavior. Administrative
            columns (``timestamp``, ``frame_index``, ``episode_index``, ``index``,
            ``task``/``task_index``) are always returned regardless of this list -- it
            only restricts tabular and video *data* features. Narrowing this is a real
            read-time saving, not just less post-processing: a key left out never gets
            fetched or decoded at all, so e.g. requesting only one of several cameras
            means the other cameras' chunks are never touched (see
            ``_decode_gop_episode``'s cross-camera merged fetch -- fewer keys needed
            means fewer, smaller merged windows to begin with).
        image_transforms: Optional torchvision v2 transform for camera frames.
        delta_timestamps: Feature key -> relative timestamp offsets (seconds), as
            in :class:`LeRobotDataset`.
        tolerance_s: Timestamp synchronization tolerance in seconds.
        revision: Accepted for constructor-contract uniformity; unused (local-disk only, v1).
        return_uint8: Return RGB frames as raw uint8 instead of normalized float32.
        depth_output_unit: Accepted for constructor-contract uniformity; unused
            (depth features are not supported in v1).
        token: Accepted for constructor-contract uniformity; unused (local-disk only, v1).
        video_backend: GOP-encoded video decode backend, ``"pyav"`` or ``"torchcodec"``.
            Defaults to whatever :func:`get_safe_default_video_backend` picks (torchcodec
            when usable on this platform, otherwise pyav), the same default the default
            format's own reader uses. Both backends decode through the identical muxed,
            SEI-stripped in-memory container (see ``mux_and_decode_by_position`` /
            ``mux_and_decode_by_position_torchcodec``) and recover the same frame content;
            this only picks which library actually runs the decode.
        decode_pool_size: Max threads used to fetch/decode messages per batch.
        gop_frame_cache_bytes: Byte budget for the per-worker decoded-GOP-frame LRU
            (see ``_GopFrameLRU``), each DataLoader worker gets its own. Left as
            ``None`` (the default), it's computed from the dataset itself (see
            ``_default_gop_frame_cache_bytes``): enough to hold one full episode's
            decoded frames across every GOP-encoded video key at once, with headroom,
            not a size guessed independently of the dataset's own shape. Frames are
            cached as compact uint8 regardless of ``return_uint8``. Pass an explicit
            value to override -- e.g. to trade some cross-episode locality for a
            smaller footprint under many parallel workers (each gets its own budget,
            so total memory scales with worker count) on a memory-constrained
            instance. Irrelevant for datasets with no GOP-encoded video channels.
    """

    def __init__(
        self,
        meta: LeRobotDatasetMetadata,
        root: str | Path | None = None,
        episodes: list[int] | None = None,
        features: list[str] | None = None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[str, list[float]] | None = None,
        tolerance_s: float = 1e-4,
        revision: str | None = None,
        return_uint8: bool = False,
        depth_output_unit: str = DEFAULT_DEPTH_UNIT,
        token: str | bool | None = None,
        video_backend: str | None = None,
        decode_pool_size: int | None = None,
        gop_frame_cache_bytes: int | None = None,
    ):
        require_package("mcap", extra="mcap")
        self.meta = meta
        self.root = Path(root) if root is not None else meta.root
        self.tolerance_s = tolerance_s
        self.return_uint8 = return_uint8
        self._video_backend = video_backend if video_backend else get_safe_default_video_backend()
        if self._video_backend not in ("pyav", "torchcodec"):
            raise ValueError(f"video_backend must be 'pyav' or 'torchcodec', got {self._video_backend!r}.")
        self.set_image_transforms(image_transforms)
        self._decode_pool_size = decode_pool_size or 16
        # gop_frame_cache_bytes itself is resolved further down, once per-episode frame
        # counts and per-key frame shapes are loaded (see _default_gop_frame_cache_bytes).

        if self.meta.image_keys:
            raise NotImplementedError(
                f"Image-backed features are not supported by the mcap backend: {self.meta.image_keys}. "
                "Re-encode them as video (dtype='video')."
            )
        if self.meta.depth_keys:
            raise NotImplementedError(
                f"Depth features are not supported by the mcap backend yet: {self.meta.depth_keys}."
            )

        self._selected_features: set[str] | None = None
        if features is not None:
            unknown = set(features) - set(self.meta.features)
            if unknown:
                raise ValueError(
                    f"Unknown feature key(s) {sorted(unknown)}; available: {sorted(self.meta.features)}."
                )
            self._selected_features = set(features)

        self.episodes = resolve_episode_indices(episodes, meta.total_episodes)
        if self.episodes is not None and not self.episodes:
            raise ValueError("None of the requested episodes are in the dataset.")

        missing_columns = [c for c in _REQUIRED_EPISODE_COLUMNS if c not in self.meta.episodes.column_names]
        if missing_columns:
            raise ValueError(
                f"meta/episodes is missing column(s) required by the mcap reader: {missing_columns}. "
                "Re-convert the dataset with a converter that writes the mcap sync index (see "
                "lerobot.datasets.mcap_convert.convert_lerobot_dataset_to_mcap / ingest_mcap_episodes), "
                "or confirm storage_format='mcap' is correct for this dataset."
            )

        if self._selected_features is not None and delta_timestamps is not None:
            excluded = set(delta_timestamps) - self._selected_features - set(_COMPUTED_KEYS)
            if excluded:
                raise ValueError(
                    f"delta_timestamps references feature(s) {sorted(excluded)} not in `features`; "
                    "add them to `features` or drop them from delta_timestamps."
                )

        self.delta_indices = None
        if delta_timestamps is not None:
            check_delta_timestamps(delta_timestamps, self.meta.fps, tolerance_s)
            self.delta_indices = get_delta_indices(delta_timestamps, self.meta.fps)

        self._ep_from = self._episode_numpy("dataset_from_index", np.int64)
        self._ep_to = self._episode_numpy("dataset_to_index", np.int64)
        if len(self._ep_from) and (
            int(self._ep_from[0]) != 0
            or int(self._ep_to[-1]) != self.meta.total_frames
            or (self._ep_from[1:] != self._ep_to[:-1]).any()
        ):
            raise ValueError(
                "Episode boundaries in meta do not tile [0, total_frames) contiguously; "
                "the dataset metadata is inconsistent."
            )
        self._episode_start_ns = self._episode_numpy(EPISODE_START_TIME_COLUMN, np.int64)
        self._mcap_chunk = self._episode_numpy(MCAP_CHUNK_INDEX_COLUMN, np.int64)
        self._mcap_file = self._episode_numpy(MCAP_FILE_INDEX_COLUMN, np.int64)

        # Mirrors the lance backend's "videos table is missing N file(s) referenced by
        # episode metadata" check -- only for the episodes actually selected, so a
        # filtered `episodes=[...]` subset doesn't require every episode's file to exist.
        episodes_to_check = self.episodes if self.episodes is not None else range(self.meta.total_episodes)
        missing_files = [
            (ep_idx, path)
            for ep_idx in episodes_to_check
            if not (
                path := episode_mcap_path(
                    self.root, int(self._mcap_chunk[ep_idx]), int(self._mcap_file[ep_idx])
                )
            ).exists()
        ]
        if missing_files:
            ep_idx, path = missing_files[0]
            raise FileNotFoundError(
                f"{len(missing_files)} episode mcap file(s) referenced by episode metadata are missing "
                f"on disk, e.g. episode {ep_idx} -> {path}. The dataset is incomplete or was converted "
                "against a different root."
            )

        self._rel_to_abs: np.ndarray | None
        self._absolute_to_relative_idx: dict[int, int] | None
        if self.episodes is not None:
            self._rel_to_abs = np.concatenate(
                [np.arange(self._ep_from[ep], self._ep_to[ep]) for ep in sorted(self.episodes)]
            )
            self._absolute_to_relative_idx = {
                int(abs_idx): rel_idx for rel_idx, abs_idx in enumerate(self._rel_to_abs)
            }
        else:
            self._rel_to_abs = None
            self._absolute_to_relative_idx = None

        self._task_names = list(self.meta.tasks.index)

        # task_index is usually a real per-message channel (multi-task-per-episode
        # recordings, e.g. from convert_lerobot_dataset_to_mcap). Raw external ingestion
        # (mcap_convert.ingest_mcap_episodes) instead stores one constant task_index per
        # episode -- there's no native "task label" topic in a robot's own recording --
        # as a plain int column, and _build_item treats it like frame_index/timestamp.
        self._task_index_is_channel = log_time_column("task_index") in self.meta.episodes.column_names
        if not self._task_index_is_channel:
            self._task_index_per_episode = self._episode_numpy("task_index", np.int64)

        # `_selected_features` (None = everything) only restricts actual data features --
        # task_index is force-included whenever it's a real channel regardless of the
        # user's list, since _build_item unconditionally derives item["task"] from it.
        def _wanted(key: str) -> bool:
            return (
                self._selected_features is None
                or key in self._selected_features
                or (key == "task_index" and self._task_index_is_channel)
            )

        self._tabular_keys = [
            key
            for key in self.meta.features
            if key not in _COMPUTED_KEYS
            and key not in self.meta.video_keys
            and key not in self.meta.image_keys
            and (key != "task_index" or self._task_index_is_channel)
            and _wanted(key)
        ]
        self._video_keys = [key for key in self.meta.video_keys if _wanted(key)]
        self._stored_keys = self._tabular_keys + self._video_keys
        # A declared shape of (1,) means "scalar-per-frame" throughout this codebase
        # (get_hf_features_from_features maps it to datasets.Value, not a length-1
        # sequence) -- store () so packed/decoded values round-trip as 0-dim tensors,
        # matching what the default/lance readers produce for the same features.
        self._feature_shapes = {
            key: ()
            if tuple(self.meta.features[key].get("shape") or ()) == (1,)
            else tuple(self.meta.features[key].get("shape") or ())
            for key in self._tabular_keys
        }
        self._np_dtypes = {key: np.dtype(self.meta.features[key]["dtype"]) for key in self._tabular_keys}
        topic_map = load_topic_map(self.root)
        self._topics = {key: topic_map.get(key, topic_for_key(key)) for key in self._stored_keys}
        self._key_for_topic = {topic: key for key, topic in self._topics.items()}

        # A video key whose feature dict carries "video_codec" stores a continuous
        # GOP-compressed bitstream (e.g. foxglove.CompressedVideo-style messages) rather
        # than the default independently-decodable image bytes per message (PNG/JPEG) --
        # see mcap_convert.ChannelSpec.codec. Decoding one such frame means replaying
        # every packet back to its preceding keyframe (see _decode_gop_episode below).
        self._gop_codec: dict[str, str] = {
            key: codec
            for key in self._video_keys
            if (codec := self.meta.features[key].get("video_codec")) is not None
        }
        # A GOP channel known to contain B-frames (set once by the converter, see
        # mcap_convert.build_gop_time_and_keyframe_index) needs decoder-side reordering,
        # which the fast bare-Packet-per-message path can't provide -- it feeds packets
        # to the decoder one at a time assuming output order matches input order, which
        # is false for B-frames (confirmed empirically: it both drops frames and
        # misorders the rest). Such a channel is instead decoded through a real
        # container (see _decode_messages_muxed), mirroring how the lance backend
        # always decodes through a real mp4 container rather than bare packets. Channels
        # without B-frames keep the cheaper bare-Packet path unchanged.
        self._gop_has_bframes: dict[str, bool] = {
            key: bool(self.meta.features[key].get("video_has_bframes", False)) for key in self._gop_codec
        }

        # A tabular key whose feature dict carries "codec" stores a foreign message
        # encoding (e.g. a vendor's native protobuf topic, ingested byte-for-byte via
        # ChannelSpec(kind="tabular", codec=...) -- see mcap_convert.ingest_mcap_episodes)
        # rather than LeRobot's own packed-tensor bytes. Decoding it happens here, at read
        # time, never at convert time -- see _decode_message below.
        self._tabular_codec: dict[str, str] = {
            key: codec
            for key in self._tabular_keys
            if (codec := self.meta.features[key].get("codec")) is not None
        }
        self._tabular_decoders: dict[str, Callable[[bytes], Any]] = {}
        self._tabular_field_paths: dict[str, list[str]] = {}
        if self._tabular_codec:
            require_package("mcap-protobuf-support", extra="mcap", import_name="mcap_protobuf")
            factory = DecoderFactory()
            # DecoderFactory caches the generated message class by schema.id (not by
            # schema content) -- a shared factory across multiple tabular-codec keys
            # needs a distinct id per key, or the second key's decoder_for call would
            # hit the first key's cache entry and decode as the wrong message type.
            for schema_id, key in enumerate(self._tabular_codec, start=1):
                ft = self.meta.features[key]
                schema = Schema(
                    id=schema_id,
                    data=base64.b64decode(ft["schema_data"]),
                    encoding=ft["schema_encoding"],
                    name=ft["schema_name"],
                )
                self._tabular_decoders[key] = factory.decoder_for(ft["schema_encoding"], schema)
                self._tabular_field_paths[key] = ft["field_paths"]

        # Mirrors the lance backend's "videos table is missing byte-index columns... Re-convert
        # the dataset with a converter that writes {VIDEO_INDEX_COLUMNS}" check: the sync-index
        # column is this format's equivalent load-bearing, converter-computed data. GOP-encoded
        # video keys additionally need their keyframe-position column (this format's analogue of
        # the lance backend's kf_indices/kf_positions).
        missing_log_time_columns = [
            col
            for key in self._stored_keys
            if (col := log_time_column(key)) not in self.meta.episodes.column_names
        ] + [
            col
            for key in self._gop_codec
            if (col := keyframe_index_column(key)) not in self.meta.episodes.column_names
        ]
        if missing_log_time_columns:
            raise ValueError(
                f"meta/episodes is missing {len(missing_log_time_columns)} sync-index column(s) required "
                f"by the mcap reader: {missing_log_time_columns}. Re-convert the dataset with a converter "
                "that writes these columns (see lerobot.datasets.mcap_convert)."
            )

        # Per-episode sorted log_time_ns array for each stored key: self._log_time_ns[key][ep_idx].
        # Plain numpy arrays fetched from meta.episodes (already in RAM, no I/O) -- unlike lance's
        # open table handles, these are picklable as-is, so no _ensure_open()/__getstate__ dance
        # is needed for them; only the thread pool needs that treatment (see below).
        self._log_time_ns: dict[str, list[np.ndarray]] = {
            key: [
                np.asarray(ep_times, dtype=np.int64) for ep_times in self.meta.episodes[log_time_column(key)]
            ]
            for key in self._stored_keys
        }
        self._kf_positions: dict[str, list[np.ndarray]] = {
            key: [
                np.asarray(ep_kf, dtype=np.int64) for ep_kf in self.meta.episodes[keyframe_index_column(key)]
            ]
            for key in self._gop_codec
        }

        if gop_frame_cache_bytes is None:
            frame_bytes = {key: int(np.prod(self.meta.features[key]["shape"])) for key in self._gop_codec}
            episode_indices = self.episodes if self.episodes is not None else range(self.meta.total_episodes)
            gop_frame_cache_bytes = max(
                _default_gop_frame_cache_bytes(self._log_time_ns, frame_bytes, episode_indices),
                _MIN_GOP_FRAME_CACHE_BYTES,
            )
        self._gop_frame_cache = _GopFrameLRU(gop_frame_cache_bytes)

        self._decode_pool: ThreadPoolExecutor | None = None

    def _episode_numpy(self, name: str, dtype: type[np.generic]) -> np.ndarray:
        column = self.meta.episodes.data.column(name).to_numpy(zero_copy_only=False)
        return column.astype(dtype, copy=False)

    def _ensure_open(self) -> None:
        if self._decode_pool is None:
            self._decode_pool = ThreadPoolExecutor(max_workers=self._decode_pool_size)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_decode_pool"] = None
        # Mirrors the lance backend's own __getstate__: each DataLoader worker gets a
        # fresh, empty cache (same budget) rather than inheriting -- and having to
        # pickle -- whatever the main process happened to have decoded so far.
        state["_gop_frame_cache"] = _GopFrameLRU(self._gop_frame_cache.byte_budget)
        return state

    def close(self) -> None:
        """Shut down worker threads and drop the decoded-GOP-frame cache; reads reopen
        lazily. Dropping the cache here (not just in __getstate__) matters because the
        thread pool's own submitted closures reference ``self`` -- a reference cycle the
        refcounting collector can't break on its own -- so without an explicit close(),
        a reader holding gigabytes of cached frames can outlive its last external
        reference until the next cyclic-GC pass, confirmed to matter when several mcap
        datasets are opened in sequence within one process (e.g. a benchmark comparing
        multiple dataset variants)."""
        if self._decode_pool is not None:
            self._decode_pool.shutdown(wait=False, cancel_futures=True)
            self._decode_pool = None
        self._gop_frame_cache = _GopFrameLRU(self._gop_frame_cache.byte_budget)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    @property
    def num_frames(self) -> int:
        return len(self._rel_to_abs) if self._rel_to_abs is not None else self.meta.total_frames

    @property
    def num_episodes(self) -> int:
        return len(self.episodes) if self.episodes is not None else self.meta.total_episodes

    @property
    def absolute_to_relative_idx(self) -> dict[int, int] | None:
        return self._absolute_to_relative_idx

    def get_item(self, idx: int) -> dict:
        return self.get_items([idx])[0]

    def get_items(self, indices: list[int]) -> list[dict]:
        """Batched fetch: one message scan per episode touched, deduplicated across the batch."""
        self._ensure_open()
        assert self._decode_pool is not None  # set by _ensure_open() above
        decode_pool = self._decode_pool
        plans = self._plan_batch(indices)

        # 1. Union, per episode and key, of the grid positions the whole batch needs.
        grid_needs: dict[int, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
        for plan in plans:
            ep_idx = plan["ep_idx"]
            for key in self._stored_keys:
                window = plan["windows"].get(key, [plan["abs_idx"]])
                grid_needs[ep_idx][key].update(window)

        # 2. Resolve each grid position to the nearest real message timestamp, enforcing tolerance.
        matched_ns: dict[int, dict[str, dict[int, int]]] = {}
        for ep_idx, per_key in grid_needs.items():
            matched_ns[ep_idx] = {}
            for key, grid_idxs in per_key.items():
                grid_arr = np.array(sorted(grid_idxs), dtype=np.int64)
                matched_ns[ep_idx][key] = self._match_targets(ep_idx, key, grid_arr)

        # 3. Fetch messages, one open file per episode touched (parallel across episodes).
        # GOP-encoded video keys are handled in a separate pass: decoding one target
        # message needs every packet back to its preceding keyframe replayed through a
        # single stateful CodecContext, not just that message's own bytes, so they're
        # fetched *and* decoded together in _decode_gop_episode rather than handed raw
        # bytes to _decode_message below.
        def _fetch(ep_idx: int) -> tuple[int, dict[str, dict[int, bytes]]]:
            keys_needed = {
                key: set(m.values()) for key, m in matched_ns[ep_idx].items() if key not in self._gop_codec
            }
            return ep_idx, self._fetch_episode_messages(ep_idx, keys_needed) if keys_needed else {}

        futures = [decode_pool.submit(_fetch, ep_idx) for ep_idx in grid_needs]
        raw_by_ep = dict(future.result() for future in futures)

        gop_decoded_by_ep: dict[int, dict[str, dict[int, np.ndarray]]] = {}
        if self._gop_codec:

            def _fetch_gop(ep_idx: int) -> tuple[int, dict[str, dict[int, np.ndarray]]]:
                keys_needed = {
                    key: ns_map for key, ns_map in matched_ns[ep_idx].items() if key in self._gop_codec
                }
                return ep_idx, self._decode_gop_episode(ep_idx, keys_needed) if keys_needed else {}

            gop_futures = [decode_pool.submit(_fetch_gop, ep_idx) for ep_idx in grid_needs]
            gop_decoded_by_ep = dict(future.result() for future in gop_futures)

        # 4. Decode each (grid position, key) exactly once, even if requested by several samples.
        decoded: dict[tuple[int, str], np.ndarray] = {}
        for ep_idx, per_key in grid_needs.items():
            for key, grid_idxs in per_key.items():
                grid_to_ns = matched_ns[ep_idx][key]
                if key in self._gop_codec:
                    frames_by_ns = gop_decoded_by_ep[ep_idx][key]
                    for grid_idx in grid_idxs:
                        decoded[(grid_idx, key)] = frames_by_ns[grid_to_ns[grid_idx]]
                else:
                    raw = raw_by_ep[ep_idx][key]
                    for grid_idx in grid_idxs:
                        decoded[(grid_idx, key)] = self._decode_message(key, raw[grid_to_ns[grid_idx]])

        items = [self._build_item(plan, decoded) for plan in plans]
        if self._image_transforms is not None:
            for item in items:
                for cam_key in self._video_keys:
                    item[cam_key] = self._image_transforms(item[cam_key])
        return items

    def _plan_batch(self, indices: list[int]) -> list[dict]:
        plans = []
        for idx in indices:
            abs_idx = self._resolve_abs_idx(idx)
            ep_idx = self._episode_index_for_abs_idx(abs_idx)
            start, end = self._episode_bounds(ep_idx)
            plan: dict[str, Any] = {
                "abs_idx": abs_idx,
                "ep_idx": ep_idx,
                "start": start,
                "windows": {},
                "padding": {},
            }
            if self.delta_indices is not None:
                for key, deltas in self.delta_indices.items():
                    window = [min(max(abs_idx + delta, start), end - 1) for delta in deltas]
                    plan["windows"][key] = window
                    plan["padding"][f"{key}_is_pad"] = torch.BoolTensor(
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
        return int(self._rel_to_abs[idx]) if self._rel_to_abs is not None else idx

    def _episode_index_for_abs_idx(self, abs_idx: int) -> int:
        return int(np.searchsorted(self._ep_from, abs_idx, side="right") - 1)

    def _episode_bounds(self, ep_idx: int) -> tuple[int, int]:
        return int(self._ep_from[ep_idx]), int(self._ep_to[ep_idx])

    def _match_targets(self, ep_idx: int, key: str, grid_idx: np.ndarray) -> dict[int, int]:
        """Nearest-message match: grid position -> real message log_time_ns, within tolerance_s."""
        fps = float(self.meta.fps)
        idx_within_episode = grid_idx - self._ep_from[ep_idx]
        target_ns = self._episode_start_ns[ep_idx] + np.round(idx_within_episode * (1e9 / fps)).astype(
            np.int64
        )

        arr = self._log_time_ns[key][ep_idx]
        if len(arr) == 0:
            raise FrameTimestampError(f"Channel '{key}' has no messages in episode {ep_idx}.")
        pos = np.searchsorted(arr, target_ns)
        right = arr[np.clip(pos, 0, len(arr) - 1)]
        left = arr[np.clip(pos - 1, 0, len(arr) - 1)]
        right_dist = np.abs(right - target_ns)
        left_dist = np.abs(target_ns - left)
        use_right = right_dist <= left_dist
        matched = np.where(use_right, right, left)
        distance_ns = np.where(use_right, right_dist, left_dist)

        tolerance_ns = self.tolerance_s * 1e9
        violations = distance_ns > tolerance_ns
        if violations.any():
            raise FrameTimestampError(
                f"Query timestamps violate tolerance_s={self.tolerance_s} for channel '{key}' "
                f"(episode {ep_idx}): requested grid frames {grid_idx[violations].tolist()}, "
                f"nearest real timestamps were {distance_ns[violations].tolist()} ns away."
            )
        return dict(zip(grid_idx.tolist(), matched.tolist(), strict=True))

    # Below this many wasted messages per needed message, a single combined scan across
    # every key is cheaper than paying per-call overhead for narrower, per-key clusters
    # (measured empirically: ~11 keys x separate calls cost more than scanning through a
    # dense/contiguous batch's small amount of genuine waste).
    _SCAN_WASTE_THRESHOLD = 3.0

    def _fetch_episode_messages(
        self, ep_idx: int, keys_needed: dict[str, set[int]]
    ) -> dict[str, dict[int, bytes]]:
        """Fetch every needed message from one episode's mcap file, one open file handle
        shared across every call this makes.

        Two strategies, chosen per batch from data already in RAM (no file I/O needed to
        decide): a dense/contiguous batch -- the common case -- gets ONE ``iter_messages``
        call across every key's combined range, exactly as cheap as before. A batch
        scattered across a long episode (e.g. ``shuffle=True`` on a dataset with few, long
        episodes) would force that single call to decompress and iterate through mostly
        wasted messages just to discard them, so instead the union of every key's needed
        timestamps is split into contiguous clusters (``_cluster_windows``) and each
        cluster is fetched with its own narrow, still-multi-topic call -- more calls, but
        each mostly used, letting the mcap chunk index skip the untouched middle instead
        of scanning through it.
        """
        path = episode_mcap_path(self.root, int(self._mcap_chunk[ep_idx]), int(self._mcap_file[ep_idx]))
        matched: dict[str, dict[int, bytes]] = {key: {} for key in keys_needed}
        all_ns = [ns for ns_set in keys_needed.values() for ns in ns_set]
        global_min, global_max = min(all_ns), max(all_ns)
        total_needed = sum(len(v) for v in keys_needed.values())
        total_if_combined = sum(
            self._messages_in_range(key, ep_idx, global_min, global_max) for key in keys_needed
        )

        with open(path, "rb") as f:
            reader = make_reader(f)
            if total_if_combined <= total_needed * self._SCAN_WASTE_THRESHOLD:
                topics = [self._topics[key] for key in keys_needed]
                for _schema, channel, message in reader.iter_messages(
                    topics=topics, start_time=global_min, end_time=global_max + 1, log_time_order=True
                ):
                    key = self._key_for_topic[channel.topic]
                    if message.log_time in keys_needed[key]:
                        matched[key][message.log_time] = message.data
            else:
                # Cluster the UNION of every key's needed timestamps together, not each
                # key separately: matched timestamps for different keys at the SAME
                # requested grid position land close in time (they're all near that
                # position's target_ns), so grouping across keys collapses a scattered
                # batch into ~one cluster per distinct grid position -- each serving
                # every key in one combined call -- instead of one cluster per
                # (key, point) pair, which was measured to multiply call count (and its
                # per-call overhead) by the number of keys for no benefit.
                sorted_ns = np.unique(np.array(all_ns, dtype=np.int64))
                min_period_ns = min(self._typical_period_ns(key, ep_idx) for key in keys_needed)
                topics = [self._topics[key] for key in keys_needed]
                for lo, hi in self._cluster_windows(sorted_ns, min_period_ns):
                    for _schema, channel, message in reader.iter_messages(
                        topics=topics, start_time=lo, end_time=hi + 1, log_time_order=True
                    ):
                        key = self._key_for_topic[channel.topic]
                        if message.log_time in keys_needed[key]:
                            matched[key][message.log_time] = message.data
        return matched

    def _messages_in_range(self, key: str, ep_idx: int, lo_ns: int, hi_ns: int) -> int:
        """How many real messages of `key` fall within [lo_ns, hi_ns] -- what a combined
        scan over that range would have to iterate through, computed from the in-memory
        log_time_ns index alone (no file I/O)."""
        arr = self._log_time_ns[key][ep_idx]
        lo = np.searchsorted(arr, lo_ns, side="left")
        hi = np.searchsorted(arr, hi_ns, side="right")
        return int(hi - lo)

    def _typical_period_ns(self, key: str, ep_idx: int) -> float:
        """Median inter-message gap for `key` in the whole episode (not just the
        requested subset -- that would be biased by however scattered the query is)."""
        arr = self._log_time_ns[key][ep_idx]
        if len(arr) < 2:
            return 1.0
        return float(np.median(np.diff(arr)))

    @staticmethod
    def _cluster_windows(
        sorted_ns: np.ndarray, typical_period_ns: float, max_gap_periods: float = 4.0
    ) -> list[tuple[int, int]]:
        """Split sorted timestamps into (start, end) windows, starting a new window
        wherever the gap to the next needed timestamp exceeds `max_gap_periods` times
        the channel's typical message spacing. A dense/contiguous run of requested
        timestamps -- gaps close to the channel's own rate -- always collapses to one
        window spanning all of them, exactly like the single-window scan this replaces.
        """
        if len(sorted_ns) == 0:
            return []
        if len(sorted_ns) == 1:
            return [(int(sorted_ns[0]), int(sorted_ns[0]))]
        threshold = max(typical_period_ns * max_gap_periods, 1.0)
        split_points = np.where(np.diff(sorted_ns) > threshold)[0] + 1
        return [(int(group[0]), int(group[-1])) for group in np.split(sorted_ns, split_points)]

    def _decode_message(self, key: str, data: bytes) -> np.ndarray:
        if key in self.meta.video_keys:
            return load_image_as_numpy(
                data, dtype=np.uint8 if self.return_uint8 else np.float32, is_depth=False
            )
        if key in self._tabular_codec:
            msg = self._tabular_decoders[key](data)
            # Each field_path may resolve to a scalar (e.g. "nanos") or a repeated field
            # (e.g. a 6-element "position") -- np.atleast_1d + concatenate treats both
            # uniformly, in field_paths order, without the caller needing to know which.
            parts = [
                np.atleast_1d(np.asarray(_resolve_field_path(msg, path), dtype=self._np_dtypes[key]))
                for path in self._tabular_field_paths[key]
            ]
            return np.concatenate(parts).reshape(self._feature_shapes[key])
        return unpack_tensor(data, self._np_dtypes[key], self._feature_shapes[key])

    def _decode_gop_episode(
        self, ep_idx: int, keys_needed: dict[str, dict[int, int]]
    ) -> dict[str, dict[int, np.ndarray]]:
        """GOP-stream counterpart of ``_fetch_episode_messages``: for each GOP-encoded
        video key, expands every requested grid position's matched message into a
        message-index range, merges overlapping ranges per key, and decodes each merged
        run through :meth:`_decode_messages_muxed`.

        A channel without B-frames needs only [preceding keyframe, target] -- the
        message-index analogue of the lance backend's ``_window_byte_range`` -- since a
        P-frame/I-frame-only GOP never references anything after the target. A channel
        with B-frames needs [preceding keyframe, NEXT keyframe) instead, exactly
        mirroring ``_window_byte_range``'s own "preceding keyframe to next keyframe": a
        B-frame can reference a later frame within the same closed GOP, which a range
        that stops at the target could cut off. That's the only difference between the
        two cases -- the decode mechanism itself is the same either way (see
        ``_decode_messages_muxed``'s docstring for why a bare, one-packet-at-a-time
        decode was tried and rejected even for the no-B-frame case).

        ``keys_needed`` maps key -> {grid position: matched message log_time_ns}, the
        same per-key mapping ``matched_ns`` already holds (unlike ``_fetch_episode_messages``,
        which only needs the target *set*, here the grid position is unused -- only the
        distinct target timestamps matter).

        Every target already present in ``self._gop_frame_cache`` is served without
        touching the file at all, and every frame a decode call produces (not just the
        ones this call needed) is cached before returning -- see ``_GopFrameLRU``'s
        docstring for why this is load-bearing, not an optional optimization: without
        it, a B-frame channel whose episode is shorter than the keyframe interval (a
        single keyframe for the whole episode, confirmed common on real recordings)
        would re-decode the entire remaining episode on every single-item query. The
        cache always holds the compact uint8 form regardless of ``self.return_uint8``
        (see ``_frame_to_uint8_chw``/``_convert_frame_dtype``) -- with a single keyframe
        spanning a whole multi-camera episode, caching float32 frames instead would
        quarter how many fit in the same byte budget (confirmed empirically: at 4
        cameras x ~140 full-HD frames, float32 caching blew well past a 4GB budget,
        causing eviction thrashing that silently defeated this cache entirely).

        Each key's own [lo_ns, hi_ns] decode window is computed exactly as before, one
        job per merged intra-key range -- but jobs from DIFFERENT keys (different
        cameras) whose windows overlap in time are then merged again, across keys, by
        :meth:`_merge_jobs_across_keys`, so a single multi-topic
        :meth:`_fetch_messages_multi_topic` call can satisfy every camera needing data
        out of the same stretch of the file. Without this second merge, synchronized
        cameras sharing the same physical mcap chunks (the common case once B's writer
        orders messages chronologically across channels) would each separately
        decompress those same chunks -- confirmed empirically on real Labelbox data: 586
        chunk decompressions for one ``ds[0]`` fetch against only 148 physical chunks in
        the file, a ~4x redundant-decompression factor matching its 4 camera channels.
        The actual per-camera decode (:meth:`_decode_messages_muxed`) is unchanged --
        same number of decode calls as before, each fed from a shared fetch instead of a
        solo one.
        """
        out_dtype = np.uint8 if self.return_uint8 else np.float32
        decoded: dict[str, dict[int, np.ndarray]] = {key: {} for key in keys_needed}

        # Phase 1 (per key, unchanged from before): serve cache hits, then compute this
        # key's own merged [lo_ns, hi_ns] decode windows -- one "job" per merged range.
        jobs: list[tuple[str, int, int]] = []
        for key, grid_to_ns in keys_needed.items():
            arr = self._log_time_ns[key][ep_idx]
            kf_positions = self._kf_positions[key][ep_idx]
            has_bframes = self._gop_has_bframes[key]
            target_ns = sorted(set(grid_to_ns.values()))

            # Serve whatever's already in the cache first (see _GopFrameLRU's
            # docstring) -- only genuine misses need a range computed and decoded.
            remaining_ns = []
            for ns in target_ns:
                cache_key = (ep_idx, key, ns)
                if cache_key in self._gop_frame_cache:
                    decoded[key][ns] = _convert_frame_dtype(self._gop_frame_cache.get(cache_key), out_dtype)
                else:
                    remaining_ns.append(ns)
            if not remaining_ns:
                continue

            ranges = []
            for ns in remaining_ns:
                target_idx = int(np.searchsorted(arr, ns))
                kf_pos = max(int(np.searchsorted(kf_positions, target_idx, side="right")) - 1, 0)
                lo_idx = int(kf_positions[kf_pos])
                if has_bframes:
                    next_kf_pos = kf_pos + 1
                    hi_idx = (
                        int(kf_positions[next_kf_pos]) - 1
                        if next_kf_pos < len(kf_positions)
                        else len(arr) - 1
                    )
                else:
                    hi_idx = target_idx
                ranges.append((lo_idx, hi_idx))
            for lo_idx, hi_idx in self._merge_index_ranges(ranges):
                jobs.append((key, int(arr[lo_idx]), int(arr[hi_idx])))

        if not jobs:
            return decoded

        # Phase 2: merge jobs ACROSS keys by time overlap (regardless of which camera
        # they came from), fetch each merged group once across every topic it covers,
        # then decode each original job separately from its own slice of that shared
        # fetch -- same decode granularity as before, shared fetch instead of solo.
        path = episode_mcap_path(self.root, int(self._mcap_chunk[ep_idx]), int(self._mcap_file[ep_idx]))
        with open(path, "rb") as f:
            reader = make_reader(f)
            for group_lo, group_hi, members in self._merge_jobs_across_keys(jobs):
                topics_in_group = sorted({self._topics[key] for key, _lo, _hi in members})
                by_topic = self._fetch_messages_multi_topic(reader, topics_in_group, group_lo, group_hi)
                for key, lo_ns, hi_ns in members:
                    topic = self._topics[key]
                    codec_name = self._gop_codec[key]
                    messages = [(t, d) for t, d in by_topic.get(topic, []) if lo_ns <= t <= hi_ns]
                    window = self._decode_messages_muxed(messages, codec_name)
                    # Cache EVERY frame the window decode produced, not just the ones
                    # this call needed: it was decoded either way, and a later sample
                    # landing elsewhere in the same window (very likely -- see
                    # _GopFrameLRU's docstring) gets it for free instead of re-decoding.
                    for ns, frame_uint8 in window.items():
                        self._gop_frame_cache.put((ep_idx, key, ns), frame_uint8)
                        decoded[key][ns] = _convert_frame_dtype(frame_uint8, out_dtype)
        return decoded

    @staticmethod
    def _merge_jobs_across_keys(
        jobs: list[tuple[str, int, int]],
    ) -> list[tuple[int, int, list[tuple[str, int, int]]]]:
        """Merge independent (key, lo_ns, hi_ns) decode jobs into shared time groups
        whenever their windows overlap, regardless of which key each job belongs to, so
        one combined multi-topic read can satisfy every job in a group instead of
        fetching once per job. Each original job is preserved verbatim inside its
        group's ``members`` list -- this only changes how the raw bytes feeding a job's
        decode are fetched, not which bytes it decodes."""
        ordered = sorted(jobs, key=lambda job: job[1])
        groups: list[tuple[int, int, list[tuple[str, int, int]]]] = []
        for job in ordered:
            lo, hi = job[1], job[2]
            if groups and lo <= groups[-1][1]:
                g_lo, g_hi, members = groups[-1]
                groups[-1] = (g_lo, max(g_hi, hi), [*members, job])
            else:
                groups.append((lo, hi, [job]))
        return groups

    @staticmethod
    def _fetch_messages_multi_topic(
        reader: Any, topics: list[str], lo_ns: int, hi_ns: int
    ) -> dict[str, list[tuple[int, bytes]]]:
        """One ``iter_messages`` call spanning every given topic over ``[lo_ns, hi_ns]``
        -- each physical mcap chunk overlapping that window gets decompressed once
        regardless of how many topics need data out of it, instead of once per topic.
        Messages come back time-ordered globally; appending into each topic's own
        bucket in that same order keeps each bucket time-ordered too, exactly matching
        what a solo single-topic fetch over the same window would have produced."""
        by_topic: dict[str, list[tuple[int, bytes]]] = {topic: [] for topic in topics}
        for _schema, channel, message in reader.iter_messages(
            topics=topics, start_time=lo_ns, end_time=hi_ns + 1, log_time_order=True
        ):
            by_topic[channel.topic].append((message.log_time, message.data))
        return by_topic

    def _decode_messages_muxed(
        self, messages: list[tuple[int, bytes]], codec_name: str
    ) -> dict[int, np.ndarray]:
        """Decode a time-ordered run of one camera's raw messages together through
        :func:`~lerobot.datasets.mcap_utils.mux_and_decode_by_position` -- the same
        real-container mux/demux technique ``build_gop_time_and_keyframe_index`` uses at
        ingest time (see its docstring for the full mechanism) -- then maps each decoded
        frame's recovered position back to the message, and so the exact ``log_time_ns``,
        it came from. Used for every GOP-encoded channel, B-frame or not: a bare,
        one-packet-at-a-time ``CodecContext.decode()`` was tried first and rejected even
        for the no-B-frame case, since it can raise outright on packets a real container
        decodes without issue (e.g. a standalone leading parameter-set packet -- see
        ``mux_and_decode_by_position``'s docstring) -- not just mis-handle B-frame
        reordering. The no-B-frame case still gets its performance win from the narrower
        [preceding keyframe, target] range ``_decode_gop_episode`` computes for it, not
        from a different decode mechanism.

        Always returns the compact uint8 form (see ``_frame_to_uint8_chw``) -- the caller
        caches this result directly, and converts to the reader's actual output dtype
        afterward (``_convert_frame_dtype``), whether served fresh or from the cache.

        Dispatches on ``self._video_backend``: ``mux_and_decode_by_position`` (pyav) or
        ``mux_and_decode_by_position_torchcodec`` -- see the latter's docstring for why
        swapping decode libraries here is safe (B-frame content is rejected at ingest, so
        there's no decoder-side reordering to recover from either way). The torchcodec
        path already returns channel-first uint8 arrays, so no ``_frame_to_uint8_chw``
        conversion step is needed for it.
        """
        message_log_times = [t for t, _d in messages]
        raw_messages = [d for _t, d in messages]
        if self._video_backend == "torchcodec":
            frames_by_position = mux_and_decode_by_position_torchcodec(raw_messages, codec_name)
            return {message_log_times[position]: frame for position, frame in frames_by_position.items()}
        frames_by_position = mux_and_decode_by_position(raw_messages, codec_name)
        return {
            message_log_times[position]: _frame_to_uint8_chw(frame)
            for position, frame in frames_by_position.items()
        }

    @staticmethod
    def _merge_index_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Merge overlapping/adjacent [lo, hi] message-index ranges, sorted by lo, so
        each contiguous run is replayed through the codec context exactly once."""
        merged: list[tuple[int, int]] = []
        for lo, hi in sorted(ranges):
            if merged and lo <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        return merged

    def _build_item(self, plan: dict, decoded: dict[tuple[int, str], np.ndarray]) -> dict:
        abs_idx, ep_idx, start = plan["abs_idx"], plan["ep_idx"], plan["start"]
        fps = self.meta.fps
        idx_within_episode = abs_idx - start

        item: dict = {
            "frame_index": torch.tensor(idx_within_episode),
            "episode_index": torch.tensor(ep_idx),
            "index": torch.tensor(abs_idx),
            "timestamp": torch.tensor(idx_within_episode / fps, dtype=torch.float32),
        }
        if not self._task_index_is_channel:
            item["task_index"] = torch.tensor(int(self._task_index_per_episode[ep_idx]))

        for key in self._tabular_keys:
            if key in plan["windows"]:
                window = plan["windows"][key]
                stacked = np.stack([decoded[(g, key)] for g in window])
                item[key] = torch.from_numpy(np.ascontiguousarray(stacked))
            else:
                # np.ascontiguousarray promotes 0-dim arrays to shape (1,) -- np.array(..)
                # (a copy) preserves rank, matching the default/lance readers' scalar shape
                # for administrative fields declared with shape (1,) (see _feature_shapes).
                item[key] = torch.from_numpy(np.array(decoded[(abs_idx, key)]))

        for key in self._video_keys:
            window = plan["windows"].get(key, [abs_idx])
            frames = torch.stack([torch.from_numpy(decoded[(g, key)]) for g in window])
            # Always squeeze dim 0, matching the default/lance readers: it only
            # collapses when the window has exactly one entry (no delta requested,
            # or a user-specified single-timestamp window) -- otherwise a no-op.
            item[key] = frames.squeeze(0)

        item.update(plan["padding"])
        item["task"] = self._task_names[int(item["task_index"].item())]
        return item

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(\n"
            f"  repo_id={self.meta.repo_id},\n"
            f"  root={self.root},\n"
            f"  episodes={self.num_episodes} selected / {self.meta.total_episodes} total,\n"
            f"  frames={self.num_frames},\n"
            f")"
        )


# The class lerobot.datasets.storage instantiates for storage_format "mcap".
DATASET_READER = McapDatasetReader
