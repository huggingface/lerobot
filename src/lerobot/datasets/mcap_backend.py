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
is resolved at conversion time (see :mod:`lerobot.datasets.mcap_convert`): a sorted
``log_time_ns`` array per channel per episode
(:func:`lerobot.datasets.mcap_utils.log_time_column`) and one ``episode_start_time_ns``
per episode (the grid's time origin). For a GOP-encoded video channel, this array is
always stored as an extra ``meta/episodes`` column, next to its keyframe positions: both
come out of the demux pass ingest has to run anyway, mirroring how the lance backend's
``kf_indices``/``kf_positions`` byte-index is built once by the converter and only ever
read by :class:`~lerobot.datasets.lance_backend.LanceDatasetReader`.

A tabular channel's array usually isn't stored: mcap's own per-chunk ``MessageIndex``
records already hold every message's timestamp, readable without decompressing anything
(see :class:`~lerobot.datasets.mcap_utils.McapRandomAccess`), so the reader rebuilds it
lazily, per episode, on first access (see ``_LazyChannelLogTimeNs``).

All message bytes are fetched through one
:class:`~lerobot.datasets.mcap_utils.McapRandomAccess` per reader, which locates each
message by its ``MessageIndex`` byte offset rather than scanning whole chunks.

Everything here is an implementation detail of the ``"mcap"`` storage format; the
public entry point is ``LeRobotDataset`` (see :mod:`lerobot.datasets.storage`).
"""

from __future__ import annotations

import base64
import contextlib
import functools
import os
import threading
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

import av
import numpy as np
import torch
from numpy.typing import DTypeLike

from lerobot.configs.video import DEFAULT_DEPTH_UNIT
from lerobot.utils.import_utils import (
    _mcap_available,
    _mcap_protobuf_available,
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
    McapRandomAccess,
    build_channel_time_index,
    episode_mcap_path,
    iter_decode_by_position_torchcodec,
    iter_decode_packets_by_position,
    keyframe_index_column,
    load_topic_map,
    localize_root,
    log_time_column,
    mux_and_decode_by_position,
    mux_and_decode_by_position_torchcodec,
    protobuf_bytes_field,
    topic_for_key,
    torchcodec_decodes_raw_frames,
    unpack_tensor,
)
from .utils import resolve_episode_indices
from .video_utils import FrameTimestampError

if TYPE_CHECKING or _mcap_available:
    from mcap.records import Schema
if TYPE_CHECKING:
    from torchcodec.decoders import ColorConverter, RawFrame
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
    decoder handles: ``_decode_messages`` already decodes every frame in a
    window in one pass, so the only thing missing was persisting that output across
    calls instead of discarding it).

    Real recordings often have keyframe intervals as long as the episode itself (a
    single keyframe for hundreds of frames is common), so a decode window
    ``[preceding keyframe, target]`` can span most of an episode. Every frame such a
    window decodes is cached, so a later sample landing on an already-decoded frame is
    a dict lookup instead of another decode from the keyframe.

    The pyav path caches frames as the decoder produced them (``av.VideoFrame``, YUV
    4:2:0 for typical streams: half the bytes of RGB) and converts to RGB only when a
    frame is actually served -- most frames of a window are cached but never served.
    The torchcodec path does the same with ``RawFrame``s (TorchCodec 0.17+). Older
    TorchCodec only outputs RGB, so it converts only the requested frames and caches those.
    """

    def __init__(self, byte_budget: int):
        self.byte_budget = byte_budget
        self._items: OrderedDict[tuple[int, str, int], tuple[_CachedFrame, int]] = OrderedDict()
        self._total_bytes = 0

    def __contains__(self, key: tuple[int, str, int]) -> bool:
        return key in self._items

    def get(self, key: tuple[int, str, int]) -> _CachedFrame:
        self._items.move_to_end(key)
        return self._items[key][0]

    def put(self, key: tuple[int, str, int], frame: _CachedFrame, nbytes: int | None = None) -> None:
        """``nbytes``: the frame's size, when the caller already knows it (see
        ``_decode_gop_episode``); measured from the frame otherwise."""
        if nbytes is None:
            nbytes = _cached_frame_nbytes(frame)
        if key in self._items:
            self._total_bytes -= self._items[key][1]
        self._items[key] = (frame, nbytes)
        self._items.move_to_end(key)
        self._total_bytes += nbytes
        while len(self._items) > 1 and self._total_bytes > self.byte_budget:
            _, (_, evicted_bytes) = self._items.popitem(last=False)
            self._total_bytes -= evicted_bytes


class _LazyChannelLogTimeNs(Sequence):
    """``list[np.ndarray]``-like, built lazily per episode from mcap's own per-chunk
    ``MessageIndex`` records instead of from ``meta/episodes``.

    Used for a tabular channel whose ``log_time_ns`` column ingest didn't persist (see
    the module docstring). Read through the reader's shared
    :class:`~lerobot.datasets.mcap_utils.McapRandomAccess`, so the message table built
    here is the same one later message fetches from that episode use.

    Falls back to :func:`build_channel_time_index` (full decompression) if an episode's
    file turns out not to carry message indexes, e.g. because it was replaced after
    ingest -- never an empty or wrong index.
    """

    def __init__(
        self,
        root: Path,
        topic: str,
        mcap_chunk: np.ndarray,
        mcap_file: np.ndarray,
        access: McapRandomAccess,
    ) -> None:
        self._root = root
        self._topic = topic
        self._mcap_chunk = mcap_chunk
        self._mcap_file = mcap_file
        self._access = access
        self._cache: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self._mcap_chunk)

    @overload
    def __getitem__(self, ep_idx: int) -> np.ndarray: ...

    @overload
    def __getitem__(self, ep_idx: slice) -> list[np.ndarray]: ...

    def __getitem__(self, ep_idx: int | slice) -> np.ndarray | list[np.ndarray]:
        if isinstance(ep_idx, slice):
            return [self[i] for i in range(*ep_idx.indices(len(self)))]
        cached = self._cache.get(ep_idx)
        if cached is not None:
            return cached
        path = episode_mcap_path(self._root, int(self._mcap_chunk[ep_idx]), int(self._mcap_file[ep_idx]))
        arr = self._access.log_times(path, self._topic)
        if arr is None:
            arr = build_channel_time_index(path, [self._topic])[self._topic]
        self._cache[ep_idx] = arr
        return arr


# Floor for _default_gop_frame_cache_bytes -- keeps _GopFrameLRU's eviction loop sane
# (and gives a tiny bit of headroom for numpy/dict overhead beyond raw pixel bytes) on
# a dataset with trivially small episodes; irrelevant once real per-episode sizes dominate.
_MIN_GOP_FRAME_CACHE_BYTES = 64 << 20  # 64MB

# How far above the served episodes' combined decoded size to size the cache: 1.0x is
# enough to avoid inter-episode eviction but leaves no room for numpy/dict bookkeeping
# overhead.
_GOP_FRAME_CACHE_MARGIN = 1.3

# Upper bound regardless of how large the dataset's combined working set computes to --
# without this, a dataset with many episodes would compute an unbounded, unusable cache
# size. Datasets whose served episodes exceed this will still see SOME cross-episode
# eviction (not a correctness issue, just reduced locality) -- an explicit
# gop_frame_cache_bytes override is the way to raise this for a specific workload.
_GOP_FRAME_CACHE_CEILING_BYTES = 24 << 30  # 24GB/worker

# Share of the machine's physical RAM that the default budget lets all of a DataLoader's
# workers' caches use together (split evenly between workers, see
# McapDatasetReader._resolve_gop_frame_cache_bytes). Without it, a large dataset read with
# many workers sizes each cache for the whole working set and can exhaust RAM.
_GOP_FRAME_CACHE_RAM_FRACTION = 0.25


_CGROUP_MEMORY_LIMIT_FILES = (
    Path("/sys/fs/cgroup/memory.max"),  # cgroup v2
    Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),  # cgroup v1
)


def _physical_memory_bytes() -> int | None:
    """Memory this process may use: physical RAM, or the container's cgroup memory limit
    when lower (``os.sysconf`` reports the host's RAM inside Docker/Kubernetes). ``None``
    where neither can be read (e.g. Windows)."""
    limits = []
    with contextlib.suppress(AttributeError, ValueError, OSError):
        limits.append(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    for path in _CGROUP_MEMORY_LIMIT_FILES:
        try:
            limits.append(int(path.read_text().strip()))  # "max" (no limit) fails int()
        except (OSError, ValueError):
            continue
    return min(limits) if limits else None


def _dataloader_num_workers() -> int:
    """Number of DataLoader workers sharing this machine, 1 outside a worker process."""
    info = torch.utils.data.get_worker_info()
    return info.num_workers if info is not None else 1


# FFmpeg's own cap when it picks a decoder's thread count (MAX_AUTO_THREADS).
_MAX_DECODER_THREADS = 16


def _available_cpus() -> int:
    """CPUs this process may run on: its affinity mask, or the container's cgroup v2 CPU
    quota when lower (``os.cpu_count`` reports the host's CPUs inside a container)."""
    if hasattr(os, "process_cpu_count"):  # Python 3.13+
        cpus = os.process_cpu_count() or 1
    elif hasattr(os, "sched_getaffinity"):
        cpus = len(os.sched_getaffinity(0))
    else:
        cpus = os.cpu_count() or 1
    with contextlib.suppress(OSError, ValueError):
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            cpus = min(cpus, max(1, -(-int(quota) // int(period))))
    return cpus


def _decoder_thread_count(concurrent_decodes: int = 1) -> int:
    """Threads for each video decoder: the available CPUs shared among every decoder
    running at once, i.e. the DataLoader workers times the decode windows each one
    decodes in parallel. Left to FFmpeg, every decoder starts one thread per CPU (up to
    16), so many workers oversubscribe the CPUs and lose throughput to contention."""
    decoders = _dataloader_num_workers() * max(1, concurrent_decodes)
    return max(1, min(_MAX_DECODER_THREADS, _available_cpus() // decoders))


def _default_gop_frame_cache_bytes(
    log_time_ns: Mapping[str, Sequence[np.ndarray]],
    frame_bytes: dict[str, int],
    episode_indices: Iterable[int],
) -> int:
    """The per-worker cache budget needed to hold EVERY served episode's decoded frames
    across every GOP-encoded video key at once, with headroom (see
    ``_GOP_FRAME_CACHE_MARGIN``), capped at ``_GOP_FRAME_CACHE_CEILING_BYTES`` --
    computed from the dataset's own per-episode frame counts (``log_time_ns``) and
    per-key frame byte sizes (``frame_bytes``), not guessed.

    Sized for every served episode rather than the largest one: a shuffled batch can
    need frames from several episodes within the same ``get_items()`` call, and sizing
    for one episode then evicts frames another sample of the same batch still needs.
    Capped because, for a dataset with many episodes, that sum is unbounded -- there,
    some cross-episode eviction is the accepted tradeoff. Too large a budget multiplies
    with the number of DataLoader workers, each of which gets its own cache.
    """
    if not frame_bytes:
        return 0
    total_bytes = sum(
        sum(len(log_time_ns[key][ep_idx]) * nbytes for key, nbytes in frame_bytes.items())
        for ep_idx in episode_indices
    )
    return min(int(total_bytes * _GOP_FRAME_CACHE_MARGIN), _GOP_FRAME_CACHE_CEILING_BYTES)


type _CachedFrame = np.ndarray | av.VideoFrame | RawFrame


def _cached_frame_nbytes(frame: _CachedFrame) -> int:
    if isinstance(frame, np.ndarray):
        return frame.nbytes
    if isinstance(frame, av.VideoFrame):
        return sum(p.buffer_size for p in frame.planes)
    return sum(p.numel() * p.element_size() for p in frame.planes)


_color_converters = threading.local()


def _color_converter() -> ColorConverter:
    """One TorchCodec ``ColorConverter`` per thread (the reader decodes cameras in
    parallel threads): it keeps its conversion context between frames of the same
    format, which a new converter per frame would set up again."""
    converter = getattr(_color_converters, "converter", None)
    if converter is None:
        from torchcodec.decoders import ColorConverter

        converter = _color_converters.converter = ColorConverter()
    return converter


def _video_frame_to_uint8_chw(frame: av.VideoFrame) -> np.ndarray:
    """``av.VideoFrame`` -> contiguous channel-first uint8 RGB array.

    Converted to ``rgb24`` first, so the values are exactly those of
    ``frame.to_ndarray(format="rgb24")`` (and of TorchCodec's ``ColorConverter``): a
    direct ``yuv420p`` -> ``gbrp`` conversion takes another swscale path that differs by
    up to 3 levels. The ``rgb24`` frame is then reshuffled into planar ``gbrp`` by
    swscale, a lossless byte shuffle that is much cheaper than transposing the
    interleaved array, and the three planes are copied once, in R, G, B order.
    """
    planar = frame.reformat(format="rgb24").reformat(format="gbrp")
    height, width = frame.height, frame.width
    out = np.empty((3, height, width), dtype=np.uint8)
    for channel, plane in zip((1, 2, 0), planar.planes, strict=True):  # gbrp stores G, B, R
        rows = np.frombuffer(plane, np.uint8, count=height * plane.line_size).reshape(height, plane.line_size)
        out[channel] = rows[:, :width]
    return out


def _frame_to_chw(frame: _CachedFrame, dtype: DTypeLike) -> np.ndarray:
    """Cached frame -> contiguous channel-first RGB array in the reader's output dtype,
    converted at serve time so the cache keeps the decoder's compact form.

    float32 is scaled to [0, 1] by dividing by 255, bit-identical to
    ``load_image_as_numpy``; the uint8 -> float32 cast is done by torch, several times
    faster than numpy's for this. An array (TorchCodec before 0.17) is already
    channel-first uint8 RGB; a TorchCodec ``RawFrame`` is converted by its
    ``ColorConverter``, whose output is a channel-first view of interleaved memory.
    """
    if isinstance(frame, np.ndarray):
        uint8 = torch.from_numpy(np.ascontiguousarray(frame))
    elif isinstance(frame, av.VideoFrame):
        uint8 = torch.from_numpy(_video_frame_to_uint8_chw(frame))
    else:
        uint8 = _color_converter().convert(frame).data.contiguous()
    if np.dtype(dtype) == np.uint8:
        return uint8.numpy()
    return uint8.to(torch.float32).div_(255).numpy()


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
            every feature the dataset declares. Administrative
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
        video_backend: GOP-encoded video decode backend, ``"pyav"`` (the default) or
            ``"torchcodec"``. Both decode the same SEI-stripped messages and recover the
            same frame content. pyav is the default, unlike the default format's reader:
            it feeds each message to the decoder as one packet
            (``iter_decode_packets_by_position``), while TorchCodec, which in the
            supported versions only takes packets from a container, decodes through a
            muxed in-memory MPEG-TS (``iter_decode_by_position_torchcodec``) that has to
            be built and probed for every window. A decode window runs from the preceding
            keyframe, often over a hundred frames, so per-frame cost dominates, and
            TorchCodec also makes several Python/torch-op calls per packet and frame
            (about 30 us per frame more than pyav on server CPUs, with the same FFmpeg).
            On server CPUs, TorchCodec 0.17+ takes about 50% longer per uncached random
            read and gives 3-16% fewer items/s in a DataLoader; older TorchCodec only
            outputs RGB and is slower still.
        decode_pool_size: Max threads used to fetch/decode messages per batch.
        gop_frame_cache_bytes: Byte budget for the per-worker decoded-GOP-frame LRU
            (see ``_GopFrameLRU``), each DataLoader worker gets its own. Left as
            ``None`` (the default), it's computed from the dataset itself (see
            ``_default_gop_frame_cache_bytes``): enough to hold every served episode's
            decoded frames across every GOP-encoded video key, with headroom, up to a
            per-worker ceiling, and further capped so that all DataLoader workers'
            caches together use at most ``_GOP_FRAME_CACHE_RAM_FRACTION`` of physical
            RAM. Frames are cached in the decoder's compact form regardless of
            ``return_uint8``. An explicit value is used as given, per worker (total
            memory then scales with worker count). Irrelevant for datasets with no
            GOP-encoded video channels.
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
        self._video_backend = video_backend if video_backend else "pyav"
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
        # Protobuf-wrapped video messages (foxglove.CompressedVideo): the number of the
        # field holding the encoded video, see mcap_convert._video_payload_field.
        self._gop_payload_field: dict[str, int | None] = {
            key: self.meta.features[key].get("payload_field") for key in self._gop_codec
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
        self._tabular_field_paths: dict[str, list[str]] = {
            key: self.meta.features[key]["field_paths"] for key in self._tabular_codec
        }
        self._tabular_decoders = self._build_tabular_decoders()

        # Mirrors the lance backend's "videos table is missing byte-index columns... Re-convert
        # the dataset with a converter that writes {VIDEO_INDEX_COLUMNS}" check: the sync-index
        # column is this format's equivalent load-bearing, converter-computed data. Only GOP video
        # keys are checked here -- a GOP channel's keyframe index can't be cheaply rebuilt at read
        # time (see mcap_utils.build_gop_time_and_keyframe_index), so ingest always persists both
        # it and its log_time_ns. A tabular channel's log_time_ns column being absent is expected,
        # not an error: see _LazyChannelLogTimeNs below and the module docstring.
        missing_required_columns = [
            col
            for key in self._gop_codec
            for col in (log_time_column(key), keyframe_index_column(key))
            if col not in self.meta.episodes.column_names
        ]
        if missing_required_columns:
            raise ValueError(
                f"meta/episodes is missing {len(missing_required_columns)} sync-index column(s) required "
                f"by the mcap reader: {missing_required_columns}. Re-convert the dataset with a converter "
                "that writes these columns (see lerobot.datasets.mcap_convert)."
            )

        # Per-episode sorted log_time_ns array for each stored key: self._log_time_ns[key][ep_idx].
        # Present in meta.episodes (already in RAM, no I/O) for every GOP video key, and for a
        # tabular key only when ingest couldn't use the cheap MessageIndex-based path for every
        # episode (see mcap_convert.ingest_mcap_episodes). Otherwise, a tabular key's array is
        # rebuilt lazily, per episode, on first access instead -- see _LazyChannelLogTimeNs.
        # Every message fetch goes through self._mcap too (see McapRandomAccess).
        self._mcap = McapRandomAccess()
        self._log_time_ns: dict[str, Sequence[np.ndarray]] = {
            key: (
                [
                    np.asarray(ep_times, dtype=np.int64)
                    for ep_times in self.meta.episodes[log_time_column(key)]
                ]
                if log_time_column(key) in self.meta.episodes.column_names
                else _LazyChannelLogTimeNs(
                    self.root, self._topics[key], self._mcap_chunk, self._mcap_file, self._mcap
                )
            )
            for key in self._stored_keys
        }
        self._kf_positions: dict[str, list[np.ndarray]] = {
            key: [
                np.asarray(ep_kf, dtype=np.int64) for ep_kf in self.meta.episodes[keyframe_index_column(key)]
            ]
            for key in self._gop_codec
        }

        # The default budget depends on the DataLoader worker count, which is only known
        # inside a worker on first use: resolved there by _ensure_open.
        self._gop_frame_cache_explicit = gop_frame_cache_bytes is not None
        if gop_frame_cache_bytes is None:
            frame_bytes = {key: int(np.prod(self.meta.features[key]["shape"])) for key in self._gop_codec}
            episode_indices = self.episodes if self.episodes is not None else range(self.meta.total_episodes)
            gop_frame_cache_bytes = _default_gop_frame_cache_bytes(
                self._log_time_ns, frame_bytes, episode_indices
            )
        self._gop_frame_cache_requested = gop_frame_cache_bytes
        self._gop_frame_cache_workers: int | None = None
        self._gop_frame_cache = _GopFrameLRU(0)

        self._decode_pool: ThreadPoolExecutor | None = None

    def _episode_numpy(self, name: str, dtype: type[np.generic]) -> np.ndarray:
        column = self.meta.episodes.data.column(name).to_numpy(zero_copy_only=False)
        return column.astype(dtype, copy=False)

    def _ensure_open(self) -> None:
        if self._decode_pool is None:
            self._decode_pool = ThreadPoolExecutor(max_workers=self._decode_pool_size)
        num_workers = _dataloader_num_workers()
        if self._gop_frame_cache_workers != num_workers:
            self._gop_frame_cache = _GopFrameLRU(self._resolve_gop_frame_cache_bytes(num_workers))
            self._gop_frame_cache_workers = num_workers

    def _resolve_gop_frame_cache_bytes(self, num_workers: int) -> int:
        """This process's frame-cache budget: an explicit ``gop_frame_cache_bytes`` as
        given; otherwise the dataset's working-set estimate, capped so that all
        ``num_workers`` workers' caches together stay within
        ``_GOP_FRAME_CACHE_RAM_FRACTION`` of physical RAM."""
        if self._gop_frame_cache_explicit:
            return self._gop_frame_cache_requested
        budget = self._gop_frame_cache_requested
        ram = _physical_memory_bytes()
        if ram is not None:
            budget = min(budget, int(ram * _GOP_FRAME_CACHE_RAM_FRACTION) // max(num_workers, 1))
        return max(budget, _MIN_GOP_FRAME_CACHE_BYTES) if self._gop_codec else 0

    def _build_tabular_decoders(self) -> dict[str, Callable[[bytes], Any]]:
        """One decoder per tabular-codec key, built from the schema stored in ``info.json``."""
        if not self._tabular_codec:
            return {}
        require_package("mcap-protobuf-support", extra="mcap", import_name="mcap_protobuf")
        factory = DecoderFactory()
        decoders: dict[str, Callable[[bytes], Any]] = {}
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
            decoders[key] = factory.decoder_for(ft["schema_encoding"], schema)
        return decoders

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_decode_pool"] = None
        # Mirrors the lance backend's own __getstate__: each DataLoader worker gets a
        # fresh, empty cache (same budget) rather than inheriting -- and having to
        # pickle -- whatever the main process happened to have decoded so far.
        state["_gop_frame_cache"] = _GopFrameLRU(0)
        state["_gop_frame_cache_workers"] = None  # re-resolved in the worker, see _ensure_open
        # mcap_protobuf's decoders are closures and can't be pickled (which breaks
        # DataLoader workers under the "spawn" start method): rebuilt in __setstate__.
        state["_tabular_decoders"] = {}
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._tabular_decoders = self._build_tabular_decoders()

    def close(self) -> None:
        """Shut down worker threads, drop the decoded-GOP-frame cache and close every
        open mcap file; reads reopen lazily. Dropping the cache here (not just in
        __getstate__) matters because the thread pool's own submitted closures reference
        ``self`` -- a reference cycle the refcounting collector can't break on its own --
        so without an explicit close(), a reader holding gigabytes of cached frames can
        outlive its last external reference until the next cyclic-GC pass."""
        if self._decode_pool is not None:
            self._decode_pool.shutdown(wait=False, cancel_futures=True)
            self._decode_pool = None
        self._gop_frame_cache = _GopFrameLRU(self._gop_frame_cache.byte_budget)
        self._mcap.close()

    def __del__(self) -> None:
        # Not contextlib.suppress: at interpreter shutdown, module globals may already be None.
        try:  # noqa: SIM105
            self.close()
        except Exception:  # nosec B110 - best-effort cleanup in a finalizer
            pass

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
        """Batched fetch: one fetch per episode touched, deduplicated across the batch."""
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

        # 3. Fetch messages (parallel across episodes). GOP-encoded video keys are handled
        # in a separate pass: decoding one target message needs every packet back to its
        # preceding keyframe, not just that message's own bytes, so they're fetched *and*
        # decoded together in _decode_gop_episode rather than handed raw bytes to
        # _decode_message below.
        def _fetch(ep_idx: int) -> tuple[int, dict[str, dict[int, bytes]]]:
            keys_needed = {
                key: set(m.values()) for key, m in matched_ns[ep_idx].items() if key not in self._gop_codec
            }
            return ep_idx, self._fetch_episode_messages(ep_idx, keys_needed) if keys_needed else {}

        futures = [decode_pool.submit(_fetch, ep_idx) for ep_idx in grid_needs]
        raw_by_ep = dict(future.result() for future in futures)

        gop_decoded_by_ep: dict[int, dict[str, dict[int, np.ndarray]]] = {}
        if self._gop_codec:
            # Episodes are decoded in parallel (one window at a time each), so the CPUs
            # are shared among that many decoders per worker.
            thread_count = _decoder_thread_count(min(self._decode_pool_size, len(grid_needs)))

            def _fetch_gop(ep_idx: int) -> tuple[int, dict[str, dict[int, np.ndarray]]]:
                keys_needed = {
                    key: ns_map for key, ns_map in matched_ns[ep_idx].items() if key in self._gop_codec
                }
                if not keys_needed:
                    return ep_idx, {}
                return ep_idx, self._decode_gop_episode(ep_idx, keys_needed, thread_count)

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

        claimed: set[tuple[int, str]] = set()
        items = [self._build_item(plan, decoded, claimed) for plan in plans]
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

    def _fetch_episode_messages(
        self, ep_idx: int, keys_needed: dict[str, set[int]]
    ) -> dict[str, dict[int, bytes]]:
        """Fetch exactly the needed messages from one episode's mcap file, by byte offset
        (see :meth:`~lerobot.datasets.mcap_utils.McapRandomAccess.fetch_at`): only the
        chunks actually holding a needed message are decompressed -- each once, or not at
        all if still in the decompressed-chunk cache -- however scattered the batch is,
        so no dense-vs-scattered fetch strategy is needed."""
        path = episode_mcap_path(self.root, int(self._mcap_chunk[ep_idx]), int(self._mcap_file[ep_idx]))
        fetched = self._mcap.fetch_at(path, {self._topics[key]: ns for key, ns in keys_needed.items()})
        return {key: fetched[self._topics[key]] for key in keys_needed}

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
        self, ep_idx: int, keys_needed: dict[str, dict[int, int]], thread_count: int | None = None
    ) -> dict[str, dict[int, np.ndarray]]:
        """GOP-stream counterpart of ``_fetch_episode_messages``: for each GOP-encoded
        video key, expands every requested grid position's matched message into the
        message range [preceding keyframe, target] -- the message-index analogue of the
        lance backend's ``_window_byte_range``; enough because ingest rejects B-frame
        streams, so no frame references anything after itself -- merges overlapping
        ranges per key, and decodes each merged run through
        :meth:`_decode_messages`.

        ``keys_needed`` maps key -> {grid position: matched message log_time_ns}; only
        the distinct target timestamps matter here.

        Targets already in ``self._gop_frame_cache`` are served without touching the
        file, and every frame a decode produces (not just the ones this call needed) is
        cached -- see ``_GopFrameLRU``. Only the targets are converted to the output
        dtype; the cache keeps the decoder's compact form regardless of
        ``self.return_uint8``.

        Decode windows of different keys (cameras) that overlap in time are merged
        across keys by :meth:`_merge_jobs_across_keys` and fetched with one multi-topic
        :meth:`~lerobot.datasets.mcap_utils.McapRandomAccess.fetch_range` call, so
        synchronized cameras sharing the same mcap chunks decompress each chunk once
        instead of once per camera. Each camera is still decoded separately.
        """
        out_dtype = np.uint8 if self.return_uint8 else np.float32
        decoded: dict[str, dict[int, np.ndarray]] = {key: {} for key in keys_needed}

        # Phase 1 (per key): serve cache hits, then compute this key's own merged
        # [lo_ns, hi_ns] decode windows -- one "job" per merged range.
        jobs: list[tuple[str, int, int]] = []
        for key, grid_to_ns in keys_needed.items():
            arr = self._log_time_ns[key][ep_idx]
            kf_positions = self._kf_positions[key][ep_idx]
            target_ns = sorted(set(grid_to_ns.values()))

            # Serve whatever's already in the cache first (see _GopFrameLRU's
            # docstring) -- only genuine misses need a range computed and decoded.
            remaining_ns = []
            for ns in target_ns:
                cache_key = (ep_idx, key, ns)
                if cache_key in self._gop_frame_cache:
                    decoded[key][ns] = _frame_to_chw(self._gop_frame_cache.get(cache_key), out_dtype)
                else:
                    remaining_ns.append(ns)
            if not remaining_ns:
                continue

            ranges = []
            for ns in remaining_ns:
                target_idx = int(np.searchsorted(arr, ns))
                kf_pos = max(int(np.searchsorted(kf_positions, target_idx, side="right")) - 1, 0)
                ranges.append((int(kf_positions[kf_pos]), target_idx))
            for lo_idx, hi_idx in self._merge_index_ranges(ranges):
                jobs.append((key, int(arr[lo_idx]), int(arr[hi_idx])))

        if not jobs:
            return decoded

        # Phase 2: merge jobs ACROSS keys by time overlap (regardless of which camera
        # they came from), fetch each merged group once across every topic it covers,
        # then decode each original job separately from its own slice of that fetch.
        path = episode_mcap_path(self.root, int(self._mcap_chunk[ep_idx]), int(self._mcap_file[ep_idx]))
        for group_lo, group_hi, members in self._merge_jobs_across_keys(jobs):
            topics_in_group = sorted({self._topics[key] for key, _lo, _hi in members})
            by_topic = self._mcap.fetch_range(path, topics_in_group, group_lo, group_hi)
            for key, lo_ns, hi_ns in members:
                topic = self._topics[key]
                messages = [(t, d) for t, d in by_topic.get(topic, []) if lo_ns <= t <= hi_ns]
                # Cache every frame the window decode produced (pyav), not just the ones
                # this call needed: it was decoded either way, and a later sample
                # landing elsewhere in the same window (very likely -- see
                # _GopFrameLRU's docstring) gets it for free instead of re-decoding.
                # TorchCodec before 0.17 only returns the targets (see _decode_messages).
                # Frames are consumed as they're decoded, and targets converted right
                # away, so memory stays within the cache budget instead of also holding a
                # whole window (and a target can't be evicted before it's served).
                # Every frame of one window has the same size (ingest checks a camera keeps
                # one resolution), so it's measured once: for a TorchCodec RawFrame, that
                # takes a torch op per frame, which added ~6 ms per item at ~300 frames.
                targets = set(keys_needed[key].values())
                frame_nbytes = None
                for ns, frame in self._decode_messages(messages, key, targets, thread_count):
                    if frame_nbytes is None:
                        frame_nbytes = _cached_frame_nbytes(frame)
                    self._gop_frame_cache.put((ep_idx, key, ns), frame, frame_nbytes)
                    if ns in targets:
                        decoded[key][ns] = _frame_to_chw(frame, out_dtype)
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

    def _decode_messages(
        self,
        messages: list[tuple[int, bytes]],
        key: str,
        targets: set[int] | None = None,
        thread_count: int | None = None,
    ) -> Generator[tuple[int, _CachedFrame]]:
        """Decode a time-ordered run of one camera's raw messages together, then map each
        decoded frame's position back to the message, and so the exact ``log_time_ns``,
        it came from.

        Protobuf-wrapped messages are unwrapped first (see ``payload_field`` in the
        feature info), so only the encoded video reaches the decoder.

        Yields ``(log_time_ns, frame)`` with cacheable frames (see ``_GopFrameLRU``),
        converted to RGB by ``_frame_to_chw`` only when served.

        Dispatches on ``self._video_backend``: ``iter_decode_packets_by_position`` (pyav:
        each message is fed to the decoder as one packet, no container; streams every
        frame of the window as an ``av.VideoFrame``, still in the decoder's pixel format),
        ``iter_decode_by_position_torchcodec`` (TorchCodec 0.17+, same output as
        ``RawFrame``s, through the muxed in-memory container that
        ``mux_and_decode_by_position`` describes) or, for older TorchCodec,
        ``mux_and_decode_by_position_torchcodec``:
        that one only outputs RGB, and converting a whole window would cost more than the
        decode itself, so with ``targets`` (log times) it returns only those frames.
        """
        codec_name = self._gop_codec[key]
        payload_field = self._gop_payload_field[key]
        if thread_count is None:
            thread_count = _decoder_thread_count()
        message_log_times = [t for t, _d in messages]
        raw_messages = [
            d if payload_field is None else protobuf_bytes_field(d, payload_field) for _t, d in messages
        ]
        frames: Iterable[tuple[int, _CachedFrame]]
        if self._video_backend == "torchcodec" and torchcodec_decodes_raw_frames():
            frames = iter_decode_by_position_torchcodec(raw_messages, codec_name, thread_count)
        elif self._video_backend == "torchcodec":
            positions = (
                None if targets is None else [i for i, t in enumerate(message_log_times) if t in targets]
            )
            frames = mux_and_decode_by_position_torchcodec(
                raw_messages, codec_name, thread_count, positions=positions
            ).items()
        else:
            frames = iter_decode_packets_by_position(raw_messages, codec_name, thread_count)
        for position, frame in frames:
            yield message_log_times[position], frame

    @staticmethod
    def _merge_index_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Merge overlapping/adjacent [lo, hi] message-index ranges, sorted by lo, so
        each contiguous run is decoded exactly once."""
        merged: list[tuple[int, int]] = []
        for lo, hi in sorted(ranges):
            if merged and lo <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        return merged

    def _build_item(
        self, plan: dict, decoded: dict[tuple[int, str], np.ndarray], claimed: set[tuple[int, str]]
    ) -> dict:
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
            if len(window) == 1 and (window[0], key) not in claimed:
                # A single frame needs no stacking: hand over the decoded array itself.
                # Only once: a frame shared by several items of the batch is copied for
                # the others, so they never alias (image transforms may work in place).
                claimed.add((window[0], key))
                item[key] = torch.from_numpy(np.ascontiguousarray(decoded[(window[0], key)]))
            else:
                # Always squeeze dim 0, matching the default/lance readers: it only
                # collapses when the window has exactly one entry -- otherwise a no-op.
                item[key] = torch.stack([torch.from_numpy(decoded[(g, key)]) for g in window]).squeeze(0)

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
