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

"""Convert to/from the ``"mcap"`` storage format.

There is no external ``lerobot-mcap`` converter package (unlike Lance, which has
``lerobot-lancedb``), so this ships in-tree under the ``mcap`` extra. Two entry points:

- :func:`convert_lerobot_dataset_to_mcap` re-exports an existing default-format
  ``LeRobotDataset`` as mcap (one ``.mcap`` file per episode, one channel per feature
  key, using the ``topic_for_key`` naming convention).
- :func:`ingest_mcap_episodes` onboards raw, independently-recorded ``.mcap`` files
  (arbitrary topic names, genuinely async/multi-rate channels) given an explicit
  :class:`ChannelSpec` map -- the scenario a real mcap recording pipeline produces,
  as opposed to a dataset that started out synced and was merely repackaged.

Both build the ``meta/episodes`` sync index (:mod:`lerobot.datasets.mcap_backend`)
that lets the reader map fixed-grid indices back onto real message timestamps.
"""

from __future__ import annotations

import base64
import io
import itertools
import multiprocessing
import os
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import av
import datasets
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image as PILImage

from lerobot.configs import RGBEncoderConfig, rgb_encoder_defaults
from lerobot.utils.import_utils import _mcap_available, require_package

from .compute_stats import (
    DEFAULT_QUANTILES,
    auto_downsample_height_width,
    compute_episode_stats,
    get_feature_stats,
    sample_indices,
)
from .dataset_metadata import LeRobotDatasetMetadata
from .feature_utils import get_hf_features_from_features
from .io_utils import (
    get_file_size_in_mb,
    load_image_as_numpy,
    write_episodes,
    write_info,
    write_stats,
    write_tasks,
)
from .lerobot_dataset import LeRobotDataset
from .mcap_backend import McapDatasetReader
from .mcap_utils import (
    EPISODE_START_TIME_COLUMN,
    MCAP_CHUNK_INDEX_COLUMN,
    MCAP_FILE_INDEX_COLUMN,
    McapRandomAccess,
    build_channel_time_index,
    build_gop_time_and_keyframe_index,
    channel_schema_json,
    episode_mcap_path,
    keyframe_index_column,
    log_time_column,
    pack_tensor,
    protobuf_bytes_field_number,
    topic_for_key,
    write_topic_map,
)
from .utils import DEFAULT_CHUNK_SIZE, DatasetInfo, update_chunk_file_indices
from .video_utils import concatenate_video_files, get_video_duration_in_s

if TYPE_CHECKING or _mcap_available:
    from mcap.reader import make_reader
    from mcap.writer import Writer

_COMPUTED_KEYS = ("timestamp", "frame_index", "episode_index", "index")


def _stored_keys(meta: LeRobotDatasetMetadata) -> tuple[list[str], list[str]]:
    """(tabular_keys, video_keys) -- the feature keys backed by real mcap messages."""
    tabular_keys = [
        key
        for key in meta.features
        if key not in _COMPUTED_KEYS and key not in meta.video_keys and key not in meta.image_keys
    ]
    return tabular_keys, list(meta.video_keys)


def _np_dtype_for(meta: LeRobotDatasetMetadata, key: str) -> np.dtype:
    return np.dtype(meta.features[key]["dtype"])


def _encode_png(frame_uint8_chw: np.ndarray) -> bytes:
    """Lossless encode -- keeps the mcap round-trip bit-exact against the source
    dataset for testing. The reader is codec-agnostic (PIL sniffs the format), so
    a later revision can switch to JPEG/H.264 purely as a converter-side choice."""
    hwc = np.transpose(frame_uint8_chw, (1, 2, 0))
    buf = io.BytesIO()
    PILImage.fromarray(hwc).save(buf, format="PNG")
    return buf.getvalue()


def _write_episode_mcap(
    path: Path,
    src: LeRobotDataset,
    ep_start: int,
    ep_end: int,
    tabular_keys: list[str],
    video_keys: list[str],
) -> None:
    """Write one episode's frames as per-message mcap channels, one per feature key."""
    fps = float(src.meta.fps)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        writer = Writer(f)
        writer.start()
        channel_ids = {}
        for key in tabular_keys:
            dtype = _np_dtype_for(src.meta, key)
            shape = tuple(src.meta.features[key].get("shape") or ())
            schema_id = writer.register_schema(
                name=key, encoding="jsonschema", data=channel_schema_json(str(dtype), shape)
            )
            channel_ids[key] = writer.register_channel(
                topic=topic_for_key(key), message_encoding="raw", schema_id=schema_id
            )
        for key in video_keys:
            channel_ids[key] = writer.register_channel(
                topic=topic_for_key(key), message_encoding="png", schema_id=0
            )

        for i, abs_idx in enumerate(range(ep_start, ep_end)):
            frame = src[abs_idx]
            log_time_ns = round(i / fps * 1e9)
            for key in tabular_keys:
                dtype = _np_dtype_for(src.meta, key)
                array = frame[key].numpy().astype(dtype, copy=False)
                writer.add_message(
                    channel_id=channel_ids[key],
                    log_time=log_time_ns,
                    data=pack_tensor(array),
                    publish_time=log_time_ns,
                )
            for key in video_keys:
                # src was opened with return_uint8=True, so frame[key] is already uint8 CHW.
                frame_uint8 = frame[key].numpy()
                writer.add_message(
                    channel_id=channel_ids[key],
                    log_time=log_time_ns,
                    data=_encode_png(frame_uint8),
                    publish_time=log_time_ns,
                )
        writer.finish()


def convert_lerobot_dataset_to_mcap(
    src: LeRobotDataset, dst_root: Path, chunk_size: int = DEFAULT_CHUNK_SIZE
) -> None:
    """Re-export ``src`` (an already-loaded default-format ``LeRobotDataset``) as an
    mcap dataset rooted at ``dst_root``.

    ``src`` is read with a plain, transform-free reader internally (its own
    ``delta_timestamps``/``image_transforms`` are ignored) so every frame comes
    back as raw per-key tensors ready to pack into mcap messages.
    """
    require_package("mcap", extra="mcap")
    dst_root = Path(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    clean_src = LeRobotDataset(src.repo_id, root=src.root, return_uint8=True)
    meta = clean_src.meta
    if meta.depth_keys or meta.image_keys:
        raise NotImplementedError(
            f"mcap conversion only supports plain RGB video features in v1; found "
            f"depth_keys={meta.depth_keys}, image_keys={meta.image_keys}."
        )
    tabular_keys, video_keys = _stored_keys(meta)
    stored_keys = tabular_keys + video_keys
    topics = [topic_for_key(key) for key in stored_keys]

    access = McapRandomAccess()
    episode_records = []
    for ep_idx in range(meta.total_episodes):
        ep = meta.episodes[ep_idx]
        ep_start, ep_end = int(ep["dataset_from_index"]), int(ep["dataset_to_index"])
        chunk_index, file_index = ep_idx // chunk_size, ep_idx % chunk_size
        path = episode_mcap_path(dst_root, chunk_index, file_index)
        _write_episode_mcap(path, clean_src, ep_start, ep_end, tabular_keys, video_keys)

        # Read back what was actually written (single source of truth for the sync
        # index) rather than trusting the writer loop's own bookkeeping -- from the
        # file's own MessageIndex records, which mcap's Writer always emits, so no chunk
        # is decompressed.
        time_index = {}
        for topic in topics:
            log_times = access.log_times(path, topic)
            time_index[topic] = (
                log_times if log_times is not None else build_channel_time_index(path, [topic])[topic]
            )
        episode_start_ns = min(int(time_index[topic][0]) for topic in topics if len(time_index[topic]))

        record = {
            "episode_index": ep_idx,
            "dataset_from_index": ep_start,
            "dataset_to_index": ep_end,
            MCAP_CHUNK_INDEX_COLUMN: chunk_index,
            MCAP_FILE_INDEX_COLUMN: file_index,
            EPISODE_START_TIME_COLUMN: episode_start_ns,
        }
        for key, topic in zip(stored_keys, topics, strict=True):
            record[log_time_column(key)] = time_index[topic].tolist()
        if "tasks" in meta.episodes.column_names:
            record["tasks"] = ep["tasks"]
        episode_records.append(record)
    access.close()

    write_info(
        _mcap_info(meta),
        dst_root,
    )
    write_tasks(meta.tasks, dst_root)
    if meta.stats is not None:
        write_stats(meta.stats, dst_root)
    write_episodes(datasets.Dataset.from_list(episode_records), dst_root)
    write_topic_map(dst_root, dict(zip(stored_keys, topics, strict=True)))


def _mcap_info(meta: LeRobotDatasetMetadata):
    from dataclasses import replace

    return replace(meta.info, storage_format="mcap", video_path=None)


# GOP video codecs ingest_mcap_episodes accepts: the Annex-B formats mcap_utils can mux
# into MPEG-TS and strip SEI from.
SUPPORTED_VIDEO_CODECS = ("h264", "hevc")


@dataclass
class ChannelSpec:
    """Maps one raw mcap topic to one LeRobot feature key for :func:`ingest_mcap_episodes`.

    Raw mcap channels carry no inherent LeRobot dtype/shape -- unlike
    :func:`convert_lerobot_dataset_to_mcap`, which already has ``meta.features`` to read
    from, ingestion needs the caller to supply it (except for ``video`` channels, whose
    shape is inferred by decoding the first message).

    For ``kind="video"``, ``codec`` marks the channel as a continuous GOP-compressed
    bitstream (e.g. ``foxglove.CompressedVideo``-style messages, each one an Annex-B
    H.264 or HEVC access unit that depends on prior ones) rather than the default:
    independently-decodable image bytes per message (PNG/JPEG). One of
    ``SUPPORTED_VIDEO_CODECS``. Streams containing B-frames are rejected at ingest, and so
    are messages holding more than one picture or part of one: each message must carry at
    most one whole picture (messages with parameter sets only are allowed).

    For ``kind="tabular"``, ``codec`` marks the channel as a foreign (vendor-native)
    message encoding -- e.g. ``"protobuf"`` -- decoded directly from the source bytes at
    *read* time (see ``McapDatasetReader._decode_message``) instead of being transcoded
    into LeRobot's own packed-tensor format at convert time. The source file's own
    ``mcap`` schema record is captured automatically; ``field_paths`` is the one thing
    the caller must still supply: a flat, ordered list of dotted attribute paths into the
    decoded message object (e.g. ``["position.x", "position.y", "position.z"]``) that
    produces the declared ``shape`` when concatenated. A path may resolve to a scalar or
    to a repeated field (e.g. a single ``"position"`` path on a 6-element repeated float
    field) -- both are flattened and concatenated in ``field_paths`` order.
    """

    key: str
    topic: str
    kind: Literal["tabular", "video"]
    dtype: str | None = None
    shape: tuple[int, ...] | None = None
    codec: str | None = None
    field_paths: list[str] | None = None

    def __post_init__(self) -> None:
        if self.kind == "video" and self.codec is not None and self.codec not in SUPPORTED_VIDEO_CODECS:
            raise ValueError(
                f"channel '{self.key}': unsupported video codec {self.codec!r}; expected one of "
                f"{SUPPORTED_VIDEO_CODECS} (Annex-B access units, as muxed and SEI-stripped by "
                "lerobot.datasets.mcap_utils)."
            )
        if self.field_paths is not None and self.kind != "tabular":
            raise ValueError(f"channel '{self.key}': field_paths is only valid for kind='tabular'.")
        if self.kind == "tabular" and self.codec is not None and self.field_paths is None:
            raise ValueError(
                f"channel '{self.key}': a tabular codec requires field_paths to flatten the decoded "
                "message into the declared shape."
            )


def _peek_first_schema(mcap_path: Path, topic: str):
    """The source channel's own mcap ``Schema`` record for ``topic`` (its native message
    encoding/descriptor), reused verbatim so a tabular codec channel never needs the
    caller to redeclare it -- see ``ChannelSpec.codec`` (kind="tabular").

    Read from the summary section's ``Channel``/``Schema`` records (no chunk is
    decompressed), only reading the schema off the first message -- which needs a chunk
    decompression -- for a file without a summary section. ``None`` if the channel has
    no messages in this file, either way."""
    require_package("mcap", extra="mcap")
    with open(mcap_path, "rb") as f:
        reader = make_reader(f)
        summary = reader.get_summary()
        if summary is None:
            for schema, _channel, _message in reader.iter_messages(topics=[topic]):
                return schema
            return None
        for channel_id, channel in summary.channels.items():
            if channel.topic != topic:
                continue
            if summary.statistics is not None and not summary.statistics.channel_message_counts.get(
                channel_id
            ):
                return None
            return summary.schemas.get(channel.schema_id)
    return None


def _video_payload_field(mcap_paths: list[Path], channel: ChannelSpec) -> int | None:
    """Where a GOP video channel's encoded video sits in each message: ``None`` for a
    schema-less channel (each message is the raw Annex-B access unit), the ``data``
    field's number for a protobuf schema (``foxglove.CompressedVideo`` and alike).
    Other encodings are rejected rather than fed to the decoder wrapped."""
    schema = next((s for p in mcap_paths if (s := _peek_first_schema(p, channel.topic)) is not None), None)
    if schema is None:
        return None
    if schema.encoding != "protobuf":
        raise ValueError(
            f"Video channel '{channel.key}' (topic '{channel.topic}') uses schema {schema.name!r} with "
            f"encoding {schema.encoding!r}: GOP video ingest supports raw Annex-B messages (no schema) "
            "or protobuf messages with a bytes field named 'data' (e.g. foxglove.CompressedVideo)."
        )
    return protobuf_bytes_field_number(schema.name, schema.data)


def ingest_mcap_episodes(
    mcap_paths: list[Path],
    channels: list[ChannelSpec],
    dst_root: Path,
    fps: int,
    robot_type: str | None = None,
    tasks: str | list[str] = "unspecified task",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> None:
    """Onboard raw, independently-recorded ``.mcap`` files (one per episode, arbitrary
    topic names) into a LeRobot mcap-format dataset at ``dst_root``.

    Files are copied byte-for-byte (no re-encode): the reader resolves each key's topic
    through ``meta/mcap_topics.json`` rather than assuming ``topic_for_key``'s naming
    convention, so nothing about the source recording needs to change.

    Episode boundaries are the INTERSECTION of every mapped channel's real time range
    (latest channel start to earliest channel end) -- the largest window where every
    channel the caller asked for was actually active. This is what makes ingestion
    robust to genuinely async sources (a camera warming up late, a sensor dropping out
    before the others stop): the grid simply doesn't extend into a region no channel
    can answer, rather than raising at read time for every frame in that region.

    ``task_index`` is not expected to be a real per-message channel here -- a raw
    recording pipeline doesn't publish task labels -- so it's stored as one constant
    value per episode instead (see ``McapDatasetReader._task_index_is_channel``).
    """
    require_package("mcap", extra="mcap")
    dst_root = Path(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)
    if not mcap_paths:
        raise ValueError("mcap_paths must be non-empty.")
    if isinstance(tasks, str):
        tasks = [tasks] * len(mcap_paths)
    if len(tasks) != len(mcap_paths):
        raise ValueError(f"tasks must have one entry per episode ({len(mcap_paths)}), got {len(tasks)}.")

    # One access layer for the whole ingest: each source file is opened and its summary
    # parsed once, however many channels read from it (see McapRandomAccess).
    access = McapRandomAccess()
    try:
        _ingest_mcap_episodes(mcap_paths, channels, dst_root, fps, robot_type, tasks, chunk_size, access)
    finally:
        access.close()


def _check_episode_frame_shape(
    feature_shape: tuple[int, ...], frame_shape: tuple[int, ...], c: ChannelSpec, ep_idx: int, src_path: Path
) -> None:
    """A dataset feature has one shape: reject an episode whose camera was recorded at
    another resolution (e.g. episodes from different rigs) instead of storing frames
    that don't match it."""
    if tuple(feature_shape) != frame_shape:
        origin = "its ChannelSpec" if c.shape else "the first episode"
        raise ValueError(
            f"Episode {ep_idx} ({src_path}): channel '{c.key}' (topic '{c.topic}') has frames of shape "
            f"{frame_shape}, but the '{c.key}' feature has shape {tuple(feature_shape)} (from {origin}). "
            "Every episode of a channel must be recorded at the same resolution: ingest episodes with "
            "different camera resolutions into separate datasets."
        )


def _ingest_mcap_episodes(
    mcap_paths: list[Path],
    channels: list[ChannelSpec],
    dst_root: Path,
    fps: int,
    robot_type: str | None,
    tasks: list[str],
    chunk_size: int,
    access: McapRandomAccess,
) -> None:
    features: dict[str, dict] = {}
    for c in channels:
        if c.kind == "video":
            if c.codec is None:
                first = next(
                    (m for p in mcap_paths if (m := access.first_message(p, c.topic)) is not None), None
                )
                if first is None:
                    raise ValueError(f"No messages found on topic '{c.topic}' for channel '{c.key}'.")
                shape = c.shape or load_image_as_numpy(first, dtype=np.uint8, is_depth=False).shape
                features[c.key] = {
                    "dtype": "video",
                    "shape": tuple(shape),
                    "names": ["channels", "height", "width"],
                }
            # GOP (codec is not None) channels get their features entry filled in by the
            # per-episode loop below: build_gop_time_and_keyframe_index already decodes
            # the channel far enough to learn its frame shape.
        else:
            if c.dtype is None or c.shape is None:
                raise ValueError(f"Tabular channel '{c.key}' needs an explicit dtype and shape.")
            features[c.key] = {"dtype": c.dtype, "shape": tuple(c.shape), "names": None}
            if c.codec is not None:
                schema = next(
                    (s for p in mcap_paths if (s := _peek_first_schema(p, c.topic)) is not None), None
                )
                if schema is None:
                    raise ValueError(f"No messages found on topic '{c.topic}' for channel '{c.key}'.")
                features[c.key]["codec"] = c.codec
                features[c.key]["schema_name"] = schema.name
                features[c.key]["schema_encoding"] = schema.encoding
                features[c.key]["schema_data"] = base64.b64encode(schema.data).decode("ascii")
                assert c.field_paths is not None  # enforced by ChannelSpec for tabular codecs
                features[c.key]["field_paths"] = list(c.field_paths)

    task_to_index: dict[str, int] = {}
    tabular_channels = [c for c in channels if not (c.kind == "video" and c.codec is not None)]

    # Tabular channels' log_time_ns is tried via the cheap, decompression-free path
    # first (see McapRandomAccess.log_times): a plain seek+read against
    # mcap's own per-chunk MessageIndex records, which every standard writer emits by
    # default. When it succeeds for every episode of a channel, that channel's index is
    # never persisted to meta/episodes at all -- McapDatasetReader rebuilds it the same
    # way, lazily, on first access (see its module docstring). Message indexing is an
    # all-or-nothing choice a writer makes for the whole file, so if it's missing
    # anywhere for a channel, build_channel_time_index's full decompression is used for
    # every episode of that channel instead, and the result IS persisted -- so that
    # one-time fallback cost is never paid again on every future read.
    maybe_time_index: dict[str, list[np.ndarray | None]] = {
        c.topic: [access.log_times(p, c.topic) for p in mcap_paths] for c in tabular_channels
    }
    needs_persisted_log_time: dict[str, bool] = {
        c.topic: any(arr is None for arr in maybe_time_index[c.topic]) for c in tabular_channels
    }
    fast_time_index: dict[str, list[np.ndarray]] = {
        c.topic: (
            [build_channel_time_index(p, [c.topic])[c.topic] for p in mcap_paths]
            if needs_persisted_log_time[c.topic]
            else [arr for arr in maybe_time_index[c.topic] if arr is not None]
        )
        for c in tabular_channels
    }

    episode_records = []
    abs_idx = 0
    payload_fields = {
        c.key: _video_payload_field(mcap_paths, c)
        for c in channels
        if c.kind == "video" and c.codec is not None
    }
    for ep_idx, (src_path, task) in enumerate(zip(mcap_paths, tasks, strict=True)):
        time_index: dict[str, np.ndarray] = {
            c.topic: fast_time_index[c.topic][ep_idx] for c in tabular_channels
        }
        # GOP-encoded video channels get their log_time_ns index built from a decode
        # pass instead: a plain time index (fast or not) records every message
        # regardless of whether it carries a picture, but a parameter-set-only packet
        # (see build_gop_time_and_keyframe_index) has no frame to serve a grid match, so
        # it must never appear in the index used for matching or episode-boundary
        # intersection.
        gop_kf_positions: dict[str, np.ndarray] = {}
        for c in channels:
            if c.kind == "video" and c.codec is not None:
                time_index[c.topic], gop_kf_positions[c.key], ep_has_bframes, ep_shape = (
                    build_gop_time_and_keyframe_index(
                        src_path, c.topic, c.codec, access, payload_fields[c.key]
                    )
                )
                if ep_has_bframes:
                    raise ValueError(
                        f"Episode {ep_idx} ({src_path}): channel '{c.key}' (topic '{c.topic}') "
                        "contains B-frames, which mcap ingest doesn't support: the reader decodes "
                        "[preceding keyframe, target], and a B-frame can reference a later frame. "
                        "Re-encode the source without B-frames (e.g. h264 with bf=0) before ingesting."
                    )
                if c.key not in features:
                    features[c.key] = {
                        "dtype": "video",
                        "shape": tuple(c.shape or ep_shape),
                        "names": ["channels", "height", "width"],
                        "video_codec": c.codec,
                    }
                    if payload_fields[c.key] is not None:
                        features[c.key]["payload_field"] = payload_fields[c.key]
                _check_episode_frame_shape(features[c.key]["shape"], tuple(ep_shape), c, ep_idx, src_path)
            elif c.kind == "video":
                first = access.first_message(src_path, c.topic)
                if first is not None:
                    shape = load_image_as_numpy(first, dtype=np.uint8, is_depth=False).shape
                    _check_episode_frame_shape(features[c.key]["shape"], tuple(shape), c, ep_idx, src_path)

        missing = [c.key for c in channels if len(time_index[c.topic]) == 0]
        if missing:
            raise ValueError(f"Episode {ep_idx} ({src_path}) has no messages for channel(s) {missing}.")

        ep_start_ns = max(int(time_index[c.topic][0]) for c in channels)
        ep_end_ns = min(int(time_index[c.topic][-1]) for c in channels)
        if ep_end_ns <= ep_start_ns:
            raise ValueError(
                f"Episode {ep_idx} ({src_path}): mapped channels never overlap in time "
                f"(start={ep_start_ns}ns, end={ep_end_ns}ns) -- nothing to ingest."
            )
        n_frames = max(1, round((ep_end_ns - ep_start_ns) / 1e9 * fps) + 1)

        chunk_index, file_index = ep_idx // chunk_size, ep_idx % chunk_size
        dst_path = episode_mcap_path(dst_root, chunk_index, file_index)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)

        task_to_index.setdefault(task, len(task_to_index))
        record = {
            "episode_index": ep_idx,
            "dataset_from_index": abs_idx,
            "dataset_to_index": abs_idx + n_frames,
            MCAP_CHUNK_INDEX_COLUMN: chunk_index,
            MCAP_FILE_INDEX_COLUMN: file_index,
            EPISODE_START_TIME_COLUMN: ep_start_ns,
            "task_index": task_to_index[task],
            "tasks": [task],
        }
        for c in channels:
            if c.kind == "video" and c.codec is not None:
                record[log_time_column(c.key)] = time_index[c.topic].tolist()
                record[keyframe_index_column(c.key)] = gop_kf_positions[c.key].tolist()
            elif needs_persisted_log_time[c.topic]:
                record[log_time_column(c.key)] = time_index[c.topic].tolist()
            # else: lazy channel -- McapDatasetReader rebuilds this on first access.
        episode_records.append(record)
        abs_idx += n_frames

    info = DatasetInfo(
        codebase_version="v3.0",
        fps=fps,
        features={
            **features,
            "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
            "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
            "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
            "index": {"dtype": "int64", "shape": (1,), "names": None},
            "task_index": {"dtype": "int64", "shape": (1,), "names": None},
        },
        total_episodes=len(mcap_paths),
        total_frames=abs_idx,
        total_tasks=len(task_to_index),
        storage_format="mcap",
        video_path=None,
        robot_type=robot_type,
    )
    write_info(info, dst_root)
    tasks_df = pd.DataFrame(
        {"task_index": list(task_to_index.values())}, index=pd.Index(list(task_to_index), name="task")
    )
    write_tasks(tasks_df, dst_root)
    write_episodes(datasets.Dataset.from_list(episode_records), dst_root)
    write_topic_map(dst_root, {c.key: c.topic for c in channels})


# Default-format features keep only these fields: the rest (codec, schema, field paths,
# video_codec) describe how the mcap source stores a feature, not the materialized one.
_DEFAULT_FORMAT_FEATURE_FIELDS = ("dtype", "shape", "names")
_MATERIALIZE_COMPUTED_KEYS = (*_COMPUTED_KEYS, "task_index")


def materialize_mcap_dataset(
    src_root: Path,
    dst_root: Path,
    repo_id: str = "materialized/mcap",
    use_videos: bool = True,
    batch_size: int = 256,
    tolerance_s: float = 1e-4,
    rgb_encoder: RGBEncoderConfig | None = None,
    num_workers: int = 1,
    encoder_threads: int | None = None,
) -> LeRobotDataset:
    """Materialize an mcap-format LeRobotDataset into the default parquet/mp4 format.

    The reverse of :func:`convert_lerobot_dataset_to_mcap`: resamples every channel onto
    the dataset's fixed-rate grid exactly as ``McapDatasetReader`` does (nearest message
    within ``tolerance_s``), then writes the default layout directly -- parquet data
    files, one mp4 per camera and file, episode metadata, stats and ``info.json`` --
    without going through ``add_frame``/``save_episode``. Per episode:

    - tabular channels: only the matched messages are fetched (by mcap message-index
      offset) and decoded, then written as columns;
    - GOP-encoded cameras: each is decoded once, from the keyframe preceding the
      episode's first frame to its last, and every decoded frame goes straight to the
      encoder (repeated where the grid needs it twice) without an RGB round trip;
    - stats follow :func:`compute_episode_stats` (sampled, downsampled frames for video).

    Cameras of an episode encode concurrently; ``num_workers > 1`` also converts
    episodes in parallel worker processes. ``rgb_encoder`` defaults to
    :func:`~lerobot.configs.video.rgb_encoder_defaults`, as for recorded datasets.
    ``encoder_threads`` is each encoder's thread count; by default the CPU cores are
    split between the ``num_workers x cameras`` encoders running at once (an encoder
    left to size itself to the whole machine oversubscribes it, and SVT-AV1 can fail
    to allocate its buffers).

    ``use_videos=False`` (images stored in parquet) goes through the regular
    ``add_frame``/``save_episode`` writer instead, reading ``batch_size`` frames at a
    time.

    ``tolerance_s`` must be generous enough to cover the source recording's real
    jitter/multi-rate gaps -- pass the same value you'd use to read ``src_root``
    directly, not the default reader's tight default.
    """
    require_package("mcap", extra="mcap")
    src_root, dst_root = Path(src_root), Path(dst_root)
    if not use_videos:
        return _materialize_via_writer(src_root, dst_root, repo_id, False, batch_size, tolerance_s)

    reader = _open_mcap_reader(src_root, repo_id, tolerance_s)
    meta = reader.meta
    encoder = rgb_encoder if rgb_encoder is not None else rgb_encoder_defaults()
    if encoder_threads is None:
        concurrent_encoders = max(num_workers, 1) * max(len(reader._video_keys), 1)
        encoder_threads = max(1, (os.cpu_count() or 1) // concurrent_encoders)
    features = {
        key: {field: ft[field] for field in _DEFAULT_FORMAT_FEATURE_FIELDS if field in ft}
        for key, ft in meta.features.items()
        if key not in _MATERIALIZE_COMPUTED_KEYS
    }
    dst_meta = LeRobotDatasetMetadata.create(
        repo_id=repo_id,
        fps=meta.fps,
        features=features,
        robot_type=meta.robot_type,
        root=dst_root,
        use_videos=True,
    )
    tmp_dir = Path(tempfile.mkdtemp(prefix=".materialize-", dir=dst_root))
    try:
        writer = _DefaultFormatWriter(dst_meta, encoder)
        for episode in _materialized_episodes(
            reader, src_root, repo_id, tolerance_s, tmp_dir, encoder, encoder_threads, num_workers
        ):
            writer.add_episode(episode)
        writer.finish()
    finally:
        reader.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return LeRobotDataset(repo_id, root=dst_root)


def _open_mcap_reader(src_root: Path, repo_id: str, tolerance_s: float) -> McapDatasetReader:
    src = LeRobotDataset(
        repo_id, root=src_root, return_uint8=True, tolerance_s=tolerance_s, video_backend="pyav"
    )
    if src.meta.storage_format != "mcap":
        raise ValueError(f"Expected an mcap-format dataset, got storage_format={src.meta.storage_format!r}.")
    reader = src._ensure_reader()
    assert isinstance(reader, McapDatasetReader)
    return reader


@dataclass
class _MaterializedEpisode:
    """One episode resampled onto the grid: tabular columns, per-frame task, and one
    encoded mp4 (plus its stats) per camera, written to a temporary directory."""

    ep_idx: int
    length: int
    columns: dict[str, np.ndarray]
    tasks: list[str]
    video_paths: dict[str, Path]
    video_stats: dict[str, dict[str, np.ndarray]]


def _materialized_episodes(
    reader: McapDatasetReader,
    src_root: Path,
    repo_id: str,
    tolerance_s: float,
    tmp_dir: Path,
    encoder: RGBEncoderConfig,
    encoder_threads: int,
    num_workers: int,
) -> Iterator[_MaterializedEpisode]:
    """Every episode, in order: in this process, or in ``num_workers`` spawned processes
    (spawn, not fork: the parent may already run decoder/encoder threads)."""
    episode_indices = range(reader.meta.total_episodes)
    if num_workers <= 1:
        for ep_idx in episode_indices:
            yield _materialize_episode(reader, ep_idx, tmp_dir, encoder, encoder_threads)
        return
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_materialize_worker,
        initargs=(src_root, repo_id, tolerance_s),
    ) as pool:
        yield from pool.map(
            _materialize_episode_in_worker,
            episode_indices,
            itertools.repeat(tmp_dir),
            itertools.repeat(encoder),
            itertools.repeat(encoder_threads),
        )


_WORKER_READER: McapDatasetReader | None = None


def _init_materialize_worker(src_root: Path, repo_id: str, tolerance_s: float) -> None:
    global _WORKER_READER
    _WORKER_READER = _open_mcap_reader(src_root, repo_id, tolerance_s)


def _materialize_episode_in_worker(
    ep_idx: int, tmp_dir: Path, encoder: RGBEncoderConfig, encoder_threads: int
) -> _MaterializedEpisode:
    assert _WORKER_READER is not None, "_init_materialize_worker must run first"
    return _materialize_episode(_WORKER_READER, ep_idx, tmp_dir, encoder, encoder_threads)


def _materialize_episode(
    reader: McapDatasetReader, ep_idx: int, tmp_dir: Path, encoder: RGBEncoderConfig, encoder_threads: int
) -> _MaterializedEpisode:
    start, end = reader._episode_bounds(ep_idx)
    grid: np.ndarray = np.arange(start, end, dtype=np.int64)
    matched = {key: reader._match_targets(ep_idx, key, grid) for key in reader._stored_keys}

    # Tabular channels and per-message-image cameras: fetch exactly the matched messages.
    fetch_keys = reader._tabular_keys + [k for k in reader._video_keys if k not in reader._gop_codec]
    fetched = (
        reader._fetch_episode_messages(ep_idx, {key: set(matched[key].values()) for key in fetch_keys})
        if fetch_keys
        else {}
    )

    video_paths = {key: tmp_dir / f"episode_{ep_idx:06d}_{key}.mp4" for key in reader._video_keys}
    with ThreadPoolExecutor(max_workers=max(len(video_paths), 1)) as camera_pool:
        futures = {
            key: camera_pool.submit(
                _encode_episode_camera,
                reader,
                ep_idx,
                key,
                [matched[key][int(g)] for g in grid],
                fetched.get(key, {}),
                out_path,
                encoder,
                encoder_threads,
            )
            for key, out_path in video_paths.items()
        }
        # Tabular decode runs while the cameras encode.
        columns: dict[str, np.ndarray] = {}
        for key in reader._tabular_keys:
            decoded = {ns: reader._decode_message(key, data) for ns, data in fetched[key].items()}
            columns[key] = np.stack([decoded[matched[key][int(g)]] for g in grid])
        video_stats = {key: future.result() for key, future in futures.items()}

    if "task_index" in columns:
        task_indices: np.ndarray = columns.pop("task_index").astype(np.int64).reshape(len(grid))
    else:
        task_indices = np.full(len(grid), int(reader._task_index_per_episode[ep_idx]))
    tasks = [reader._task_names[int(i)] for i in task_indices]
    return _MaterializedEpisode(ep_idx, len(grid), columns, tasks, video_paths, video_stats)


def _encode_episode_camera(
    reader: McapDatasetReader,
    ep_idx: int,
    key: str,
    slot_ns: list[int],
    fetched: dict[int, bytes],
    out_path: Path,
    encoder: RGBEncoderConfig,
    encoder_threads: int,
) -> dict[str, np.ndarray]:
    """Encode one camera's episode at one frame per grid slot (``slot_ns[i]`` is the
    matched message for slot ``i``); returns its :func:`compute_episode_stats`-style
    stats. A GOP-encoded camera is decoded once, in order, from the keyframe preceding
    the first slot's frame."""
    fps = reader.meta.fps
    n = len(slot_ns)
    expected_hw = reader.meta.features[key]["shape"][1:]
    sampled = set(sample_indices(n))
    samples: list[np.ndarray] = []
    container = av.open(str(out_path), "w", options={"movflags": "faststart"})
    stream: av.video.stream.VideoStream | None = None
    next_slot = 0

    def emit_until(ns: int, frame: av.VideoFrame) -> None:
        """Encode ``frame`` for every next slot matched to message ``ns``."""
        nonlocal stream, next_slot
        while next_slot < n and slot_ns[next_slot] == ns:
            if stream is None:
                if (frame.height, frame.width) != tuple(expected_hw):
                    raise ValueError(
                        f"Episode {ep_idx}, '{key}': frames are {frame.height}x{frame.width}, but the "
                        f"feature's shape is {tuple(reader.meta.features[key]['shape'])}."
                    )
                stream = container.add_stream(
                    encoder.vcodec, fps, options=encoder.get_codec_options(encoder_threads, as_strings=True)
                )
                stream.pix_fmt = encoder.pix_fmt
                stream.width, stream.height = frame.width, frame.height
                stream.time_base = Fraction(1, fps)
            if next_slot in sampled:
                rgb = np.transpose(frame.to_ndarray(format="rgb24"), (2, 0, 1))
                samples.append(auto_downsample_height_width(rgb))
            out = frame if frame.format.name == encoder.pix_fmt else frame.reformat(format=encoder.pix_fmt)
            out.pts, out.time_base = next_slot, Fraction(1, fps)
            container.mux(stream.encode(out))
            next_slot += 1

    try:
        if key in reader._gop_codec:
            log_times = reader._log_time_ns[key][ep_idx]
            kf_positions = reader._kf_positions[key][ep_idx]
            first, last = (int(np.searchsorted(log_times, ns)) for ns in (slot_ns[0], slot_ns[-1]))
            first_kf = int(kf_positions[max(int(np.searchsorted(kf_positions, first, side="right")) - 1, 0)])
            path = episode_mcap_path(
                reader.root, int(reader._mcap_chunk[ep_idx]), int(reader._mcap_file[ep_idx])
            )
            topic = reader._topics[key]
            messages = reader._mcap.fetch_range(
                path, [topic], int(log_times[first_kf]), int(log_times[last])
            )[topic]
            frames = reader._decode_messages(messages, key)
            try:
                for ns, frame in frames:
                    assert isinstance(frame, av.VideoFrame)  # pyav reader: frames as decoded
                    emit_until(ns, frame)
                    if next_slot == n:
                        break
            finally:
                frames.close()
        else:
            for ns in dict.fromkeys(slot_ns):  # distinct matched messages, in slot order
                chw = reader._decode_message(key, fetched[ns])
                emit_until(
                    ns, av.VideoFrame.from_ndarray(np.ascontiguousarray(chw.transpose(1, 2, 0)), "rgb24")
                )
        if next_slot != n:
            raise RuntimeError(
                f"Episode {ep_idx}, '{key}': only {next_slot}/{n} grid frames could be encoded."
            )
        assert stream is not None
        container.mux(stream.encode())
    finally:
        container.close()

    stats = get_feature_stats(
        np.stack(samples), axis=(0, 2, 3), keepdims=True, quantile_list=DEFAULT_QUANTILES
    )
    stats["count"] = np.array([n])
    return {k: v if k == "count" else np.squeeze(v / 255.0, axis=0) for k, v in stats.items()}


@dataclass
class _VideoFileGroup:
    """Episodes of one camera waiting to be concatenated into the same mp4 file."""

    chunk_idx: int = 0
    file_idx: int = 0
    paths: list[Path] = field(default_factory=list)
    size_mb: float = 0.0
    duration_s: float = 0.0


class _DefaultFormatWriter:
    """Writes materialized episodes in the default layout, with the same file rollover
    rules as :class:`~lerobot.datasets.dataset_writer.DatasetWriter`: data parquet files
    are appended per episode; each camera's episode mp4s are concatenated once per
    output file instead of once per episode."""

    def __init__(self, meta: LeRobotDatasetMetadata, encoder: RGBEncoderConfig):
        self.meta = meta
        self.encoder = encoder
        self.hf_features = get_hf_features_from_features(meta.features)
        self.total_frames = 0
        self._pq_writer: pq.ParquetWriter | None = None
        self._pq_path: Path | None = None
        self._data_chunk_idx, self._data_file_idx, self._data_file_start = 0, 0, 0
        self._videos = {key: _VideoFileGroup() for key in meta.video_keys}

    def add_episode(self, episode: _MaterializedEpisode) -> None:
        n, ep_idx = episode.length, episode.ep_idx
        if ep_idx != self.meta.total_episodes:
            raise RuntimeError(
                f"Episodes must be added in order: got {ep_idx}, expected {self.meta.total_episodes}."
            )
        episode_tasks = list(dict.fromkeys(episode.tasks))
        self.meta.save_episode_tasks(episode_tasks)

        ep_data: dict[str, list[str] | np.ndarray] = dict(episode.columns)
        ep_data["timestamp"] = np.arange(n) / self.meta.fps
        ep_data["frame_index"] = np.arange(n)
        ep_data["episode_index"] = np.full(n, ep_idx)
        ep_data["index"] = np.arange(self.total_frames, self.total_frames + n)
        ep_data["task_index"] = np.array([self.meta.get_task_index(task) for task in episode.tasks])
        stats = compute_episode_stats(ep_data, self.meta.features)
        stats.update(episode.video_stats)

        ep_metadata = self._write_data(ep_data, n)
        for key, path in episode.video_paths.items():
            ep_metadata.update(self._add_video(key, path))
        self.meta.save_episode(ep_idx, n, episode_tasks, stats, ep_metadata)
        self.total_frames += n

    def _write_data(self, ep_data: Mapping[str, list[str] | np.ndarray], n: int) -> dict:
        table = datasets.Dataset.from_dict(
            {k: ep_data[k] for k in self.hf_features}, features=self.hf_features
        ).with_format("arrow")[:]
        if self._pq_writer is not None and self._pq_path is not None:
            size_mb = get_file_size_in_mb(self._pq_path)
            frames_in_file = self.total_frames - self._data_file_start
            per_frame_mb = size_mb / frames_in_file if frames_in_file else 0.0
            if size_mb + per_frame_mb * n >= self.meta.data_files_size_in_mb:
                self._pq_writer.close()
                self._pq_writer = None
                self._data_chunk_idx, self._data_file_idx = update_chunk_file_indices(
                    self._data_chunk_idx, self._data_file_idx, self.meta.chunks_size
                )
                self._data_file_start = self.total_frames
        if self._pq_writer is None:
            self._pq_path = self.meta.root / self.meta.data_path.format(
                chunk_index=self._data_chunk_idx, file_index=self._data_file_idx
            )
            self._pq_path.parent.mkdir(parents=True, exist_ok=True)
            self._pq_writer = pq.ParquetWriter(
                self._pq_path, schema=table.schema, compression="snappy", use_dictionary=True
            )
        # One row group per episode, as DatasetWriter writes it.
        self._pq_writer.write_table(table, row_group_size=table.num_rows or None)
        return {
            "data/chunk_index": self._data_chunk_idx,
            "data/file_index": self._data_file_idx,
            "dataset_from_index": self.total_frames,
            "dataset_to_index": self.total_frames + n,
        }

    def _add_video(self, key: str, path: Path) -> dict:
        group = self._videos[key]
        size_mb, duration_s = get_file_size_in_mb(path), get_video_duration_in_s(path)
        if group.paths and group.size_mb + size_mb >= self.meta.video_files_size_in_mb:
            self._flush_video(key)
            group.chunk_idx, group.file_idx = update_chunk_file_indices(
                group.chunk_idx, group.file_idx, self.meta.chunks_size
            )
            group.size_mb, group.duration_s = 0.0, 0.0
        from_timestamp = group.duration_s
        group.paths.append(path)
        group.size_mb += size_mb
        group.duration_s += duration_s
        return {
            f"videos/{key}/chunk_index": group.chunk_idx,
            f"videos/{key}/file_index": group.file_idx,
            f"videos/{key}/from_timestamp": from_timestamp,
            f"videos/{key}/to_timestamp": group.duration_s,
        }

    def _flush_video(self, key: str) -> None:
        group = self._videos[key]
        if not group.paths:
            return
        assert self.meta.video_path is not None
        out_path = self.meta.root / self.meta.video_path.format(
            video_key=key, chunk_index=group.chunk_idx, file_index=group.file_idx
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if len(group.paths) == 1:
            shutil.move(str(group.paths[0]), str(out_path))
        else:
            concatenate_video_files(group.paths, out_path)
        group.paths = []

    def finish(self) -> None:
        if self._pq_writer is not None:
            self._pq_writer.close()
            self._pq_writer = None
        for key in self._videos:
            self._flush_video(key)
        if self.meta.total_episodes:
            self.meta.update_video_info(video_encoder=self.encoder)
            write_info(self.meta.info, self.meta.root)
        self.meta.finalize()


def _materialize_via_writer(
    src_root: Path,
    dst_root: Path,
    repo_id: str,
    use_videos: bool,
    batch_size: int,
    tolerance_s: float,
) -> LeRobotDataset:
    """``materialize_mcap_dataset`` through the regular ``add_frame``/``save_episode``
    writer: used for ``use_videos=False`` (images stored in parquet)."""
    src = LeRobotDataset(repo_id, root=src_root, return_uint8=True, tolerance_s=tolerance_s)
    meta = src.meta
    if meta.storage_format != "mcap":
        raise ValueError(f"Expected an mcap-format dataset, got storage_format={meta.storage_format!r}.")

    features = {
        key: {field: ft[field] for field in _DEFAULT_FORMAT_FEATURE_FIELDS if field in ft}
        for key, ft in meta.features.items()
        if key not in _MATERIALIZE_COMPUTED_KEYS
    }
    dst = LeRobotDataset.create(
        repo_id=repo_id,
        fps=meta.fps,
        features=features,
        root=dst_root,
        use_videos=use_videos,
        robot_type=meta.robot_type,
        # Feed decoded frames straight to the video encoder instead of round-tripping
        # them through a PNG file per frame. encoder_drop_on_full=False: this is an
        # offline conversion, a dropped frame would silently shorten the video.
        streaming_encoding=use_videos,
        encoder_drop_on_full=False,
    )
    # Shape-(1,) tabular features round-trip as 0-dim tensors on read (see
    # mcap_backend._feature_shapes), but add_frame/validate_frame expects the
    # declared shape literally -- reshape scalars back to (1,) before writing.
    tabular_shapes = {
        k: tuple(v.get("shape") or ()) for k, v in features.items() if v["dtype"] not in ("video", "image")
    }

    for ep_idx in range(meta.total_episodes):
        ep = meta.episodes[ep_idx]
        start, end = int(ep["dataset_from_index"]), int(ep["dataset_to_index"])
        for batch_start in range(start, end, batch_size):
            indices = list(range(batch_start, min(batch_start + batch_size, end)))
            for item in src.__getitems__(indices):
                frame = {}
                for k in features:
                    shape = tabular_shapes.get(k)
                    frame[k] = item[k].reshape(shape) if shape else item[k]
                frame["task"] = item["task"]
                dst.add_frame(frame)
        dst.save_episode()
    dst.finalize()
    return LeRobotDataset(repo_id, root=dst_root)
