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

"""Helpers for the mcap dataset reader.

Everything the ``"mcap"`` storage format needs outside the reader class: topic
naming, raw tensor (de)serialization, the on-disk path convention (one mcap file per
episode, located the same way ``videos/{key}/chunk_index`` locates an mp4 file in the
default/lance formats), index-based random access to mcap messages
(:class:`McapRandomAccess`), and the GOP video mux/demux/decode helpers shared by
ingest and the reader.
"""

from __future__ import annotations

import functools
import inspect
import io
import json
import struct
import threading
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, NamedTuple

import numpy as np

from lerobot.utils.import_utils import _av_available, _mcap_available, require_package

from .utils import CHUNK_FILE_PATTERN, DATA_DIR

if TYPE_CHECKING or _mcap_available:
    from mcap.reader import SeekingReader, make_reader
if TYPE_CHECKING or _av_available:
    import av
if TYPE_CHECKING:
    from torchcodec.decoders import RawFrame

# One mcap file per episode, chunked the same way as the default/lance formats.
DEFAULT_MCAP_PATH = DATA_DIR + "/" + CHUNK_FILE_PATTERN + ".mcap"

# meta/episodes columns this format adds on top of dataset_from_index/dataset_to_index.
MCAP_CHUNK_INDEX_COLUMN = "mcap/chunk_index"
MCAP_FILE_INDEX_COLUMN = "mcap/file_index"
EPISODE_START_TIME_COLUMN = "episode_start_time_ns"

# Optional key -> physical mcap topic map. Datasets built by convert_lerobot_dataset_to_mcap
# don't need one (topic_for_key's convention is used directly); datasets ingested from
# externally-recorded .mcap files (arbitrary topic names, e.g. "/camera/rgb/image_raw")
# carry one so the raw files can be used as-is -- no re-encode just to rename topics.
TOPIC_MAP_PATH = "meta/mcap_topics.json"


def write_topic_map(root: Path, topics: dict[str, str]) -> None:
    path = root / TOPIC_MAP_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(topics, indent=2, sort_keys=True))


def load_topic_map(root: Path) -> dict[str, str]:
    path = root / TOPIC_MAP_PATH
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def topic_for_key(key: str) -> str:
    """Feature key -> mcap topic, e.g. ``observation.state`` -> ``/observation/state``."""
    return "/" + key.replace(".", "/")


def key_for_topic(topic: str) -> str:
    """Inverse of :func:`topic_for_key`."""
    return topic.lstrip("/").replace("/", ".")


def log_time_column(key: str) -> str:
    """The ``meta/episodes`` column holding a channel's per-episode message timestamps."""
    return f"mcap/{key}/log_time_ns"


def keyframe_index_column(key: str) -> str:
    """The ``meta/episodes`` column holding a GOP-encoded video channel's per-episode
    keyframe positions -- indices into that channel's own ``log_time_column`` array
    (mcap's unit of fetch is already a message, so there's no byte offset to store here,
    unlike the lance backend's ``kf_positions``)."""
    return f"mcap/{key}/kf_indices"


def pack_tensor(array: np.ndarray) -> bytes:
    """Pack a numpy array into raw contiguous bytes for a tabular mcap message."""
    return np.ascontiguousarray(array).tobytes()


def unpack_tensor(data: bytes, dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
    """Inverse of :func:`pack_tensor`."""
    return np.frombuffer(data, dtype=dtype).reshape(shape)


def channel_schema_json(dtype: str, shape: tuple[int, ...]) -> bytes:
    """Self-describing schema payload for a tabular channel (external inspectability only;
    the reader never parses this back — it trusts ``meta.features[key]`` instead)."""
    return json.dumps({"dtype": dtype, "shape": list(shape)}).encode("utf-8")


def episode_mcap_path(root: Path, chunk_index: int, file_index: int) -> Path:
    return root / DEFAULT_MCAP_PATH.format(chunk_index=chunk_index, file_index=file_index)


def build_channel_time_index(mcap_path: str | Path, topics: list[str]) -> dict[str, np.ndarray]:
    """One streaming pass over ``mcap_path``; returns ``{topic: sorted log_time_ns array}``.

    Decompresses every chunk that contains any of ``topics``: the fallback for files
    written without per-chunk message indexes, where
    :meth:`McapRandomAccess.log_times` returns ``None``.
    """
    require_package("mcap", extra="mcap")
    times: dict[str, list[int]] = {topic: [] for topic in topics}
    with open(mcap_path, "rb") as f:
        reader = make_reader(f)
        for _schema, channel, message in reader.iter_messages(topics=list(topics)):
            times[channel.topic].append(message.log_time)
    return {topic: np.array(sorted(values), dtype=np.int64) for topic, values in times.items()}


# Upper bound for "every message" time ranges: mcap log times are u64, but every index
# array here is int64 (ns since the Unix epoch fit until the year 2262).
_MAX_LOG_TIME = np.iinfo(np.int64).max


class TopicMessageTable(NamedTuple):
    """Every message of one channel in one mcap file, as parallel arrays sorted by
    ``(log_time, chunk file offset, offset within chunk)`` -- exactly the order
    ``iter_messages(log_time_order=True)`` yields them in, ties included.

    ``chunk`` indexes into ``summary.chunk_indexes``; ``offset`` is the message
    record's byte offset inside that chunk's *decompressed* records buffer, as stored
    by mcap's own ``MessageIndex``. Together they locate any message's bytes with one
    chunk decompression and a slice, no record parsing."""

    log_time: np.ndarray  # int64
    chunk: np.ndarray  # int64
    offset: np.ndarray  # int64


def _read_topic_message_table(f: BinaryIO, summary: Any, topic: str) -> TopicMessageTable | None:
    """Build ``topic``'s :class:`TopicMessageTable` from the ``MessageIndex`` records
    alone: each chunk's ``ChunkIndex.message_index_offsets[channel_id]`` points straight
    at that channel's record (opcode byte, 8-byte length, body), read with one seek --
    no chunk is ever decompressed.

    Returns ``None`` if the file has no summary section (e.g. streamed/truncated), or
    any chunk's index is missing entirely (message indexing was disabled for the whole
    file at write time: an mcap per-chunk index is an all-or-nothing choice, never
    written for some chunks and not others, so finding one empty one means none of them
    have it). A chunk simply not containing this particular channel is not that case --
    ``message_index_offsets`` not having this channel's id, while still being
    non-empty, means exactly that. An unknown topic gets an empty table.
    """
    from mcap.data_stream import ReadDataStream
    from mcap.opcode import Opcode
    from mcap.records import MessageIndex

    if summary is None or len(summary.chunk_indexes) == 0:
        return None
    empty = np.array([], dtype=np.int64)
    channel_id = next((cid for cid, ch in summary.channels.items() if ch.topic == topic), None)
    if channel_id is None:
        return TopicMessageTable(empty, empty, empty)
    times: list[int] = []
    chunks: list[int] = []
    chunk_starts: list[int] = []
    offsets: list[int] = []
    for chunk_idx, chunk_index in enumerate(summary.chunk_indexes):
        index_offset = chunk_index.message_index_offsets.get(channel_id)
        if index_offset is None:
            if len(chunk_index.message_index_offsets) == 0:
                return None
            continue  # channel legitimately absent from this one chunk
        f.seek(index_offset)
        head = f.read(9)
        if len(head) != 9 or head[0] != Opcode.MESSAGE_INDEX:
            return None
        (length,) = struct.unpack_from("<Q", head, 1)
        record = MessageIndex.read(ReadDataStream(io.BytesIO(f.read(length))))
        for ts, offset in record.records:
            times.append(ts)
            chunks.append(chunk_idx)
            chunk_starts.append(chunk_index.chunk_start_offset)
            offsets.append(offset)
    if not times:
        return TopicMessageTable(empty, empty, empty)
    t = np.array(times, dtype=np.int64)
    c = np.array(chunks, dtype=np.int64)
    o = np.array(offsets, dtype=np.int64)
    order = np.lexsort((o, np.array(chunk_starts, dtype=np.int64), t))
    return TopicMessageTable(t[order], c[order], o[order])


def _time_range_kwargs(lo_ns: int, hi_ns: int) -> dict[str, int]:
    """Inclusive ``[lo_ns, hi_ns]`` as ``iter_messages`` keyword arguments: mcap>=1.6's
    ``starting_at``/``ending_at`` when available (``start_time``/``end_time`` are
    deprecated there, and warn on every call), else the older exclusive-end pair."""
    if _MCAP_HAS_INCLUSIVE_RANGE:
        return {"starting_at": lo_ns, "ending_at": hi_ns}
    return {"start_time": lo_ns, "end_time": hi_ns + 1}


_MCAP_HAS_INCLUSIVE_RANGE = (
    _mcap_available and "starting_at" in inspect.signature(SeekingReader.iter_messages).parameters
)


def _decompress_chunk_records(compression: str, data: memoryview, uncompressed_size: int) -> bytes:
    """A chunk's decompressed records buffer -- the same decompression mcap's own
    ``get_chunk_data_stream`` performs, minus the wrapping stream, since
    :class:`McapRandomAccess` slices records out of it directly by offset."""
    if compression == "zstd":
        import zstandard

        return zstandard.decompress(data, max_output_size=uncompressed_size)
    if compression == "lz4":
        import lz4.frame

        return lz4.frame.decompress(data)
    if compression == "":
        return bytes(data)
    raise ValueError(f"Unsupported mcap chunk compression {compression!r}.")


@dataclass
class _EpisodeFileIndex:
    summary: Any  # mcap Summary, or None for a file without a summary section
    tables: dict[str, TopicMessageTable | None] = field(default_factory=dict)


class McapRandomAccess:
    """Random access to messages of many per-episode mcap files, using mcap's own indexes
    as far as they go instead of ``iter_messages``' decompress-and-parse-everything scan.

    ``iter_messages`` uses only the chunk-level index (time span + which channels a chunk
    contains): every candidate chunk is decompressed *and then every record in it parsed in
    Python*, topic filtering happening only afterward -- in a chunk mostly filled with
    camera payloads, reading one tabular message parses hundreds of unrelated records.
    This class goes one index level further down, to the per-chunk ``MessageIndex``
    records (see :class:`TopicMessageTable`): a message's bytes are one decompression
    plus a slice away. On top of that it keeps, per process:

    - the parsed summary and every topic table built so far, for up to
      ``max_indexed_files`` files (LRU), so the summary isn't re-parsed on every fetch;
    - up to ``max_open_files`` open file handles (LRU);
    - up to ``chunk_cache_bytes`` of decompressed chunks (LRU) -- consecutive frames
      usually share a chunk, so sequential reads would otherwise re-decompress the same
      chunk once per frame.

    Files without message indexes (see :func:`_read_topic_message_table`) fall back to
    ``iter_messages`` on the cached handle, with results identical either way.

    Thread-safe (the reader fetches several episodes in parallel): file I/O and cache
    bookkeeping happen under one lock, decompression outside it. Pickles to an empty
    instance with the same limits, so each DataLoader worker opens its own handles.
    """

    def __init__(
        self,
        max_open_files: int = 16,
        max_indexed_files: int = 256,
        chunk_cache_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self.max_open_files = max_open_files
        self.max_indexed_files = max_indexed_files
        self.chunk_cache_bytes = chunk_cache_bytes
        self._init_state()

    def _init_state(self) -> None:
        self._lock = threading.Lock()
        self._handles: OrderedDict[Path, BinaryIO] = OrderedDict()
        self._files: OrderedDict[Path, _EpisodeFileIndex] = OrderedDict()
        self._chunks: OrderedDict[tuple[Path, int], bytes] = OrderedDict()
        self._chunk_bytes = 0

    def __getstate__(self) -> dict:
        return {
            "max_open_files": self.max_open_files,
            "max_indexed_files": self.max_indexed_files,
            "chunk_cache_bytes": self.chunk_cache_bytes,
        }

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._init_state()

    def close(self) -> None:
        """Close every open handle and drop every cache; later calls reopen lazily."""
        with self._lock:
            for f in self._handles.values():
                f.close()
        self._init_state()

    # -- internals; every _locked_* method expects self._lock held -------------------

    def _locked_handle(self, path: Path) -> BinaryIO:
        f = self._handles.get(path)
        if f is not None:
            self._handles.move_to_end(path)
            return f
        f = open(path, "rb")  # noqa: SIM115 -- lifetime managed by the LRU / close()
        self._handles[path] = f
        while len(self._handles) > self.max_open_files:
            _, evicted = self._handles.popitem(last=False)
            evicted.close()
        return f

    def _locked_reader(self, path: Path) -> Any:
        """A fresh mcap reader over ``path``'s cached handle. ``SeekingReader`` checks the
        file's magic bytes at the stream's *current* position on construction, so a
        reused handle must be rewound first."""
        f = self._locked_handle(path)
        f.seek(0)
        return make_reader(f)

    def _locked_file_index(self, path: Path) -> _EpisodeFileIndex:
        index = self._files.get(path)
        if index is not None:
            self._files.move_to_end(path)
            return index
        index = _EpisodeFileIndex(summary=self._locked_reader(path).get_summary())
        self._files[path] = index
        while len(self._files) > self.max_indexed_files:
            self._files.popitem(last=False)
        return index

    def _locked_table(self, path: Path, topic: str) -> TopicMessageTable | None:
        index = self._locked_file_index(path)
        if topic not in index.tables:
            index.tables[topic] = _read_topic_message_table(self._locked_handle(path), index.summary, topic)
        return index.tables[topic]

    def _chunk_records(self, path: Path, chunk_idx: int) -> bytes:
        cache_key = (path, chunk_idx)
        with self._lock:
            cached = self._chunks.get(cache_key)
            if cached is not None:
                self._chunks.move_to_end(cache_key)
                return cached
            chunk_index = self._locked_file_index(path).summary.chunk_indexes[chunk_idx]
            f = self._locked_handle(path)
            f.seek(chunk_index.chunk_start_offset)
            raw = f.read(chunk_index.chunk_length)
        records = _decompress_chunk_records(*_parse_chunk_record(raw))
        if len(records) <= self.chunk_cache_bytes:
            with self._lock:
                if cache_key not in self._chunks:
                    self._chunks[cache_key] = records
                    self._chunk_bytes += len(records)
                while self._chunk_bytes > self.chunk_cache_bytes:
                    _, evicted = self._chunks.popitem(last=False)
                    self._chunk_bytes -= len(evicted)
        return records

    def _slice_messages(
        self,
        path: Path,
        topic: str,
        table: TopicMessageTable,
        rows: np.ndarray,
        records_by_chunk: dict[int, bytes],
    ) -> list[tuple[int, bytes]]:
        """``(log_time, payload)`` for the given table rows, in row order. Each distinct
        chunk is decompressed (or served from cache) once per ``records_by_chunk`` --
        callers share one across every topic of a single fetch."""
        out: list[tuple[int, bytes]] = []
        for row in rows.tolist():
            chunk_idx = int(table.chunk[row])
            records = records_by_chunk.get(chunk_idx)
            if records is None:
                records = records_by_chunk[chunk_idx] = self._chunk_records(path, chunk_idx)
            log_time = int(table.log_time[row])
            out.append((log_time, _message_payload_at(records, int(table.offset[row]), log_time, topic)))
        return out

    def _locked_iter_range(
        self, path: Path, topics: list[str], lo_ns: int, hi_ns: int
    ) -> list[tuple[str, int, bytes]]:
        reader = self._locked_reader(path)
        return [
            (channel.topic, message.log_time, message.data)
            for _schema, channel, message in reader.iter_messages(
                topics=topics, log_time_order=True, **_time_range_kwargs(lo_ns, hi_ns)
            )
        ]

    # -- public API ------------------------------------------------------------------

    def log_times(self, path: Path, topic: str) -> np.ndarray | None:
        """``topic``'s sorted ``log_time_ns`` array (every message, duplicates kept), or
        ``None`` if ``path`` carries no usable message indexes."""
        with self._lock:
            table = self._locked_table(Path(path), topic)
        return None if table is None else table.log_time

    def fetch_at(self, path: Path, wanted: dict[str, Iterable[int]]) -> dict[str, dict[int, bytes]]:
        """``{topic: {log_time: payload}}`` for exactly the requested timestamps --
        timestamps with no message are simply absent. For several messages sharing one
        timestamp, the last one in ``iter_messages(log_time_order=True)`` order wins,
        matching what a dict filled from that scan would hold."""
        path = Path(path)
        with self._lock:
            tables = {topic: self._locked_table(path, topic) for topic in wanted}
        if any(table is None for table in tables.values()):
            all_ns = [ns for ns_set in wanted.values() for ns in ns_set]
            if not all_ns:
                return {topic: {} for topic in wanted}
            with self._lock:
                scanned = self._locked_iter_range(path, list(wanted), min(all_ns), max(all_ns))
            wanted_sets = {topic: set(ns) for topic, ns in wanted.items()}
            out: dict[str, dict[int, bytes]] = {topic: {} for topic in wanted}
            for topic, log_time, data in scanned:
                if log_time in wanted_sets[topic]:
                    out[topic][log_time] = data
            return out

        out = {}
        records_by_chunk: dict[int, bytes] = {}
        for topic, ns_iter in wanted.items():
            table = tables[topic]
            assert table is not None
            if len(table.log_time) == 0:
                out[topic] = {}
                continue
            ns = np.unique(np.fromiter(ns_iter, dtype=np.int64))
            # side="right" - 1: the LAST row with that timestamp (see docstring).
            rows = np.asarray(np.searchsorted(table.log_time, ns, side="right"), dtype=np.int64) - 1
            in_bounds = rows >= 0
            found = in_bounds & (table.log_time[np.where(in_bounds, rows, 0)] == ns)
            out[topic] = dict(self._slice_messages(path, topic, table, rows[found], records_by_chunk))
        return out

    def fetch_range(
        self, path: Path, topics: list[str], lo_ns: int, hi_ns: int
    ) -> dict[str, list[tuple[int, bytes]]]:
        """Every message of each topic with ``lo_ns <= log_time <= hi_ns``, per topic, in
        ``iter_messages(log_time_order=True)`` order. A chunk holding several topics'
        messages is decompressed once for all of them."""
        path = Path(path)
        with self._lock:
            tables = {topic: self._locked_table(path, topic) for topic in topics}
            if any(table is None for table in tables.values()):
                scanned = self._locked_iter_range(path, topics, lo_ns, hi_ns)
                by_topic: dict[str, list[tuple[int, bytes]]] = {topic: [] for topic in topics}
                for topic, log_time, data in scanned:
                    by_topic[topic].append((log_time, data))
                return by_topic
        out = {}
        records_by_chunk: dict[int, bytes] = {}
        for topic, table in tables.items():
            assert table is not None
            lo = np.searchsorted(table.log_time, lo_ns, side="left")
            hi = np.searchsorted(table.log_time, hi_ns, side="right")
            out[topic] = self._slice_messages(path, topic, table, np.arange(lo, hi), records_by_chunk)
        return out

    def first_message(self, path: Path, topic: str) -> bytes | None:
        """Payload of ``topic``'s earliest message (what ``iter_messages`` yields first),
        or ``None`` if the channel has no message."""
        path = Path(path)
        with self._lock:
            table = self._locked_table(path, topic)
            if table is None:
                scanned = self._locked_reader(path).iter_messages(topics=[topic])
                return next((message.data for _schema, _channel, message in scanned), None)
        if len(table.log_time) == 0:
            return None
        return self._slice_messages(path, topic, table, np.array([0]), {})[0][1]


def _parse_chunk_record(raw: bytes) -> tuple[str, memoryview, int]:
    """``(compression, compressed records, uncompressed_size)`` from a whole ``Chunk``
    record as stored in the file (opcode, 8-byte length, body), without copying the
    records payload. Body layout per the mcap spec: message_start_time u64,
    message_end_time u64, uncompressed_size u64, uncompressed_crc u32, compression
    (u32-length-prefixed string), records (u64-length-prefixed bytes)."""
    from mcap.opcode import Opcode

    if not raw or raw[0] != Opcode.CHUNK:
        raise ValueError("mcap chunk index does not point at a Chunk record.")
    pos = 9 + 16
    (uncompressed_size,) = struct.unpack_from("<Q", raw, pos)
    pos += 8 + 4
    (compression_len,) = struct.unpack_from("<I", raw, pos)
    pos += 4
    compression = bytes(raw[pos : pos + compression_len]).decode("utf-8")
    pos += compression_len
    (records_len,) = struct.unpack_from("<Q", raw, pos)
    pos += 8
    return compression, memoryview(raw)[pos : pos + records_len], uncompressed_size


def _message_payload_at(records: bytes, offset: int, expected_log_time: int, topic: str) -> bytes:
    """Payload of the ``Message`` record at ``offset`` in a decompressed chunk: opcode,
    8-byte record length, then channel_id u16, sequence u32, log_time u64,
    publish_time u64 (22 bytes) and the payload. The record's own ``log_time`` is checked
    against the index's, so a corrupt or mismatched ``MessageIndex`` raises instead of
    silently serving another message's bytes."""
    from mcap.opcode import Opcode

    if records[offset] != Opcode.MESSAGE:
        raise ValueError(f"mcap MessageIndex for {topic!r} points at a non-Message record.")
    (length,) = struct.unpack_from("<Q", records, offset + 1)
    (log_time,) = struct.unpack_from("<Q", records, offset + 9 + 6)
    if log_time != expected_log_time:
        raise ValueError(
            f"mcap MessageIndex for {topic!r} disagrees with its Message record "
            f"(log_time {expected_log_time} vs {log_time})."
        )
    return bytes(records[offset + 9 + 22 : offset + 9 + length])


# NAL unit types that carry Supplemental Enhancement Information -- metadata a
# compliant decoder is required to ignore when reconstructing picture content (ITU-T
# H.264 7.4.1 / H.265 7.4.2.1): stripping these can never change decoded pixels.
_SEI_NAL_TYPES = {"h264": frozenset({6}), "hevc": frozenset({39, 40})}  # suffix SEI included


def _annexb_nal_spans(data: bytes) -> list[tuple[int, int, int]]:
    """``(unit_start, header_start, unit_end)`` for every NAL unit in Annex-B ``data``,
    covering both 3- and 4-byte start codes. ``header_start`` is where the NAL header
    byte(s) begin (right after the start code); ``unit_start`` includes the start code
    itself, so slicing ``data[unit_start:unit_end]`` reproduces that NAL verbatim.

    Searches with ``bytes.find`` (C-level) rather than a byte-by-byte Python loop:
    messages can be ~1MB (see ``_strip_sei_nal_units``), where a Python loop is
    prohibitively slow.
    """
    marks: list[tuple[int, int]] = []
    i = 0
    n = len(data)
    while i < n - 2:
        j = data.find(b"\x00\x00\x01", i, n)
        if j == -1:
            break
        if j > 0 and data[j - 1] == 0:
            marks.append((j - 1, j + 3))  # 4-byte start code: 00 00 00 01
        else:
            marks.append((j, j + 3))
        i = j + 3
    return [
        (unit_start, header_start, marks[idx + 1][0] if idx + 1 < len(marks) else n)
        for idx, (unit_start, header_start) in enumerate(marks)
    ]


def _strip_sei_nal_units(data: bytes, codec: str) -> bytes:
    """Drop SEI NAL units (H.264 type 6; HEVC types 39/40, prefix and suffix) from one
    raw Annex-B access-unit's bytes before muxing. SEI is defined by spec to carry no
    information that affects decoded picture content -- a compliant decoder produces
    identical pixels whether or not it's present -- so this is a safe transformation,
    not a lossy workaround. It matters because some encoders attach an SEI payload many
    times larger than the compressed picture itself (up to ~1MB per message), which
    disrupts the synthetic pts/dts preservation through the MPEG-TS mux/demux round trip
    that :func:`mux_and_decode_by_position` relies on for frame identity.

    Only a codec with a known SEI NAL type set is touched; anything else (or data with
    no detectable NAL structure at all) passes through unchanged. If stripping would
    leave nothing behind (a message that was genuinely SEI-only, no slice/parameter-set
    content), the original bytes are kept instead: such a message never decodes to a
    frame either way, so there's nothing to gain from stripping it, and muxing a
    zero-length packet reliably raises.
    """
    sei_types = _SEI_NAL_TYPES.get(codec)
    if not sei_types:
        return data
    spans = _annexb_nal_spans(data)
    if not spans:
        return data
    out = bytearray()
    for unit_start, header_start, unit_end in spans:
        nal_type = (data[header_start] >> 1) & 0x3F if codec == "hevc" else data[header_start] & 0x1F
        if nal_type in sei_types:
            continue
        out += data[unit_start:unit_end]
    return bytes(out) if out else data


def protobuf_bytes_field_number(schema_name: str, schema_data: bytes, field_name: str = "data") -> int:
    """Number of the top-level ``bytes`` field ``field_name`` of protobuf message
    ``schema_name``, from its mcap schema (a serialized ``FileDescriptorSet``). For
    ``foxglove.CompressedVideo``, ``data`` (field 3) holds the encoded video."""
    require_package("mcap-protobuf-support", extra="mcap", import_name="mcap_protobuf")
    from google.protobuf import descriptor_pb2

    files = descriptor_pb2.FileDescriptorSet.FromString(schema_data).file
    for file in files:
        for message in file.message_type:
            if ".".join(filter(None, (file.package, message.name))) != schema_name:
                continue
            for proto_field in message.field:
                if (
                    proto_field.name == field_name
                    and proto_field.type == descriptor_pb2.FieldDescriptorProto.TYPE_BYTES
                ):
                    return proto_field.number
            raise ValueError(f"Protobuf message {schema_name!r} has no bytes field named {field_name!r}.")
    raise ValueError(f"Protobuf schema doesn't define message {schema_name!r}.")


def protobuf_bytes_field(data: bytes, field_number: int) -> bytes:
    """Value of the length-delimited field ``field_number`` in one serialized protobuf
    message, read from the wire format directly: a few varints per message, much cheaper
    than decoding the whole message. Raises if the field is absent."""
    pos, end = 0, len(data)

    def varint() -> int:
        nonlocal pos
        value = shift = 0
        while True:
            byte = data[pos]
            pos += 1
            value |= (byte & 0x7F) << shift
            if byte < 0x80:
                return value
            shift += 7

    while pos < end:
        key = varint()
        number, wire_type = key >> 3, key & 7
        if wire_type == 0:
            varint()
        elif wire_type == 1:
            pos += 8
        elif wire_type == 5:
            pos += 4
        elif wire_type == 2:
            length = varint()
            if number == field_number:
                return data[pos : pos + length]
            pos += length
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type} in a video message.")
    raise ValueError(f"Video message has no protobuf field {field_number}.")


def count_annexb_pictures(data: bytes, codec: str) -> tuple[int, bool]:
    """``(pictures, continues_previous)`` for one raw Annex-B message: how many pictures
    start in it, and whether it holds slice data before its first picture start (the
    rest of a picture begun in an earlier message).

    A picture starts at a slice whose header says it is the picture's first: H.264
    ``first_mb_in_slice == 0`` (VCL NAL types 1, 2 and 5), HEVC
    ``first_slice_segment_in_pic_flag`` (VCL NAL types 0-31). Both are the first bit
    after the NAL header, so no bitstream parsing is needed. Other NAL units
    (parameter sets, SEI, delimiters) carry no picture, and H.264 data partitions B/C
    (types 3, 4) only continue one.
    """
    pictures = 0
    continues_previous = False
    for _unit_start, header_start, unit_end in _annexb_nal_spans(data):
        if codec == "hevc":
            nal_type, payload = (data[header_start] >> 1) & 0x3F, header_start + 2
            is_slice, can_start = nal_type <= 31, nal_type <= 31
        else:
            nal_type, payload = data[header_start] & 0x1F, header_start + 1
            is_slice, can_start = 1 <= nal_type <= 5, nal_type in (1, 2, 5)
        if not is_slice or payload >= unit_end:
            continue
        if can_start and data[payload] & 0x80:
            pictures += 1
        elif pictures == 0:
            continues_previous = True
    return pictures, continues_previous


def check_one_picture_per_message(messages: list[bytes], codec: str) -> tuple[int, str] | None:
    """``(position, problem)`` for the first message breaking the one-picture-per-message
    rule ingest relies on, or ``None``. Each message must hold at most one picture, and
    never part of a picture started in another message. Messages with no picture at all
    (parameter sets or SEI only) are allowed: they produce no frame and are left out of
    the index (see :func:`build_gop_time_and_keyframe_index`)."""
    for position, data in enumerate(messages):
        pictures, continues_previous = count_annexb_pictures(data, codec)
        if continues_previous:
            return position, "continues a picture started in an earlier message"
        if pictures > 1:
            return position, f"holds {pictures} pictures"
    return None


def mux_and_decode_by_position(
    messages: list[bytes], codec: str, thread_count: int = 0
) -> dict[int, av.VideoFrame]:
    """Mux raw per-access-unit packet bytes (one per position, in iteration order) into a
    throwaway in-memory MPEG-TS container -- Annex-B H.264/HEVC packetizes directly into
    MPEG-TS, with no NAL-length conversion needed, unlike mp4/mov -- tagging each with a
    synthetic pts equal to its own position, then decodes through the real container API
    (``av.open()`` + ``container.decode(stream)``). Returns ``{position: frame}`` for
    every message that produced a frame; a message that produces none (e.g. a
    parameter-set-only packet -- see ``build_gop_time_and_keyframe_index``) is simply
    absent, not an error.

    One edge case: the container's own Annex-B parser reconstructs access
    units from NAL content, not from where this function's caller happened to split
    messages -- a parameter-set-only message with no slice NAL of its own gets merged
    into whatever LATER message supplies the first slice NAL, and the merged frame is
    attributed to the EARLIER message's position (the later one is then absent, as if it
    produced nothing). The decoded picture itself is unaffected (it's genuinely that
    later message's real content); only the position/timestamp attribution shifts by one
    message. Harmless for the real-world shape this is built for (a handful of
    parameter-set messages sent once, immediately followed by the stream's first real
    picture, usually well within any reasonable ``tolerance_s``).

    This is the only decode strategy this format uses for GOP-encoded video, never a
    bare, one-packet-at-a-time ``CodecContext.decode()``: a bare decode can raise
    ``InvalidDataError`` on packets a real container demuxes and decodes without issue
    (e.g. a standalone leading parameter-set packet).

    The synthetic pts/dts survive the mux/demux round trip exactly:
    ``round(marker * frame.time_base)`` always recovers the integer
    originally assigned, regardless of the container format's own internal clock (mpegts
    always rescales to a 90kHz clock, for instance) -- which is what lets each decoded
    frame be matched back to the exact position it came from, independent of what order
    the container/decoder actually emits frames in. That sidesteps needing to
    reconstruct true presentation order at all: every position is looked up by identity,
    not by position in the output sequence.

    Neither ``frame.pts`` nor ``frame.dts`` is reliable on its own: frames flushed at
    the very end of a stream lose ``dts`` while keeping ``pts``, and streams with
    oversized SEI payloads can lose ``pts`` while keeping ``dts``. Either field recovers
    the same integer when both are intact (they're rescaled through the same container
    clock), so this uses whichever one survived, and raises -- rather than silently
    misattributing content -- if a frame loses both.

    Every message is passed through :func:`_strip_sei_nal_units` first, which avoids the
    SEI-related pts loss; SEI can't affect decoded pixels, so this changes nothing about
    what a frame decodes to.

    Decodes with frame threading (see :func:`_enable_frame_threading`); ``thread_count``
    0 lets FFmpeg pick one thread per core.

    Used by both :func:`build_gop_time_and_keyframe_index` (ingest time) and
    :meth:`lerobot.datasets.mcap_backend.McapDatasetReader._decode_messages`
    (read time), with different message sources.
    """
    return dict(iter_decode_by_position(messages, codec, thread_count))


def iter_decode_by_position(
    messages: list[bytes], codec: str, thread_count: int = 0
) -> Iterator[tuple[int, av.VideoFrame]]:
    """Streaming form of :func:`mux_and_decode_by_position`: yields ``(position, frame)``
    as the decoder produces them, so a caller can consume each frame (cache it, convert
    it) without holding a whole decode window in memory at once."""
    require_package("av", extra="av-dep")
    buf = _mux_annexb_to_buffer(messages, codec)
    with av.open(buf) as in_container:
        in_stream = in_container.streams.video[0]
        _enable_frame_threading(in_stream, thread_count)
        yield from _iter_frames_by_position(in_container.decode(in_stream), codec, len(messages))


def iter_decode_packets_by_position(
    messages: list[bytes], codec: str, thread_count: int = 0
) -> Iterator[tuple[int, av.VideoFrame]]:
    """Read-time fast path of :func:`iter_decode_by_position`: same ``(position, frame)``
    output, but each message goes straight to the decoder as one packet, with no
    MPEG-TS mux and no container to open and probe (about a third of a window's decode
    time on H.264). The position travels as the packet's pts.

    Relies on ingest's rule that a message holds at most one whole picture (see
    :func:`check_one_picture_per_message`), which is what the container's parser would
    otherwise enforce. A message with no picture (parameter sets or SEI only) is
    prepended to the next message that has one, the same merge the parser does: a bare
    decoder can reject a standalone parameter-set packet. The merged frame is attributed
    to the message holding the picture, as the ingest index does (see
    :func:`build_gop_time_and_keyframe_index`); trailing picture-less messages are
    dropped. Messages are SEI-stripped first, like the muxed path, which also drops any
    bytes before the first NAL start code.
    """
    require_package("av", extra="av-dep")
    decoder = av.CodecContext.create(codec, "r")
    decoder.thread_type = "AUTO"  # see _enable_frame_threading
    decoder.thread_count = thread_count
    seen: set[int] = set()

    def positioned(frames: list[av.VideoFrame]) -> Iterator[tuple[int, av.VideoFrame]]:
        for frame in frames:
            position = frame.pts
            if position is None or position in seen:
                raise ValueError(
                    f"Decoded frame with {'no' if position is None else 'a repeated'} position "
                    f"(codec={codec!r}, {len(messages)} input messages): a message may not hold "
                    "exactly one picture, refusing to guess which message this frame belongs to."
                )
            seen.add(position)
            yield position, frame

    pending = b""
    for position, data in enumerate(messages):
        data = _strip_sei_nal_units(data, codec)
        if count_annexb_pictures(data, codec)[0] == 0:
            pending += data
            continue
        packet = av.Packet(pending + data)
        pending = b""
        packet.pts = packet.dts = position
        yield from positioned(decoder.decode(packet))
    yield from positioned(decoder.decode(None))


def _enable_frame_threading(stream: av.video.stream.VideoStream, thread_count: int = 0) -> None:
    """Decode with frame AND slice threading. PyAV defaults to slice threading only, which
    does nothing for the single-slice-per-frame streams typical encoders produce: decoding
    then runs on one core. Frame threading doesn't change the decoded pixels."""
    stream.codec_context.thread_type = "AUTO"
    stream.codec_context.thread_count = thread_count


@functools.cache
def torchcodec_decodes_raw_frames() -> bool:
    """Whether the installed TorchCodec can hand out frames before color conversion
    (``Demuxer`` + ``VideoPacketDecoder`` -> ``RawFrame``, public since TorchCodec 0.17)."""
    try:
        from torchcodec.decoders import ColorConverter, Demuxer, RawFrame, VideoPacketDecoder  # noqa: F401
    except (ImportError, RuntimeError):  # RuntimeError: TorchCodec can't load FFmpeg here
        return False
    return True


def iter_decode_by_position_torchcodec(
    messages: list[bytes], codec: str, thread_count: int = 0
) -> Iterator[tuple[int, RawFrame]]:
    """TorchCodec counterpart of :func:`iter_decode_by_position`: yields
    ``(position, frame)`` for every frame of the muxed run, as decoded, with each frame
    still in the decoder's own pixel format (a ``RawFrame``, typically YUV 4:2:0: half
    the bytes of RGB). Convert with ``torchcodec.decoders.ColorConverter`` only the
    frames actually served. Needs :func:`torchcodec_decodes_raw_frames`.

    Same mux step and position recovery as :func:`mux_and_decode_by_position_torchcodec`:
    each message is muxed with one integer pts "second" per position, read back from the
    frame's ``pts_seconds``.

    ``thread_count`` is passed as ``num_ffmpeg_threads`` (0: FFmpeg picks; TorchCodec's
    own default of 1 decodes on a single core).
    """
    require_package("av", extra="av-dep")  # still used to mux
    require_package("torchcodec", extra="dataset")
    from torchcodec.decoders import Demuxer

    demuxer = Demuxer(_mux_annexb_to_buffer(messages, codec).getvalue())
    decoder = demuxer.streams[0].make_decoder(num_ffmpeg_threads=thread_count)
    seen: set[int] = set()

    def positioned(frames: list[RawFrame]) -> Iterator[tuple[int, RawFrame]]:
        for frame in frames:
            position = round(frame.pts_seconds)
            if position in seen:
                raise ValueError(
                    f"Two decoded frames (codec={codec!r}, {len(messages)} input messages) both "
                    f"recovered position {position} -- the pts identity mapping is not unique "
                    "for this stream, refusing to silently pick one."
                )
            seen.add(position)
            yield position, frame

    for packet in demuxer:
        yield from positioned(decoder.decode(packet))
    yield from positioned(decoder.drain())


def mux_and_decode_by_position_torchcodec(
    messages: list[bytes], codec: str, thread_count: int = 0, positions: Iterable[int] | None = None
) -> dict[int, np.ndarray]:
    """TorchCodec counterpart of :func:`mux_and_decode_by_position`: same mux step
    (:func:`_mux_annexb_to_buffer`, SEI-stripped, one integer pts "second" per message
    position), and each frame's position is read back from its ``pts_seconds``.

    Returns ``{position: frame}`` as channel-first (``C, H, W``) uint8 RGB arrays: before
    TorchCodec 0.17 (see :func:`iter_decode_by_position_torchcodec`), it only outputs RGB, so
    every frame it returns pays a color conversion. ``positions``
    restricts the output to those message positions: TorchCodec still decodes from the
    window's keyframe but converts only the requested frames. A requested position that
    holds no picture of its own (a parameter-set-only message merged into the next one,
    see :func:`mux_and_decode_by_position`) makes it fall back to returning every frame.

    ``thread_count`` is TorchCodec's ``num_ffmpeg_threads`` (0: FFmpeg picks; TorchCodec's
    own default of 1 decodes on a single core).
    """
    require_package("av", extra="av-dep")  # still used to mux
    require_package("torchcodec", extra="dataset")
    from torchcodec.decoders import VideoDecoder

    data = _mux_annexb_to_buffer(messages, codec).getvalue()
    # Exact mode: approximate mode assumes one frame per message, which fails on our muxed
    # buffers whenever a message holds no picture. Its index scan only reads packets.
    decoder = VideoDecoder(data, seek_mode="exact", num_ffmpeg_threads=thread_count)
    if len(decoder) == 0:
        return {}
    if positions is not None:
        wanted = sorted(set(positions))
        batch = decoder.get_frames_played_at(seconds=[float(p) for p in wanted])
        got = [round(pts) for pts in batch.pts_seconds.tolist()]
        if got == wanted:
            return {p: frame.numpy() for p, frame in zip(got, batch.data, strict=True)}
    batch = decoder.get_frames_in_range(0, len(decoder))
    frames_by_position: dict[int, np.ndarray] = {}
    for frame, pts_seconds in zip(batch.data, batch.pts_seconds.tolist(), strict=True):
        position = round(pts_seconds)
        if position in frames_by_position:
            raise ValueError(
                f"Two decoded frames (codec={codec!r}, {len(messages)} input messages) both "
                f"recovered position {position} -- the pts identity mapping is not unique "
                "for this stream, refusing to silently pick one."
            )
        frames_by_position[position] = frame.numpy()
    if positions is not None:
        return {p: f for p, f in frames_by_position.items() if p in set(positions)}
    return frames_by_position


def _mux_annexb_to_buffer(messages: list[bytes], codec: str) -> io.BytesIO:
    """The muxing half of :func:`mux_and_decode_by_position`, split out so
    :func:`build_gop_time_and_keyframe_index` can mux once and then either demux-only
    (cheap, no pixel decode) or decode it, without duplicating the SEI-stripping pass."""
    buf = io.BytesIO()
    out_container = av.open(buf, mode="w", format="mpegts")
    out_stream = out_container.add_stream(codec)
    for position, data in enumerate(messages):
        packet = av.Packet(_strip_sei_nal_units(data, codec))
        packet.pts = position
        packet.dts = position
        packet.time_base = Fraction(1, 1)
        packet.stream = out_stream
        out_container.mux(packet)
    out_container.close()
    buf.seek(0)
    return buf


def _recover_frames_by_position(
    frames: Iterable[av.VideoFrame], codec: str, n_messages: int
) -> dict[int, av.VideoFrame]:
    """The identity-recovery half of :func:`mux_and_decode_by_position`, split out
    purely so it's directly testable against a scripted frame sequence without needing
    a real mux/demux round trip (see ``tests/datasets/test_mcap_backend.py``)."""
    return dict(_iter_frames_by_position(frames, codec, n_messages))


def _iter_frames_by_position(
    frames: Iterable[av.VideoFrame], codec: str, n_messages: int
) -> Iterator[tuple[int, av.VideoFrame]]:
    """Yield ``(position, frame)`` for each decoded frame -- see
    :func:`_recover_frames_by_position`."""
    seen: set[int] = set()
    for frame in frames:
        marker = frame.pts if frame.pts is not None else frame.dts
        if marker is None:
            raise ValueError(
                f"A decoded frame (codec={codec!r}, {n_messages} input messages) lost "
                "both its pts and dts through the mux/demux round trip -- cannot recover "
                "which original message it came from."
            )
        position = round(marker * frame.time_base)
        if position in seen:
            raise ValueError(
                f"Two decoded frames (codec={codec!r}, {n_messages} input messages) both "
                f"recovered position {position} -- the pts/dts identity mapping is not unique "
                "for this stream, refusing to silently pick one."
            )
        seen.add(position)
        yield position, frame


def build_gop_time_and_keyframe_index(
    mcap_path: str | Path,
    topic: str,
    codec: str,
    access: McapRandomAccess | None = None,
    payload_field: int | None = None,
) -> tuple[np.ndarray, np.ndarray, bool, tuple[int, int, int]]:
    """``(log_time_ns, kf_positions, has_bframes, frame_shape)`` for one continuous
    GOP-encoded video channel. ``kf_positions`` indexes into the returned
    ``log_time_ns`` array -- the mcap-native analogue of
    :func:`lerobot.datasets.lance_utils.build_video_byte_index`'s byte-offset
    ``kf_indices``, except positions are over messages rather than file bytes.
    ``has_bframes`` records whether any decoded frame's picture type is B, which ingest
    rejects (see ``mcap_convert.ingest_mcap_episodes``). A message holding more than one
    picture, or part of one, raises (see :func:`check_one_picture_per_message`). ``frame_shape`` is ``(channels, height, width)`` from the first successfully decoded
    frame.

    Unlike :func:`build_channel_time_index` (which records every message's timestamp
    without decoding), this one keeps only the timestamps of messages that actually
    produce a frame -- real encoders commonly front-load parameter-set-only packets
    (VPS/SPS/PPS for HEVC, SPS/PPS for H.264) before any picture data, which produce no
    frame to serve a grid match, so they're dropped from the index entirely rather than
    counted against the "must start with a keyframe" check below.

    Two passes, not one, each as cheap as the fact it's computing allows:

    1. A demux-only scan (``container.demux()``, never ``.decode()``) for every
       message's frame-or-not status and keyframe-or-not flag. No pixel decode needed:
       libav's Annex-B parser reassembles access units and classifies NAL types at
       demux time already, the same as it does ahead of decode.
    2. A decode that stops at the first B-frame (or the stream's end, if none exists)
       to get ``has_bframes``/``frame_shape`` -- both are encoder-wide properties, so
       decoding past the first B-frame would add nothing.

    Messages are read through ``access`` (see :class:`McapRandomAccess`), a throwaway
    one when not given. With ``payload_field``, each message is a protobuf message whose
    field of that number holds the video (see :func:`protobuf_bytes_field`). Called once
    by the converter; never by the reader.
    """
    require_package("mcap", extra="mcap")
    require_package("av", extra="av-dep")

    own_access = access is None
    access = access if access is not None else McapRandomAccess()
    try:
        messages = access.fetch_range(Path(mcap_path), [topic], 0, _MAX_LOG_TIME)[topic]
    finally:
        if own_access:
            access.close()
    message_log_times = [t for t, _d in messages]
    raw_messages = [
        d if payload_field is None else protobuf_bytes_field(d, payload_field) for _t, d in messages
    ]

    violation = check_one_picture_per_message(raw_messages, codec)
    if violation is not None:
        position, problem = violation
        raise ValueError(
            f"Video channel on topic '{topic}' in {mcap_path}: message {position} {problem}. "
            "mcap ingest requires each message to hold at most one whole picture (one frame per "
            "message, as in foxglove.CompressedVideo): the reader maps message positions to "
            "frames. Re-packetize the stream with one access unit per message before ingesting."
        )
    is_keyframe_by_position = demux_keyframe_by_position(raw_messages, codec)

    times: list[int] = []
    kf_positions: list[int] = []
    n = len(message_log_times)
    i = 0
    while i < n:
        is_kf = is_keyframe_by_position.get(i)
        if is_kf is None:
            i += 1
            continue  # zero-output message (e.g. parameter-set-only), dropped entirely
        # Any positions immediately following this one that are themselves absent were
        # merged into THIS message by the container's own Annex-B parser (see
        # mux_and_decode_by_position's docstring) -- the raw message that actually
        # supplied the completing slice NAL is the LAST of that run, not this
        # (possibly parameter-set-only) position itself, so ITS timestamp is what must
        # be recorded: using this position's own would desync every later grid index
        # against this channel's real message times by one slot.
        j = i + 1
        while j < n and j not in is_keyframe_by_position:
            j += 1
        if is_kf:
            kf_positions.append(len(times))
        elif not kf_positions:
            raise ValueError(
                f"Video channel on topic '{topic}' in {mcap_path} must start with a keyframe "
                "(open GOPs are not supported)."
            )
        times.append(message_log_times[j - 1])
        i = j
    if not kf_positions:
        raise ValueError(f"No keyframe found for video channel on topic '{topic}' in {mcap_path}.")

    has_bframes, frame_shape = decode_has_bframes_and_shape(raw_messages, codec)
    if frame_shape is None:
        raise ValueError(f"No keyframe found for video channel on topic '{topic}' in {mcap_path}.")
    return np.array(times, dtype=np.int64), np.array(kf_positions, dtype=np.int64), has_bframes, frame_shape


def demux_keyframe_by_position(messages: list[bytes], codec: str) -> dict[int, bool]:
    """``{position: is_keyframe}`` for every message that produces a frame -- the
    demux-only (no pixel decode) analogue of :func:`mux_and_decode_by_position`, used by
    :func:`build_gop_time_and_keyframe_index` to build its index. A message that
    produces no frame (e.g. a parameter-set-only packet) is simply absent, exactly like
    ``mux_and_decode_by_position``'s return value. ``packet.is_keyframe`` reflects the
    NAL type libav's own Annex-B parser classified at demux time -- the same
    classification ``.decode()`` would use."""
    require_package("av", extra="av-dep")
    is_keyframe_by_position: dict[int, bool] = {}
    with av.open(_mux_annexb_to_buffer(messages, codec)) as in_container:
        in_stream = in_container.streams.video[0]
        for packet in in_container.demux(in_stream):
            marker = packet.pts if packet.pts is not None else packet.dts
            if marker is None:
                continue  # trailing flush packet at end of demux, carries no data
            is_keyframe_by_position[round(marker * packet.time_base)] = packet.is_keyframe
    return is_keyframe_by_position


def decode_has_bframes_and_shape(
    messages: list[bytes], codec: str
) -> tuple[bool, tuple[int, int, int] | None]:
    """Decode only as far as needed to learn whether this channel has B-frames and
    what shape its frames are -- both are encoder-wide, constant-for-the-whole-channel
    properties, so decoding stops at the first B-frame (or the stream's end,
    if none exists) rather than continuing through the rest of the episode."""
    require_package("av", extra="av-dep")
    has_bframes = False
    frame_shape: tuple[int, int, int] | None = None
    with av.open(_mux_annexb_to_buffer(messages, codec)) as in_container:
        in_stream = in_container.streams.video[0]
        _enable_frame_threading(in_stream)
        for frame in in_container.decode(in_stream):
            if frame_shape is None:
                frame_shape = (3, frame.height, frame.width)
            if frame.pict_type == av.video.frame.PictureType.B:
                has_bframes = True
                break
    return has_bframes, frame_shape


def localize_root(
    repo_id: str | None,
    root: str | Path,
    revision: str | None = None,
    token: str | bool | None = None,
    force_cache_sync: bool = False,
) -> Path:
    """v1 is local-disk only: raise immediately so ``storage.py``'s format-probe loop
    (:func:`lerobot.datasets.storage.localize_remote_root`) skips this format and tries
    others, instead of implementing object-store support here.
    """
    raise FileNotFoundError("storage_format='mcap' does not support object-store roots yet.")
