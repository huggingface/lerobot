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
naming, raw tensor (de)serialization, and the on-disk path convention (one
mcap file per episode, located the same way ``videos/{key}/chunk_index`` locates
an mp4 file in the default/lance formats). The one-time, conversion-time-only
per-channel timestamp index build also lives here since it's format plumbing,
not reader logic — the reader only ever reads the index back from
``meta/episodes``, never rebuilds it (see :mod:`lerobot.datasets.mcap_backend`).
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lerobot.utils.import_utils import _av_available, _mcap_available, require_package

from .utils import CHUNK_FILE_PATTERN, DATA_DIR

if TYPE_CHECKING or _mcap_available:
    from mcap.reader import make_reader
if TYPE_CHECKING or _av_available:
    import av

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

    No ``decoder_factories`` are used, so message payloads are never deserialized —
    only ``message.log_time`` is read. Called once by the converter at dataset
    creation time; never called by the reader (see the module docstring).
    """
    require_package("mcap", extra="mcap")
    times: dict[str, list[int]] = {topic: [] for topic in topics}
    with open(mcap_path, "rb") as f:
        reader = make_reader(f)
        for _schema, channel, message in reader.iter_messages(topics=list(topics)):
            times[channel.topic].append(message.log_time)
    return {topic: np.array(sorted(values), dtype=np.int64) for topic, values in times.items()}


# NAL unit types that carry Supplemental Enhancement Information -- metadata a
# compliant decoder is required to ignore when reconstructing picture content (ITU-T
# H.264 7.4.1 / H.265 7.4.2.1): stripping these can never change decoded pixels.
_SEI_NAL_TYPES = {"h264": frozenset({6}), "hevc": frozenset({39, 40})}  # suffix SEI included


def _annexb_nal_spans(data: bytes) -> list[tuple[int, int, int]]:
    """``(unit_start, header_start, unit_end)`` for every NAL unit in Annex-B ``data``,
    covering both 3- and 4-byte start codes. ``header_start`` is where the NAL header
    byte(s) begin (right after the start code); ``unit_start`` includes the start code
    itself, so slicing ``data[unit_start:unit_end]`` reproduces that NAL verbatim.

    Uses ``bytes.find`` (a C-level search) for the 3-byte code, rather than a manual
    byte-by-byte Python loop -- confirmed to give identical spans on every real message
    tested (including the 4-byte-start-code and back-to-back-zero-run cases), at up to
    ~80x less wall-clock: a real recording was found with ~1MB messages (see
    ``_strip_sei_nal_units``), where the manual-loop version cost ~8s *per message*,
    almost entirely this scan.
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
    not a lossy workaround. It matters here because a real recording was found with
    every message carrying an oversized SEI payload (confirmed: ~1MB messages, almost
    entirely SEI, versus hundreds of bytes to ~34KB for a comparable stream without
    this), which was confirmed (by direct before/after test) to disrupt synthetic
    pts/dts preservation through the MPEG-TS mux/demux round trip
    :func:`mux_and_decode_by_position` relies on for frame identity.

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


def mux_and_decode_by_position(messages: list[bytes], codec: str) -> dict[int, av.VideoFrame]:
    """Mux raw per-access-unit packet bytes (one per position, in iteration order) into a
    throwaway in-memory MPEG-TS container -- Annex-B H.264/HEVC packetizes directly into
    MPEG-TS, with no NAL-length conversion needed, unlike mp4/mov -- tagging each with a
    synthetic pts equal to its own position, then decodes through the real container API
    (``av.open()`` + ``container.decode(stream)``). Returns ``{position: frame}`` for
    every message that produced a frame; a message that produces none (e.g. a
    parameter-set-only packet -- see ``build_gop_time_and_keyframe_index``) is simply
    absent, not an error.

    One confirmed edge case: the container's own Annex-B parser reconstructs access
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
    bare, one-packet-at-a-time ``CodecContext.decode()``, for two reasons confirmed
    empirically while building this support: (1) a bare decode assumes one message
    produces at most one frame in arrival order, which is false for B-frame content
    (decoder-side reordering); (2) independently of B-frames, a bare decode can outright
    raise ``InvalidDataError`` on packets a real container demuxes and decodes without
    issue (observed with packets from a muxer-aware encoder, as opposed to a bare
    ``CodecContext`` encoder) -- i.e. it isn't even a reliable way to inspect arbitrary
    GOP packets, only a real container decode is.

    The synthetic pts/dts survive the mux/demux round trip exactly -- confirmed
    empirically: ``round(marker * frame.time_base)`` always recovers the integer
    originally assigned, regardless of the container format's own internal clock (mpegts
    always rescales to a 90kHz clock, for instance) -- which is what lets each decoded
    frame be matched back to the exact position it came from, independent of what order
    the container/decoder actually emits frames in. That sidesteps needing to
    reconstruct true presentation order at all: every position is looked up by identity,
    not by position in the output sequence.

    Neither ``frame.pts`` nor ``frame.dts`` is universally reliable on its own, though --
    confirmed on independent real failure modes while building this: a handful of frames
    flushed at the very end of a stream (no new packet feeds them, so they have no
    decode-time to report) reliably lose ``dts`` while keeping ``pts``; separately, before
    the SEI-stripping below was added, most non-keyframe frames of two (of four) camera
    streams in a real multi-camera recording lost ``pts`` specifically while (confirmed)
    keeping ``dts``. Either field recovers the same integer when both are intact (they're
    rescaled through the same container clock), so this uses whichever one survived, and
    raises -- rather than silently mis-associating content -- only in the degenerate case
    where a single frame loses both and the exact message it belongs to truly cannot be
    recovered (confirmed to still happen for that same recording's episode-opening
    keyframe specifically, even after stripping SEI -- large enough on its own, from
    genuine picture data, that whatever about the *first* muxed packet triggers this
    wasn't narrowed down further; the pts/dts fallback above, and this function's raise
    when both are gone, are what keep that case from silently producing wrong content).

    Every message is passed through :func:`_strip_sei_nal_units` first: real encoders can
    attach an SEI payload many times the size of the actual compressed picture (see that
    function's docstring for the confirmed real-world numbers), which is what triggers
    the pts-loss failure mode above for the streams that hit it. SEI carries no
    information that affects decoded picture content by spec, so removing it can't
    change what a frame decodes to -- only (as observed) whether its container-level
    identity metadata survives the round trip.
    Used by both :func:`build_gop_time_and_keyframe_index` (ingest time) and
    :meth:`lerobot.datasets.mcap_backend.McapDatasetReader._decode_messages_muxed`
    (read time), with different message sources.
    """
    require_package("av", extra="av-dep")
    buf = _mux_annexb_to_buffer(messages, codec)
    with av.open(buf) as in_container:
        in_stream = in_container.streams.video[0]
        return _recover_frames_by_position(in_container.decode(in_stream), codec, len(messages))


def mux_and_decode_by_position_torchcodec(messages: list[bytes], codec: str) -> dict[int, np.ndarray]:
    """TorchCodec counterpart of :func:`mux_and_decode_by_position`, used by the reader's
    hot path when ``video_backend="torchcodec"`` (never at ingest time, which always uses
    the pyav demux-only scan regardless of read-time backend). Shares the identical mux
    step (:func:`_mux_annexb_to_buffer`, including SEI-stripping) and the same
    position-identity-recovery principle, just reading each decoded frame's recovered
    position off TorchCodec's own ``pts_seconds`` instead of PyAV's raw
    ``frame.pts``/``frame.dts``: the synthetic per-message pts this format mints (one
    integer "second" per position, see ``_mux_annexb_to_buffer``) survives TorchCodec's
    own container-clock rescale exactly like it does PyAV's, so ``round(pts_seconds)``
    recovers the same position ``_recover_frames_by_position`` does.

    Safe only because GOP-encoded video with B-frames is rejected at ingest (see
    ``mcap_convert.ingest_mcap_episodes``): every frame TorchCodec decodes therefore comes
    out in the same order messages went in, modulo the same parameter-set-only-message
    merge :func:`mux_and_decode_by_position` documents (recovered identically here, since
    it's a property of the muxed container's own Annex-B parser, not of which library reads
    it back).

    Returns ``{position: frame}`` as channel-first (``C, H, W``) uint8 RGB arrays directly
    -- TorchCodec's default decode layout already matches
    :func:`lerobot.datasets.mcap_backend._frame_to_uint8_chw`'s output, so there's no
    intermediate ``av.VideoFrame`` to convert, unlike the pyav path.
    """
    require_package("av", extra="av-dep")  # still used to mux
    require_package("torchcodec", extra="dataset")
    from torchcodec.decoders import VideoDecoder

    buf = _mux_annexb_to_buffer(messages, codec)
    decoder = VideoDecoder(buf.getvalue(), seek_mode="exact")
    n_frames = len(decoder)
    if n_frames == 0:
        return {}
    batch = decoder.get_frames_in_range(0, n_frames)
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
    frames_by_position: dict[int, av.VideoFrame] = {}
    for frame in frames:
        marker = frame.pts if frame.pts is not None else frame.dts
        if marker is None:
            raise ValueError(
                f"A decoded frame (codec={codec!r}, {n_messages} input messages) lost "
                "both its pts and dts through the mux/demux round trip -- cannot recover "
                "which original message it came from."
            )
        position = round(marker * frame.time_base)
        if position in frames_by_position:
            raise ValueError(
                f"Two decoded frames (codec={codec!r}, {n_messages} input messages) both "
                f"recovered position {position} -- the pts/dts identity mapping is not unique "
                "for this stream, refusing to silently pick one."
            )
        frames_by_position[position] = frame
    return frames_by_position


def build_gop_time_and_keyframe_index(
    mcap_path: str | Path, topic: str, codec: str
) -> tuple[np.ndarray, np.ndarray, bool, tuple[int, int, int]]:
    """``(log_time_ns, kf_positions, has_bframes, frame_shape)`` for one continuous
    GOP-encoded video channel. ``kf_positions`` indexes into the returned
    ``log_time_ns`` array -- the mcap-native analogue of
    :func:`lerobot.datasets.lance_utils.build_video_byte_index`'s byte-offset
    ``kf_indices``, except positions are over messages rather than file bytes.
    ``has_bframes`` records whether any decoded frame's picture type is B, which the
    reader uses to pick its decode strategy (see ``McapDatasetReader._gop_has_bframes``).
    ``frame_shape`` is ``(channels, height, width)`` from the first successfully decoded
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
       confirmed (including the parameter-set-only-message merge case right above) to
       give byte-identical ``log_time_ns``/``kf_positions`` to decoding every message,
       since libav's Annex-B parser reassembles access units and classifies NAL types at
       demux time already, the same as it does ahead of decode.
    2. A decode that stops at the first confirmed B-frame (or the stream's end, if none
       exists) to get ``has_bframes``/``frame_shape`` -- both are encoder-wide, constant
       -for-the-whole-channel properties, so there's nothing to gain from continuing to
       decode once a B-frame has been seen; only a genuinely B-frame-free channel pays
       the cost of a full decode, the same cost this function always paid before.

    Called once by the converter; never by the reader.
    """
    require_package("mcap", extra="mcap")
    require_package("av", extra="av-dep")

    message_log_times: list[int] = []
    raw_messages: list[bytes] = []
    with open(mcap_path, "rb") as f:
        reader = make_reader(f)
        for _schema, _channel, message in reader.iter_messages(topics=[topic], log_time_order=True):
            raw_messages.append(message.data)
            message_log_times.append(message.log_time)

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
        # against this channel's real message times by one slot (confirmed empirically).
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
    classification ``.decode()`` would use, confirmed (including the
    parameter-set-only-message merge case) to agree with a full decode exactly."""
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
    properties, so decoding stops at the first confirmed B-frame (or the stream's end,
    if none exists) rather than continuing through the rest of the episode."""
    require_package("av", extra="av-dep")
    has_bframes = False
    frame_shape: tuple[int, int, int] | None = None
    with av.open(_mux_annexb_to_buffer(messages, codec)) as in_container:
        in_stream = in_container.streams.video[0]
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
