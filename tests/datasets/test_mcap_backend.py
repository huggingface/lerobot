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
"""mcap storage backend: LeRobotDataset over an mcap root must return the same
items as over the default parquet/mp4 layout, through the same public class."""

import io
import json
import pickle
import sys
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("mcap")

import av
from mcap.reader import make_reader
from mcap.writer import CompressionType, IndexType, Writer
from PIL import Image as PILImage

from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.mcap_backend import (
    _GOP_FRAME_CACHE_CEILING_BYTES,
    _GOP_FRAME_CACHE_MARGIN,
    McapDatasetReader,
    _default_gop_frame_cache_bytes,
)
from lerobot.datasets.mcap_convert import (
    ChannelSpec,
    _materialize_via_writer,
    convert_lerobot_dataset_to_mcap,
    ingest_mcap_episodes,
    materialize_mcap_dataset,
)
from lerobot.datasets.mcap_utils import (
    EPISODE_START_TIME_COLUMN,
    McapRandomAccess,
    _recover_frames_by_position,
    _strip_sei_nal_units,
    build_gop_time_and_keyframe_index,
    count_annexb_pictures,
    iter_decode_by_position_torchcodec,
    iter_decode_packets_by_position,
    keyframe_index_column,
    log_time_column,
    mux_and_decode_by_position,
    mux_and_decode_by_position_torchcodec,
    protobuf_bytes_field,
    protobuf_bytes_field_number,
    torchcodec_decodes_raw_frames,
)
from lerobot.datasets.video_utils import FrameTimestampError
from lerobot.utils.import_utils import get_safe_default_video_backend

REPO_ID = "dummy/mcap-test"
FPS = 10


def _build_ground_truth(root: Path, total_episodes: int = 3, use_videos: bool = True) -> LeRobotDataset:
    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": None},
        "action": {"dtype": "float32", "shape": (6,), "names": None},
    }
    if use_videos:
        features["observation.images.cam"] = {
            "dtype": "video",
            "shape": (3, 32, 32),
            "names": ["channels", "height", "width"],
        }
    ds = LeRobotDataset.create(repo_id=REPO_ID, fps=FPS, features=features, root=root, use_videos=use_videos)
    rng = np.random.default_rng(0)
    for ep in range(total_episodes):
        n_frames = 12 + ep
        for _ in range(n_frames):
            frame = {
                "observation.state": torch.from_numpy(rng.random(6, dtype=np.float32)),
                "action": torch.from_numpy(rng.random(6, dtype=np.float32)),
                "task": f"task_{ep % 2}",
            }
            if use_videos:
                frame["observation.images.cam"] = torch.from_numpy(
                    rng.integers(0, 255, size=(3, 32, 32), dtype=np.uint8)
                )
            ds.add_frame(frame)
        ds.save_episode()
    ds.finalize()
    return LeRobotDataset(REPO_ID, root=root)


@pytest.fixture
def dataset_roots(tmp_path) -> tuple[Path, Path]:
    src_root = tmp_path / "src"
    upstream = _build_ground_truth(src_root, use_videos=False)
    mcap_root = tmp_path / "mcap"
    convert_lerobot_dataset_to_mcap(upstream, mcap_root)
    return src_root, mcap_root


@pytest.fixture
def video_dataset_roots(tmp_path) -> tuple[Path, Path]:
    src_root = tmp_path / "src_video"
    upstream = _build_ground_truth(src_root, total_episodes=2, use_videos=True)
    mcap_root = tmp_path / "mcap_video"
    convert_lerobot_dataset_to_mcap(upstream, mcap_root)
    return src_root, mcap_root


def assert_items_equal(actual: dict, expected: dict) -> None:
    assert set(actual) == set(expected)
    for key, expected_val in expected.items():
        if isinstance(expected_val, str):
            assert actual[key] == expected_val, key
        else:
            assert actual[key].dtype == expected_val.dtype, key
            assert actual[key].shape == expected_val.shape, key
            torch.testing.assert_close(actual[key], expected_val, rtol=0, atol=0, msg=key)


def test_tabular_parity(dataset_roots):
    src_root, mcap_root = dataset_roots
    upstream = LeRobotDataset(REPO_ID, root=src_root)
    mcap_ds = LeRobotDataset(REPO_ID, root=mcap_root)
    assert isinstance(mcap_ds.reader, McapDatasetReader)
    assert mcap_ds.meta.storage_format == "mcap"
    assert len(mcap_ds) == len(upstream)
    for idx in [0, len(upstream) // 2, len(upstream) - 1]:
        assert_items_equal(mcap_ds[idx], upstream[idx])

    # delta windows: first/last frames of an episode exercise clamping + pads
    fps = upstream.meta.fps
    delta_timestamps = {
        "observation.state": [-2 / fps, -1 / fps, 0.0],
        "action": [0.0, 1 / fps, 2 / fps, 3 / fps],
    }
    upstream_d = LeRobotDataset(REPO_ID, root=src_root, delta_timestamps=delta_timestamps)
    mcap_d = LeRobotDataset(REPO_ID, root=mcap_root, delta_timestamps=delta_timestamps)
    ep_start = int(upstream_d.meta.episodes[1]["dataset_from_index"])
    ep_end = int(upstream_d.meta.episodes[1]["dataset_to_index"])
    for idx in [ep_start, ep_start + 5, ep_end - 1]:
        expected = upstream_d[idx]
        actual = mcap_d[idx]
        assert actual["observation.state_is_pad"].tolist() == expected["observation.state_is_pad"].tolist()
        assert_items_equal(actual, expected)

    # batched fetch must equal singles (duplicates and overlapping windows included)
    indices = [3, 3, 17, ep_start, len(upstream) - 1]
    for idx, item in zip(indices, mcap_d.__getitems__(indices), strict=True):
        assert_items_equal(item, mcap_d[idx])

    # negative indexing mirrors upstream; out-of-range raises
    assert_items_equal(mcap_ds[-1], upstream[-1])
    with pytest.raises(IndexError):
        mcap_ds[len(mcap_ds)]

    # episode subset: relative/absolute mapping mirrors upstream
    upstream_s = LeRobotDataset(REPO_ID, root=src_root, episodes=[1])
    mcap_s = LeRobotDataset(REPO_ID, root=mcap_root, episodes=[1])
    assert len(mcap_s) == len(upstream_s)
    assert mcap_s.num_episodes == upstream_s.num_episodes
    assert mcap_s.absolute_to_relative_idx == upstream_s.reader._absolute_to_relative_idx
    for idx in [0, len(upstream_s) - 1]:
        assert_items_equal(mcap_s[idx], upstream_s[idx])


def test_video_parity(video_dataset_roots):
    src_root, mcap_root = video_dataset_roots
    upstream = LeRobotDataset(REPO_ID, root=src_root, video_backend="torchcodec")
    mcap_ds = LeRobotDataset(REPO_ID, root=mcap_root)
    for idx in [0, len(upstream) // 2, len(upstream) - 1]:
        assert_items_equal(mcap_ds[idx], upstream[idx])

    fps = upstream.meta.fps
    video_key = upstream.meta.video_keys[0]
    delta_timestamps = {video_key: [-1 / fps, 0.0, 1 / fps], "action": [0.0, 1 / fps]}
    upstream_d = LeRobotDataset(
        REPO_ID, root=src_root, delta_timestamps=delta_timestamps, video_backend="torchcodec"
    )
    mcap_d = LeRobotDataset(REPO_ID, root=mcap_root, delta_timestamps=delta_timestamps)
    ep_start = int(upstream_d.meta.episodes[1]["dataset_from_index"])
    for idx in [0, ep_start - 1, ep_start]:
        expected = upstream_d[idx]
        actual = mcap_d[idx]
        assert actual[f"{video_key}_is_pad"].tolist() == expected[f"{video_key}_is_pad"].tolist()
        assert_items_equal(actual, expected)

    # one-element window: squeeze semantics must match upstream's shape
    single = {video_key: [0.0]}
    upstream_1 = LeRobotDataset(REPO_ID, root=src_root, delta_timestamps=single, video_backend="torchcodec")
    mcap_1 = LeRobotDataset(REPO_ID, root=mcap_root, delta_timestamps=single)
    for idx in [0, len(upstream_1) - 1]:
        assert_items_equal(mcap_1[idx], upstream_1[idx])

    # return_uint8: raw frames, no normalization
    mcap_u8 = LeRobotDataset(REPO_ID, root=mcap_root, return_uint8=True)
    item = mcap_u8[0]
    assert item[video_key].dtype == torch.uint8


def test_tolerance_violation(video_dataset_roots):
    """Shifting an episode's sync-grid origin away from its real message times
    must raise, not silently return a mismatched frame."""
    _, mcap_root = video_dataset_roots
    info_path = mcap_root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    assert info["storage_format"] == "mcap"

    episodes_path = next((mcap_root / "meta" / "episodes").rglob("*.parquet"))
    import pyarrow.parquet as pq

    table = pq.read_table(episodes_path)
    col = table.column(EPISODE_START_TIME_COLUMN).to_pylist()
    # +37ms: off-grid (not a multiple of 1/fps=100ms) so it can't coincidentally
    # land back on a real message a whole number of frames away.
    col[0] += 37_000_000
    table = table.set_column(
        table.schema.get_field_index(EPISODE_START_TIME_COLUMN),
        EPISODE_START_TIME_COLUMN,
        [col],
    )
    pq.write_table(table, episodes_path)

    mcap_ds = LeRobotDataset(REPO_ID, root=mcap_root)
    with pytest.raises(FrameTimestampError):
        mcap_ds[0]


def _drop_column(episodes_path: Path, column: str) -> None:
    import pyarrow.parquet as pq

    table = pq.read_table(episodes_path)
    table = table.drop([column])
    pq.write_table(table, episodes_path)


def test_missing_required_column_raises(dataset_roots):
    """A dataset missing one of the base mcap columns (not just a sync-index column)
    must fail with a clear, named error -- not a raw pyarrow KeyError."""
    _, mcap_root = dataset_roots
    episodes_path = next((mcap_root / "meta" / "episodes").rglob("*.parquet"))
    _drop_column(episodes_path, EPISODE_START_TIME_COLUMN)

    with pytest.raises(ValueError, match=EPISODE_START_TIME_COLUMN):
        LeRobotDataset(REPO_ID, root=mcap_root)


def test_missing_sync_index_column_raises(gop_ingest_root):
    """A dataset missing a GOP video channel's mcap/{key}/log_time_ns column (the mcap
    equivalent of lance's VIDEO_INDEX_COLUMNS) must fail with a clear, named error --
    unlike a tabular channel's (see test_missing_tabular_log_time_column_is_rebuilt),
    a GOP channel's keyframe index can't be cheaply rebuilt at read time, so ingest
    always persists it and its absence is never recoverable. Note that a plain
    (non-GOP) video channel, like the ones convert_lerobot_dataset_to_mcap writes, is
    just as lazily-rebuildable as a tabular channel -- only an actual GOP codec channel
    exercises this path, hence this fixture over video_dataset_roots."""
    dst_root, _ = gop_ingest_root
    episodes_path = next((dst_root / "meta" / "episodes").rglob("*.parquet"))
    _drop_column(episodes_path, log_time_column(GOP_VIDEO_KEY))

    with pytest.raises(ValueError, match="sync-index column"):
        LeRobotDataset("gop/mcap", root=dst_root)


def test_missing_tabular_log_time_column_is_rebuilt(dataset_roots):
    """A tabular channel's mcap/{key}/log_time_ns column being absent from
    meta/episodes is not an error -- see _LazyChannelLogTimeNs in mcap_backend.py: the
    reader rebuilds it lazily, per episode, from the raw .mcap file's own MessageIndex
    records (no chunk decompression needed), and the dataset must still read back
    bit-identical values."""
    src_root, mcap_root = dataset_roots
    episodes_path = next((mcap_root / "meta" / "episodes").rglob("*.parquet"))
    _drop_column(episodes_path, log_time_column("action"))

    upstream = LeRobotDataset(REPO_ID, root=src_root)
    mcap_ds = LeRobotDataset(REPO_ID, root=mcap_root)
    assert log_time_column("action") not in mcap_ds.meta.episodes.column_names
    for idx in [0, len(upstream) // 2, len(upstream) - 1]:
        assert_items_equal(mcap_ds[idx], upstream[idx])


def test_missing_episode_file_raises(dataset_roots):
    """A dataset whose episode metadata references an .mcap file that isn't on disk
    (incomplete download, wrong root, ...) must fail clearly, not with a raw open() error."""
    _, mcap_root = dataset_roots
    mcap_file = next((mcap_root / "data").rglob("*.mcap"))
    mcap_file.unlink()

    with pytest.raises(FileNotFoundError, match="missing on disk"):
        LeRobotDataset(REPO_ID, root=mcap_root)


def test_pickle_and_dataloader(dataset_roots):
    _, mcap_root = dataset_roots
    mcap_ds = LeRobotDataset(REPO_ID, root=mcap_root)
    restored = pickle.loads(pickle.dumps(mcap_ds))
    assert_items_equal(restored[7], mcap_ds[7])

    loader = torch.utils.data.DataLoader(mcap_ds, batch_size=8, num_workers=0, shuffle=True)
    batch = next(iter(loader))
    assert batch["observation.state"].shape[0] == 8
    assert len(batch["task"]) == 8


# ── ingest_mcap_episodes: onboarding raw, independently-recorded mcap files ──────────
#
# Unlike every other fixture in this file, these datasets never pass through a
# LeRobotDataset at all before becoming mcap -- they're written directly with
# mcap.writer.Writer on arbitrary topic names (no topic_for_key convention), with
# channels at genuinely different native rates, irregular jitter, a channel that
# starts late and one that stops early, and a deliberate multi-second dropout. This
# is the actual "any mcap dataset" onboarding path ingest_mcap_episodes exists for.

CHALLENGE_FPS = 20  # below /cam/wrist's ~30Hz and /robot/joint_state's ~100Hz, above /cam/top's ~12Hz
CHALLENGE_TOLERANCE_S = 0.06  # covers normal jitter + up to half of /cam/top's ~83ms period
CHALLENGE_IMG_SIZE = 24
CHALLENGE_DURATIONS = (7.0, 11.0, 9.0)
CHALLENGE_GRIP_LATE_START_S = 0.4  # gripper_cmd comes online 0.4s after the sensors
CHALLENGE_DROPOUT_WINDOW = (  # raw-local seconds into episode 1 where /cam/top is silent
    CHALLENGE_DURATIONS[1] * 0.4,
    CHALLENGE_DURATIONS[1] * 0.4 + 1.2,
)


def _challenge_png(rng: np.random.Generator) -> bytes:
    frame = rng.integers(0, 255, size=(CHALLENGE_IMG_SIZE, CHALLENGE_IMG_SIZE, 3), dtype=np.uint8)
    buf = io.BytesIO()
    PILImage.fromarray(frame).save(buf, format="PNG")
    return buf.getvalue()


def _irregular_jitter(rng: np.random.Generator, n: int, base_jitter_s: float) -> np.ndarray:
    """Mix of small continuous jitter and occasional larger delay spikes -- more
    realistic than uniform jitter (real sensors have bursty scheduling delays)."""
    jitter = rng.normal(0.0, base_jitter_s / 2, n)
    spike_mask = rng.random(n) < 0.05
    jitter[spike_mask] += rng.uniform(base_jitter_s, base_jitter_s * 3, spike_mask.sum())
    return jitter


def _write_raw_episode(path: Path, duration_s: float, ep_idx: int, seed: int) -> None:
    """Write one raw, independently-timestamped mcap recording -- no LeRobot or
    topic_for_key convention involved, exactly what a real logging pipeline produces."""
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        writer = Writer(f)
        writer.start()
        channels = {
            "/cam/wrist": writer.register_channel(topic="/cam/wrist", message_encoding="png", schema_id=0),
            "/cam/top": writer.register_channel(topic="/cam/top", message_encoding="png", schema_id=0),
            "/robot/joint_state": writer.register_channel(
                topic="/robot/joint_state",
                message_encoding="raw",
                schema_id=writer.register_schema(name="joint_state", encoding="jsonschema", data=b"{}"),
            ),
            "/robot/gripper_cmd": writer.register_channel(
                topic="/robot/gripper_cmd",
                message_encoding="raw",
                schema_id=writer.register_schema(name="gripper_cmd", encoding="jsonschema", data=b"{}"),
            ),
        }

        epoch_s = 1.0  # keeps every jittered timestamp comfortably non-negative (mcap log_time is uint64)

        def emit(topic: str, t_s: float, data: bytes) -> None:
            t_ns = round((t_s + epoch_s) * 1e9)
            writer.add_message(channel_id=channels[topic], log_time=t_ns, data=data, publish_time=t_ns)

        # /robot/joint_state: ~100Hz, small jitter, spans the full episode.
        n = int(duration_s * 100)
        times = np.arange(n) / 100 + _irregular_jitter(rng, n, 0.002)
        for t in np.sort(times):
            emit("/robot/joint_state", float(t), rng.random(7).astype(np.float32).tobytes())

        # /robot/gripper_cmd: ~15Hz, starts late (actuator online after the sensors).
        n = int((duration_s - CHALLENGE_GRIP_LATE_START_S) * 15)
        times = CHALLENGE_GRIP_LATE_START_S + np.arange(n) / 15 + _irregular_jitter(rng, n, 0.01)
        for t in np.sort(times):
            emit("/robot/gripper_cmd", float(t), rng.random(1).astype(np.float32).tobytes())

        # /cam/wrist: ~30Hz, small jitter, spans the full episode.
        n = int(duration_s * 30)
        times = np.arange(n) / 30 + _irregular_jitter(rng, n, 0.005)
        for t in np.sort(times):
            emit("/cam/wrist", float(t), _challenge_png(rng))

        # /cam/top: ~12Hz. Episode 1 has a dropout mid-recording (dropped connection);
        # episode 2 stops early (camera disconnects before the rest).
        end = duration_s - 0.3 if ep_idx == 2 else duration_s
        n = int(end * 12)
        times = np.arange(n) / 12 + _irregular_jitter(rng, n, 0.01)
        if ep_idx == 1:
            gap_start, gap_end = CHALLENGE_DROPOUT_WINDOW
            times = times[(times < gap_start) | (times > gap_end)]
        for t in np.sort(times):
            if 0 <= t <= duration_s:
                emit("/cam/top", float(t), _challenge_png(rng))

        writer.finish()


@pytest.fixture
def challenging_ingest_root(tmp_path) -> Path:
    raw_dir = tmp_path / "raw"
    for ep_idx, duration in enumerate(CHALLENGE_DURATIONS):
        _write_raw_episode(raw_dir / f"session_{ep_idx}.mcap", duration, ep_idx, seed=ep_idx)

    channels = [
        ChannelSpec(key="observation.images.wrist", topic="/cam/wrist", kind="video"),
        ChannelSpec(key="observation.images.top", topic="/cam/top", kind="video"),
        ChannelSpec(
            key="observation.state", topic="/robot/joint_state", kind="tabular", dtype="float32", shape=(7,)
        ),
        ChannelSpec(key="action", topic="/robot/gripper_cmd", kind="tabular", dtype="float32", shape=(1,)),
    ]
    dst_root = tmp_path / "ingested_mcap"
    ingest_mcap_episodes(
        mcap_paths=[raw_dir / f"session_{ep_idx}.mcap" for ep_idx in range(len(CHALLENGE_DURATIONS))],
        channels=channels,
        dst_root=dst_root,
        fps=CHALLENGE_FPS,
        robot_type="bench-arm",
        tasks=["pick up the cube", "place the cube", "pick up the cube"],
    )
    return dst_root


def test_ingest_raw_mcap_episodes_dropout_raises(challenging_ingest_root):
    """A real dropout (not matched to any grid frame within tolerance) must raise for
    every grid frame genuinely inside it, and must not raise anywhere else -- the core
    correctness property of onboarding genuinely async, multi-rate, unrelated-topic data."""
    ds = LeRobotDataset("challenge/mcap", root=challenging_ingest_root, tolerance_s=CHALLENGE_TOLERANCE_S)
    assert ds.meta.total_episodes == 3

    ep1 = ds.meta.episodes[1]
    ep1_start, ep1_end = int(ep1["dataset_from_index"]), int(ep1["dataset_to_index"])
    gap_window = CHALLENGE_DROPOUT_WINDOW
    # /cam/top only samples every ~1/12s, so the first/last usable frame after/before the
    # gap can itself be up to one period further from the edge than the dropout's exact
    # bounds -- margin accounts for that natural edge effect, not a reader bug.
    edge_margin_s = 1 / 12
    # Grid frame 0 sits at the INTERSECTION start, i.e. raw-local t=0.4s (gripper_cmd is
    # the last channel to come online) -- shift back to raw-local time to compare.
    grid_origin_raw_local_s = CHALLENGE_GRIP_LATE_START_S

    n_ok = n_gap_raised = n_edge = 0
    for abs_idx in range(ep1_start, ep1_end):
        t_s = (abs_idx - ep1_start) / CHALLENGE_FPS + grid_origin_raw_local_s
        in_gap = gap_window[0] < t_s < gap_window[1]
        near_edge = (
            gap_window[0] - edge_margin_s < t_s <= gap_window[0]
            or gap_window[1] <= t_s < gap_window[1] + edge_margin_s
        )
        if near_edge:
            # Either outcome is acceptable right at the boundary; just tally it.
            try:
                ds[abs_idx]
                n_ok += 1
            except FrameTimestampError:
                n_edge += 1
            continue
        try:
            ds[abs_idx]
            assert not in_gap, f"frame at t={t_s:.2f}s inside the dropout did NOT raise"
            n_ok += 1
        except FrameTimestampError:
            assert in_gap, f"frame at t={t_s:.2f}s outside the dropout unexpectedly raised"
            n_gap_raised += 1

    assert n_ok > 0
    assert n_gap_raised > 0


def test_ingest_raw_mcap_episodes_unaffected_episodes_readable(challenging_ingest_root):
    """Episodes with no dropout (just late-starting/early-stopping channels) must read
    every frame without error."""
    ds = LeRobotDataset("challenge/mcap", root=challenging_ingest_root, tolerance_s=CHALLENGE_TOLERANCE_S)
    for ep_idx in (0, 2):
        ep = ds.meta.episodes[ep_idx]
        for abs_idx in range(int(ep["dataset_from_index"]), int(ep["dataset_to_index"])):
            ds[abs_idx]


def test_ingest_raw_mcap_episodes_batched_and_delta_timestamps(challenging_ingest_root):
    """Batched get_items and cross-episode-boundary delta-timestamp windows must work
    on genuinely independent, multi-rate, unrelated-topic-name source data."""
    ds = LeRobotDataset("challenge/mcap", root=challenging_ingest_root, tolerance_s=CHALLENGE_TOLERANCE_S)
    ep1_end = int(ds.meta.episodes[1]["dataset_to_index"])
    delta_timestamps = {
        "observation.state": [-2 / CHALLENGE_FPS, -1 / CHALLENGE_FPS, 0.0],
        "observation.images.wrist": [-1 / CHALLENGE_FPS, 0.0],
    }
    ds_d = LeRobotDataset(
        "challenge/mcap",
        root=challenging_ingest_root,
        delta_timestamps=delta_timestamps,
        tolerance_s=CHALLENGE_TOLERANCE_S,
    )
    batch = ds_d.__getitems__([0, 5, ep1_end - 1, len(ds_d) - 1])
    for item in batch:
        assert item["observation.state"].shape == (3, 7)
        assert item["observation.images.wrist"].shape[1:] == (3, CHALLENGE_IMG_SIZE, CHALLENGE_IMG_SIZE)


# ── GOP-encoded video channels: a continuous H.264 bitstream, not per-message images ──
#
# Real mcap recordings (e.g. foxglove.CompressedVideo) often store video as one
# continuous, GOP-compressed bitstream rather than standalone-decodable PNG/JPEG per
# message: each message is a raw H.264 packet that depends on the preceding keyframe.
# These fixtures encode a genuinely GOP-structured clip (fixed keyframe interval, no
# B-frames) and feed its raw packets into an mcap channel exactly as a real recorder
# would, to exercise ingest_mcap_episodes's and McapDatasetReader's native support for
# that layout -- as opposed to every other fixture in this file, which only ever sees
# independently-decodable image bytes.

GOP_FPS = 20
GOP_SIZE = 8
GOP_FRAME_SIZE = 48
GOP_EPISODE_FRAMES = (40, 24)
GOP_VIDEO_KEY = "observation.images.cam"
GOP_TOPIC = "/cam/gop"


def _encode_gop_h264(
    n_frames: int, fps: int, gop_size: int, seed: int
) -> tuple[list[bytes], list[np.ndarray]]:
    """Encode a synthetic smoothly-varying clip as H.264 with a fixed keyframe interval
    (no B-frames, no scene-cut re-keyframing -- a real closed-GOP stream). Returns the
    raw per-access-unit packet bytes (one per message, in order) and the frames
    (H, W, C uint8) a decoder actually produces for them -- the ground truth the reader
    must reproduce bit-for-bit, since H.264 decode is deterministic given the same bytes.
    """
    enc_ctx = av.CodecContext.create("h264", "w")
    enc_ctx.width = GOP_FRAME_SIZE
    enc_ctx.height = GOP_FRAME_SIZE
    enc_ctx.pix_fmt = "yuv420p"
    enc_ctx.gop_size = gop_size
    enc_ctx.time_base = Fraction(1, fps)
    enc_ctx.options = {"bf": "0", "x264-params": f"scenecut=0:keyint={gop_size}:min-keyint={gop_size}"}

    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, size=(GOP_FRAME_SIZE, GOP_FRAME_SIZE, 3), dtype=np.uint8)
    packets: list[bytes] = []
    for i in range(n_frames):
        source = np.roll(base, (i * 3) % GOP_FRAME_SIZE, axis=1)
        frame = av.VideoFrame.from_ndarray(source, format="rgb24").reformat(format="yuv420p")
        frame.pts = i
        for packet in enc_ctx.encode(frame):
            packets.append(bytes(packet))
    for packet in enc_ctx.encode(None):
        packets.append(bytes(packet))

    dec_ctx = av.CodecContext.create("h264", "r")
    frames = [
        decoded.to_ndarray(format="rgb24") for data in packets for decoded in dec_ctx.decode(av.Packet(data))
    ]
    assert len(frames) == n_frames, "one message must decode to exactly one frame in this test's scope"
    return packets, frames


def _write_raw_gop_mcap(path: Path, packets: list[bytes], fps: int) -> None:
    """Write one raw mcap episode whose only channel is a continuous H.264 bitstream --
    message_encoding names the codec, same convention a real foxglove.CompressedVideo
    recorder's channel would use, but without the protobuf wrapper (out of scope)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        writer = Writer(f)
        writer.start()
        channel_id = writer.register_channel(topic=GOP_TOPIC, message_encoding="h264", schema_id=0)
        for i, data in enumerate(packets):
            t_ns = round(i / fps * 1e9) + 1_000_000_000  # comfortably positive, arbitrary origin
            writer.add_message(channel_id=channel_id, log_time=t_ns, data=data, publish_time=t_ns)
        writer.finish()


@pytest.fixture
def gop_ingest_root(tmp_path) -> tuple[Path, list[list[np.ndarray]]]:
    raw_dir = tmp_path / "raw_gop"
    ground_truth: list[list[np.ndarray]] = []
    paths = []
    for ep_idx, n_frames in enumerate(GOP_EPISODE_FRAMES):
        packets, frames = _encode_gop_h264(n_frames, GOP_FPS, GOP_SIZE, seed=ep_idx)
        path = raw_dir / f"ep_{ep_idx}.mcap"
        _write_raw_gop_mcap(path, packets, GOP_FPS)
        paths.append(path)
        ground_truth.append(frames)

    dst_root = tmp_path / "gop_mcap"
    ingest_mcap_episodes(
        mcap_paths=paths,
        channels=[ChannelSpec(key=GOP_VIDEO_KEY, topic=GOP_TOPIC, kind="video", codec="h264")],
        dst_root=dst_root,
        fps=GOP_FPS,
        robot_type="gop-bench",
        tasks="encode test",
    )
    return dst_root, ground_truth


def test_ingest_gop_video_metadata(gop_ingest_root):
    """A GOP-encoded channel must round-trip its codec and keyframe index through
    meta/info.json and meta/episodes -- the signal the reader keys its decode path on."""
    dst_root, _ = gop_ingest_root
    ds = LeRobotDataset("gop/mcap", root=dst_root)
    assert ds.meta.features[GOP_VIDEO_KEY]["video_codec"] == "h264"
    assert keyframe_index_column(GOP_VIDEO_KEY) in ds.meta.episodes.column_names

    for ep_idx, n_frames in enumerate(GOP_EPISODE_FRAMES):
        kf_positions = ds.meta.episodes[ep_idx][keyframe_index_column(GOP_VIDEO_KEY)]
        expected = list(range(0, n_frames, GOP_SIZE))
        assert kf_positions == expected


def test_default_frame_cache_budget_is_split_between_workers_and_capped_by_ram(gop_ingest_root, monkeypatch):
    """The default budget must keep every DataLoader worker's cache together within a
    fraction of physical RAM, resolved inside each worker; an explicit budget is kept."""
    import lerobot.datasets.mcap_backend as mcap_backend

    dst_root, _ = gop_ingest_root
    reader = LeRobotDataset("gop/mcap", root=dst_root).reader
    ram = 8 << 30
    monkeypatch.setattr(mcap_backend, "_physical_memory_bytes", lambda: ram)
    reader._gop_frame_cache_requested = 20 << 30  # a working set far larger than RAM allows

    for workers in (1, 4):
        monkeypatch.setattr(mcap_backend, "_dataloader_num_workers", lambda workers=workers: workers)
        reader._ensure_open()
        expected = int(ram * mcap_backend._GOP_FRAME_CACHE_RAM_FRACTION) // workers
        assert reader._gop_frame_cache.byte_budget == expected

    # Unpickled in a worker: the cache is re-resolved there, not inherited.
    clone = pickle.loads(pickle.dumps(reader))
    assert clone._gop_frame_cache.byte_budget == 0
    clone._ensure_open()
    assert clone._gop_frame_cache.byte_budget == expected

    reader._gop_frame_cache_explicit = True
    reader._gop_frame_cache_workers = None
    reader._ensure_open()
    assert reader._gop_frame_cache.byte_budget == 20 << 30


def test_pyav_cache_keeps_decoder_frames_and_serves_identical_pixels(gop_ingest_root):
    """The pyav path caches decoded ``av.VideoFrame``s and converts to RGB only when a frame is
    served; fresh decodes and cache hits must both match the source frames exactly."""
    dst_root, ground_truth = gop_ingest_root
    ds = LeRobotDataset("gop/mcap", root=dst_root, return_uint8=True, video_backend="pyav")
    start = int(ds.meta.episodes[0]["dataset_from_index"])
    target = GOP_SIZE - 1  # decoding it decodes (and caches) the whole first GOP
    for _ in range(2):  # fresh decode, then cache hit
        np.testing.assert_array_equal(
            ds[start + target][GOP_VIDEO_KEY].numpy(), np.transpose(ground_truth[0][target], (2, 0, 1))
        )
    cached = list(ds.reader._gop_frame_cache._items.values())
    assert len(cached) == GOP_SIZE
    assert all(isinstance(frame, av.VideoFrame) for frame, _nbytes in cached)
    # Served from the cache without a decode: a frame decoded earlier in the same window.
    np.testing.assert_array_equal(
        ds[start + 1][GOP_VIDEO_KEY].numpy(), np.transpose(ground_truth[0][1], (2, 0, 1))
    )


def test_torchcodec_cache_keeps_raw_frames_and_serves_matching_pixels(gop_ingest_root):
    """With TorchCodec 0.17+, the cache holds every decoded frame as a ``RawFrame`` (the
    decoder's own YUV) and converts to RGB only when one is served, like the pyav path."""
    if get_safe_default_video_backend() != "torchcodec" or not torchcodec_decodes_raw_frames():
        pytest.skip("needs TorchCodec 0.17+ able to decode on this platform")
    from torchcodec.decoders import RawFrame

    dst_root, ground_truth = gop_ingest_root
    ds = LeRobotDataset("gop/mcap", root=dst_root, return_uint8=True, video_backend="torchcodec")
    start = int(ds.meta.episodes[0]["dataset_from_index"])
    target = GOP_SIZE - 1  # decoding it decodes (and caches) the whole first GOP
    for local_idx in (target, target, 1):  # fresh decode, cache hit, earlier frame of the window
        actual = ds[start + local_idx][GOP_VIDEO_KEY].numpy().astype(int)
        assert np.abs(actual - np.transpose(ground_truth[0][local_idx], (2, 0, 1))).max() <= 2
    cached = list(ds.reader._gop_frame_cache._items.values())
    assert len(cached) == GOP_SIZE
    assert all(isinstance(frame, RawFrame) for frame, _nbytes in cached)
    h, w = ground_truth[0][0].shape[:2]
    assert all(nbytes == h * w * 3 // 2 for _frame, nbytes in cached)  # YUV 4:2:0, not RGB


@pytest.mark.parametrize("leading_parameter_sets", [False, True])
def test_torchcodec_raw_frames_match_pyav_by_position(leading_parameter_sets):
    if get_safe_default_video_backend() != "torchcodec" or not torchcodec_decodes_raw_frames():
        pytest.skip("needs TorchCodec 0.17+ able to decode on this platform")
    from torchcodec.decoders import ColorConverter

    packets, _ = _encode_gop_h264(GOP_SIZE * 3 + 5, GOP_FPS, GOP_SIZE, seed=5)
    if leading_parameter_sets:
        packets = [_sps_pps_only(packets[0])] + packets
    expected = {
        pos: frame.to_ndarray(format="rgb24").transpose(2, 0, 1)
        for pos, frame in mux_and_decode_by_position(packets, "h264").items()
    }
    raw = dict(iter_decode_by_position_torchcodec(packets, "h264"))
    assert sorted(raw) == sorted(expected)
    converter = ColorConverter()
    for pos, frame in raw.items():
        actual = converter.convert(frame).data.numpy().astype(int)
        assert np.abs(actual - expected[pos].astype(int)).max() <= 2, pos


@pytest.mark.parametrize("video_backend", ["pyav", "torchcodec", "torchcodec-rgb-only"])
def test_ingest_gop_video_random_access_correctness(gop_ingest_root, video_backend, monkeypatch):
    """Decoded frames at scattered/shuffled indices -- not just sequential ones -- must
    match what a plain, from-scratch decode of the same packets produces (exactly for
    pyav; torchcodec's own RGB conversion may round a pixel differently).
    ``torchcodec-rgb-only`` is the path for TorchCodec before 0.17 (no raw frames)."""
    if video_backend != "pyav" and get_safe_default_video_backend() != "torchcodec":
        pytest.skip("torchcodec cannot decode on this platform")
    if video_backend == "torchcodec-rgb-only":
        import lerobot.datasets.mcap_backend as mcap_backend

        monkeypatch.setattr(mcap_backend, "torchcodec_decodes_raw_frames", lambda: False)
        video_backend = "torchcodec"
    dst_root, ground_truth = gop_ingest_root
    ds = LeRobotDataset("gop/mcap", root=dst_root, return_uint8=True, video_backend=video_backend)
    max_diff = 0 if video_backend == "pyav" else 2

    rng = np.random.default_rng(0)
    for ep_idx, n_frames in enumerate(GOP_EPISODE_FRAMES):
        ep = ds.meta.episodes[ep_idx]
        start = int(ep["dataset_from_index"])
        order = rng.permutation(n_frames)[: min(12, n_frames)]
        for local_idx in order:
            item = ds[start + int(local_idx)]
            actual = item[GOP_VIDEO_KEY].numpy()
            expected = np.transpose(ground_truth[ep_idx][local_idx], (2, 0, 1))
            assert np.abs(actual.astype(int) - expected.astype(int)).max() <= max_diff, local_idx

    # Batched + duplicated + out-of-order indices across both episodes in one call.
    ep0_start = int(ds.meta.episodes[0]["dataset_from_index"])
    ep1_start = int(ds.meta.episodes[1]["dataset_from_index"])
    indices = [ep1_start + 10, ep0_start + 2, ep1_start + 10, ep0_start + 2, ep1_start + 0]
    items = ds.__getitems__(indices)
    for idx, item in zip(indices, items, strict=True):
        assert_items_equal(item, ds[idx])


def test_ingest_gop_video_decode_uses_keyframe_index(gop_ingest_root):
    """Decoding a single late frame must only replay packets from its preceding
    keyframe onward, not the whole episode from the start -- the entire point of
    building/using the keyframe index instead of a from-scratch decode per read."""
    dst_root, _ = gop_ingest_root
    ds = LeRobotDataset("gop/mcap", root=dst_root, return_uint8=True)

    ep_idx = 0
    n_frames = GOP_EPISODE_FRAMES[ep_idx]
    start = int(ds.meta.episodes[ep_idx]["dataset_from_index"])
    target_local_idx = n_frames - 2  # deep into the last GOP, far from episode start
    expected_kf = (target_local_idx // GOP_SIZE) * GOP_SIZE
    expected_messages_decoded = target_local_idx - expected_kf + 1

    with patch("lerobot.datasets.mcap_backend.av.Packet", wraps=av.Packet) as counted_packet:
        ds[start + target_local_idx]
        assert counted_packet.call_count == expected_messages_decoded
        assert counted_packet.call_count < n_frames


def test_ingest_gop_video_decode_caches_across_reads(gop_ingest_root):
    """A repeat read of the same frame -- or of a DIFFERENT frame already covered by a
    previously-decoded window -- must not touch the codec again at all: confirmed on
    real Labelbox/robotics-datasets content that without this cache, a shuffled
    batch_size=1 DataLoader re-decodes the entire remaining episode on every single
    query (a ~390x slowdown against the default format), since a real recording's
    episode is routinely shorter than the encoder's keyframe interval."""
    dst_root, _ = gop_ingest_root
    ds = LeRobotDataset("gop/mcap", root=dst_root, return_uint8=True)

    ep_idx = 0
    n_frames = GOP_EPISODE_FRAMES[ep_idx]
    start = int(ds.meta.episodes[ep_idx]["dataset_from_index"])
    target_local_idx = n_frames - 2  # deep into the last GOP, far from episode start
    expected_kf = (target_local_idx // GOP_SIZE) * GOP_SIZE
    expected_messages_decoded = target_local_idx - expected_kf + 1

    with patch("lerobot.datasets.mcap_backend.av.Packet", wraps=av.Packet) as counted_packet:
        first = ds[start + target_local_idx]
        assert counted_packet.call_count == expected_messages_decoded

        # Exact same frame again: must be a pure cache hit, zero new decode work.
        again = ds[start + target_local_idx]
        assert counted_packet.call_count == expected_messages_decoded
        np.testing.assert_array_equal(first[GOP_VIDEO_KEY].numpy(), again[GOP_VIDEO_KEY].numpy())

        # A DIFFERENT frame, but one already decoded as a byproduct of that same
        # [preceding keyframe, target] window -- also a pure cache hit.
        neighbor = ds[start + target_local_idx - 1]
        assert counted_packet.call_count == expected_messages_decoded
        assert neighbor[GOP_VIDEO_KEY].shape == first[GOP_VIDEO_KEY].shape


# --- Tabular codec ingest: a vendor's native protobuf message, decoded at read time,
# never transcoded into LeRobot's own packed-tensor format at convert time. ---

TABULAR_CODEC_KEY = "observation.state"
TABULAR_CODEC_TOPIC = "/robot/pose"
TABULAR_CODEC_FPS = 10
TABULAR_CODEC_EPISODE_FRAMES = (6, 4)


def _build_test_pose_message_class():
    """A tiny, self-contained protobuf message (3 float fields) built directly from a
    FileDescriptorProto -- no compiled .proto/_pb2 module needed -- standing in for a
    real vendor schema (e.g. foxglove.PoseInFrame.position). Returns the generated
    message class and the FileDescriptorSet bytes mcap stores as the channel's schema."""
    pytest.importorskip("mcap_protobuf")
    from google.protobuf import descriptor_pb2
    from google.protobuf.descriptor_pool import DescriptorPool
    from google.protobuf.message_factory import GetMessageClass

    fdp = descriptor_pb2.FileDescriptorProto()
    fdp.name = "lerobot_test_pose.proto"
    fdp.package = "lerobot_test"
    fdp.syntax = "proto3"
    msg = fdp.message_type.add()
    msg.name = "Pose"
    for i, fname in enumerate(["x", "y", "z"], start=1):
        field = msg.field.add()
        field.name = fname
        field.number = i
        field.type = descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT
        field.label = descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL

    pool = DescriptorPool()
    pool.Add(fdp)
    message_class = GetMessageClass(pool.FindMessageTypeByName("lerobot_test.Pose"))

    fds = descriptor_pb2.FileDescriptorSet()
    fds.file.append(fdp)
    return message_class, fds.SerializeToString()


def _write_raw_tabular_protobuf_mcap(
    path: Path,
    topic: str,
    values: list[tuple[float, float, float]],
    fps: int,
    message_class,
    schema_data: bytes,
) -> None:
    """One raw mcap episode whose only channel is a protobuf-encoded tabular topic --
    exactly what a real vendor recording pipeline (e.g. a foxglove.PoseInFrame-style
    proprio topic) produces. No LeRobot packed-tensor bytes anywhere in this file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        writer = Writer(f)
        writer.start()
        schema_id = writer.register_schema(name="lerobot_test.Pose", encoding="protobuf", data=schema_data)
        channel_id = writer.register_channel(topic=topic, message_encoding="protobuf", schema_id=schema_id)
        for i, (x, y, z) in enumerate(values):
            t_ns = round(i / fps * 1e9) + 1_000_000_000  # comfortably positive, arbitrary origin
            data = message_class(x=x, y=y, z=z).SerializeToString()
            writer.add_message(channel_id=channel_id, log_time=t_ns, data=data, publish_time=t_ns)
        writer.finish()


@pytest.fixture
def tabular_codec_ingest_root(tmp_path) -> tuple[Path, list[list[tuple[float, float, float]]]]:
    message_class, schema_data = _build_test_pose_message_class()
    raw_dir = tmp_path / "raw_tabular_codec"
    ground_truth: list[list[tuple[float, float, float]]] = []
    paths = []
    for ep_idx, n_frames in enumerate(TABULAR_CODEC_EPISODE_FRAMES):
        values = [(float(ep_idx * 100 + i), float(i) * 2.0, float(i) * 3.0) for i in range(n_frames)]
        path = raw_dir / f"ep_{ep_idx}.mcap"
        _write_raw_tabular_protobuf_mcap(
            path, TABULAR_CODEC_TOPIC, values, TABULAR_CODEC_FPS, message_class, schema_data
        )
        paths.append(path)
        ground_truth.append(values)

    dst_root = tmp_path / "tabular_codec_mcap"
    ingest_mcap_episodes(
        mcap_paths=paths,
        channels=[
            ChannelSpec(
                key=TABULAR_CODEC_KEY,
                topic=TABULAR_CODEC_TOPIC,
                kind="tabular",
                dtype="float32",
                shape=(3,),
                codec="protobuf",
                field_paths=["x", "y", "z"],
            )
        ],
        dst_root=dst_root,
        fps=TABULAR_CODEC_FPS,
        robot_type="tabular-codec-bench",
        tasks="pose test",
    )
    return dst_root, ground_truth


def test_ingest_tabular_codec_metadata(tabular_codec_ingest_root):
    """A protobuf-codec tabular channel must round-trip its codec/schema/field_paths
    through meta/info.json unchanged -- the signal the reader keys its decode path on."""
    dst_root, _ = tabular_codec_ingest_root
    ds = LeRobotDataset("tabular-codec/mcap", root=dst_root)
    ft = ds.meta.features[TABULAR_CODEC_KEY]
    assert ft["codec"] == "protobuf"
    assert ft["schema_name"] == "lerobot_test.Pose"
    assert ft["schema_encoding"] == "protobuf"
    assert ft["field_paths"] == ["x", "y", "z"]
    assert ds.reader._tabular_codec[TABULAR_CODEC_KEY] == "protobuf"


def test_ingest_tabular_codec_values(tabular_codec_ingest_root):
    """Reading back a frame must decode the vendor's native protobuf bytes directly --
    no convert-time transcode into LeRobot's packed-tensor format ever happens."""
    dst_root, ground_truth = tabular_codec_ingest_root
    ds = LeRobotDataset("tabular-codec/mcap", root=dst_root)

    for ep_idx, values in enumerate(ground_truth):
        start = int(ds.meta.episodes[ep_idx]["dataset_from_index"])
        for local_idx, expected in enumerate(values):
            item = ds[start + local_idx]
            np.testing.assert_allclose(item[TABULAR_CODEC_KEY].numpy(), np.array(expected, dtype=np.float32))


def test_tabular_codec_dataset_pickles_and_spawn_workers_read(tabular_codec_ingest_root):
    """mcap_protobuf decoders are closures: the reader must drop and rebuild them across
    pickling, or a DataLoader with workers fails under the "spawn" start method."""
    dst_root, ground_truth = tabular_codec_ingest_root
    ds = LeRobotDataset("tabular-codec/mcap", root=dst_root)
    _ = ds[0]
    restored = pickle.loads(pickle.dumps(ds))
    np.testing.assert_array_equal(restored[1][TABULAR_CODEC_KEY].numpy(), ds[1][TABULAR_CODEC_KEY].numpy())

    loader = torch.utils.data.DataLoader(ds, batch_size=4, num_workers=1, multiprocessing_context="spawn")
    batch = next(iter(loader))
    np.testing.assert_allclose(
        batch[TABULAR_CODEC_KEY][0].numpy(), np.array(ground_truth[0][0], dtype=np.float32)
    )


def test_ingest_tabular_codec_repeated_field(tmp_path):
    """A single field_path may point at a repeated (array-valued) protobuf field -- e.g.
    a real vendor arm-state message's ``position`` being 6 floats, not 6 separate scalar
    fields -- and must flatten/concatenate exactly like a mix of scalar paths would."""
    pytest.importorskip("mcap_protobuf")
    from google.protobuf import descriptor_pb2
    from google.protobuf.descriptor_pool import DescriptorPool
    from google.protobuf.message_factory import GetMessageClass

    fdp = descriptor_pb2.FileDescriptorProto()
    fdp.name = "lerobot_test_arm_state.proto"
    fdp.package = "lerobot_test"
    fdp.syntax = "proto3"
    msg = fdp.message_type.add()
    msg.name = "ArmState"
    field = msg.field.add()
    field.name = "position"
    field.number = 1
    field.type = descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT
    field.label = descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED

    pool = DescriptorPool()
    pool.Add(fdp)
    message_class = GetMessageClass(pool.FindMessageTypeByName("lerobot_test.ArmState"))
    fds = descriptor_pb2.FileDescriptorSet()
    fds.file.append(fdp)
    schema_data = fds.SerializeToString()

    key, topic, fps = "action.left_arm", "/left-arm-action", TABULAR_CODEC_FPS
    values = [[float(i), float(i) + 0.5, float(i) * 2, 1.0, 2.0, 3.0] for i in range(5)]
    path = tmp_path / "raw" / "ep_0.mcap"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        writer = Writer(f)
        writer.start()
        schema_id = writer.register_schema(
            name="lerobot_test.ArmState", encoding="protobuf", data=schema_data
        )
        channel_id = writer.register_channel(topic=topic, message_encoding="protobuf", schema_id=schema_id)
        for i, position in enumerate(values):
            t_ns = round(i / fps * 1e9) + 1_000_000_000
            data = message_class(position=position).SerializeToString()
            writer.add_message(channel_id=channel_id, log_time=t_ns, data=data, publish_time=t_ns)
        writer.finish()

    dst_root = tmp_path / "mcap"
    ingest_mcap_episodes(
        mcap_paths=[path],
        channels=[
            ChannelSpec(
                key=key,
                topic=topic,
                kind="tabular",
                dtype="float32",
                shape=(6,),
                codec="protobuf",
                field_paths=["position"],
            )
        ],
        dst_root=dst_root,
        fps=fps,
        tasks="repeated field test",
    )
    ds = LeRobotDataset("tabular-codec-repeated/mcap", root=dst_root)
    start = int(ds.meta.episodes[0]["dataset_from_index"])
    for local_idx, expected in enumerate(values):
        item = ds[start + local_idx]
        np.testing.assert_allclose(item[key].numpy(), np.array(expected, dtype=np.float32))


def test_tabular_codec_requires_field_paths():
    with pytest.raises(ValueError, match="field_paths"):
        ChannelSpec(
            key=TABULAR_CODEC_KEY,
            topic=TABULAR_CODEC_TOPIC,
            kind="tabular",
            dtype="float32",
            shape=(3,),
            codec="protobuf",
        )


def test_field_paths_rejected_for_video_channel():
    with pytest.raises(ValueError, match="field_paths"):
        ChannelSpec(key=GOP_VIDEO_KEY, topic=GOP_TOPIC, kind="video", codec="h264", field_paths=["x"])


def test_default_gop_frame_cache_bytes_sums_served_episodes():
    """The computed default must equal the SUM of every served episode's total
    decoded-frame bytes across every GOP key, times the documented margin -- not just
    the largest single episode. A batch_size greater than 1 can need frames from
    several episodes live within one get_items() call (confirmed empirically: see the
    function's docstring), so only the sum actually guarantees no inter-episode
    eviction; sizing for one episode alone was confirmed to still thrash."""
    # 2 keys (cameras), 2 episodes.
    log_time_ns = {
        "cam_a": [np.zeros(10, dtype=np.int64), np.zeros(20, dtype=np.int64)],
        "cam_b": [np.zeros(15, dtype=np.int64), np.zeros(5, dtype=np.int64)],
    }
    frame_bytes = {"cam_a": 100, "cam_b": 1000}
    # episode 0: 10*100 + 15*1000 = 16000; episode 1: 20*100 + 5*1000 = 7000; sum=23000
    result = _default_gop_frame_cache_bytes(log_time_ns, frame_bytes, episode_indices=[0, 1])
    assert result == int(23000 * _GOP_FRAME_CACHE_MARGIN)

    # A caller-restricted episode subset (e.g. LeRobotDataset(episodes=[1])) must only
    # size against episode 1, not the whole dataset's sum.
    restricted = _default_gop_frame_cache_bytes(log_time_ns, frame_bytes, episode_indices=[1])
    assert restricted == int(7000 * _GOP_FRAME_CACHE_MARGIN)

    # No GOP-encoded keys at all -> nothing to size for.
    assert _default_gop_frame_cache_bytes({}, {}, episode_indices=[0, 1]) == 0


def test_default_gop_frame_cache_bytes_respects_ceiling():
    """A dataset whose served episodes' combined working set exceeds the safety
    ceiling must be capped there, not grow unbounded -- a single-worker budget
    unrelated to how many episodes a dataset happens to have."""
    # One huge episode, comfortably over the ceiling on its own.
    huge_n_frames = (_GOP_FRAME_CACHE_CEILING_BYTES // 100) * 10
    log_time_ns = {"cam_a": [np.zeros(huge_n_frames, dtype=np.int64)]}
    frame_bytes = {"cam_a": 100}
    result = _default_gop_frame_cache_bytes(log_time_ns, frame_bytes, episode_indices=[0])
    assert result == _GOP_FRAME_CACHE_CEILING_BYTES


# ── Leading parameter-set-only packets (real encoders routinely emit these) ───────────
#
# Real streams (e.g. Labelbox/robotics-datasets' HEVC channels) commonly front-load one
# or more VPS/SPS/PPS-only packets before any picture data: decode correctly produces
# zero frames for those, not an error. build_gop_time_and_keyframe_index must drop such
# messages from its index instead of counting them against "must start with a keyframe".
#
# The two isolated tests below script demux_keyframe_by_position directly -- the seam
# build_gop_time_and_keyframe_index uses to build its index without a pixel decode --
# to pin down this exact index-building logic deterministically. decode_has_bframes_and_shape
# is scripted too, since it would otherwise try to really decode these tests'
# placeholder (non-decodable) message bytes. The end-to-end test uses genuinely valid
# Annex-B parameter-set bytes (SPS/PPS sliced off a real encoded keyframe, no slice
# data) with no mocking at all, since a real container decode (confirmed empirically)
# tolerates a standalone parameter-set packet correctly as long as it's well-formed --
# unlike a bare one-packet-at-a-time CodecContext.decode(), which can raise even on
# genuinely valid input (see mux_and_decode_by_position's docstring).


def _write_scripted_messages(path: Path, topic: str, n_messages: int) -> None:
    """Raw message bytes are irrelevant here -- demux_keyframe_by_position and
    decode_has_bframes_and_shape are mocked out entirely -- so each message is a single
    placeholder byte, just enough for mcap to store it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        writer = Writer(f)
        writer.start()
        channel_id = writer.register_channel(topic=topic, message_encoding="h264", schema_id=0)
        for i in range(n_messages):
            t_ns = i * 1_000_000 + 1_000_000_000
            writer.add_message(channel_id=channel_id, log_time=t_ns, data=bytes([i]), publish_time=t_ns)
        writer.finish()


def test_build_gop_index_tolerates_leading_parameter_set_only_messages(tmp_path):
    """Messages that decode to zero frames (parameter-set-only packets) must be
    dropped from the index, not treated as a violation of the keyframe-first
    invariant -- the exact pattern a real Labelbox/robotics-datasets HEVC channel
    produces: messages 0-2 decode to nothing, message 3 is the first real keyframe."""
    path = tmp_path / "leading_params.mcap"
    topic = "/cam/scripted"
    _write_scripted_messages(path, topic, n_messages=6)

    # Positions 0-2 are absent entirely (zero-output messages); 3, 4, 5 decoded.
    scripted = {3: True, 4: False, 5: False}
    with (
        patch("lerobot.datasets.mcap_utils.demux_keyframe_by_position", return_value=scripted),
        patch(
            "lerobot.datasets.mcap_utils.decode_has_bframes_and_shape",
            return_value=(False, (3, 48, 48)),
        ),
    ):
        times, kf_positions, has_bframes, _shape = build_gop_time_and_keyframe_index(path, topic, "h264")

    # The three zero-output messages (indices 0-2) never make it into the index at all.
    assert times.tolist() == [1_003_000_000, 1_004_000_000, 1_005_000_000]
    assert kf_positions.tolist() == [0]
    assert has_bframes is False


def test_build_gop_index_rejects_real_open_gop(tmp_path):
    """A genuine non-keyframe frame appearing before any keyframe -- not merely a
    zero-output parameter-set message -- must still be rejected."""
    path = tmp_path / "open_gop.mcap"
    topic = "/cam/scripted"
    _write_scripted_messages(path, topic, n_messages=3)

    scripted = {1: False, 2: True}  # position 0 absent (zero-output)
    with (
        patch("lerobot.datasets.mcap_utils.demux_keyframe_by_position", return_value=scripted),
        pytest.raises(ValueError, match="must start with a keyframe"),
    ):
        build_gop_time_and_keyframe_index(path, topic, "h264")


def _sps_pps_only(keyframe_packet: bytes) -> bytes:
    """Slice the Annex-B SPS/PPS/SEI prefix off a real encoded keyframe packet, dropping
    the IDR slice NAL -- a genuine, valid parameter-set-only packet with no picture data,
    the same shape a real encoder emits once up front rather than repeating per GOP."""
    starts = [i for i in range(len(keyframe_packet) - 3) if keyframe_packet[i : i + 3] == b"\x00\x00\x01"]
    idr_start = next(s for s in starts if keyframe_packet[s + 3] & 0x1F == 5)
    return keyframe_packet[:idr_start]


def test_ingest_gop_video_with_leading_parameter_set_only_messages(tmp_path):
    """End-to-end: ingesting a channel whose first message is a real, standalone
    parameter-set-only packet must succeed, and the resulting dataset must read
    correctly -- not just the lower-level index builder in isolation.

    A real container's own Annex-B parser (confirmed empirically) merges a
    parameter-set-only packet with whatever NEXT packet supplies its first slice NAL,
    rather than keeping them as separate decode positions -- so the merged picture gets
    attributed to the EARLIER (leading) message's position, not the LATER message that
    actually supplied it. Naively using that position's own timestamp desyncs every
    later grid index by one slot (confirmed empirically -- indices past the merge
    decoded the wrong frame entirely, not just with a timing wobble); the fix in
    build_gop_time_and_keyframe_index attributes the merged frame to the LAST message in
    the consumed run instead, which is exactly this test's regression check.
    """
    packets, frames = _encode_gop_h264(16, GOP_FPS, GOP_SIZE, seed=0)
    all_packets = [_sps_pps_only(packets[0])] + packets
    path = tmp_path / "raw_leading" / "ep_0.mcap"
    _write_raw_gop_mcap(path, all_packets, GOP_FPS)

    dst_root = tmp_path / "ingested_leading"
    ingest_mcap_episodes(
        mcap_paths=[path],
        channels=[ChannelSpec(key=GOP_VIDEO_KEY, topic=GOP_TOPIC, kind="video", codec="h264")],
        dst_root=dst_root,
        fps=GOP_FPS,
        robot_type="gop-bench",
        tasks="encode test",
    )

    ds = LeRobotDataset("gop/mcap", root=dst_root, return_uint8=True)
    assert len(ds) == 16
    for local_idx in range(16):
        actual = ds[local_idx][GOP_VIDEO_KEY].numpy()
        expected = np.transpose(frames[local_idx], (2, 0, 1))
        np.testing.assert_array_equal(actual, expected)


# ── B-frame GOP streams ──────────────────────────────────────────────────────────────
#
# ingest_mcap_episodes rejects B-frame streams (test_ingest_rejects_bframe_video). The
# B-frame encoder fixture is also used by
# test_mux_and_decode_by_position_survives_dts_loss_at_flush_tail, which needs real
# reordered frames to exercise the pts/dts-recovery edge case.

BFRAME_FPS = 20
BFRAME_GOP_SIZE = 12
BFRAME_FRAME_SIZE = 48
BFRAME_N_FRAMES = 48  # 4 GOPs -- enough to exercise scattered access across GOP boundaries
BFRAME_VIDEO_KEY = "observation.images.cam"
BFRAME_TOPIC = "/cam/bframe"


def _encode_gop_h264_bframes(
    n_frames: int, fps: int, gop_size: int, seed: int
) -> tuple[list[bytes], list[np.ndarray]]:
    """Encode a synthetic clip as H.264 WITH B-frames (confirmed via pict_type below),
    using the same bare, container-less ``av.CodecContext.create(..., "w")`` encoder as
    ``_encode_gop_h264`` -- each keyframe packet carries its own inline SPS/PPS (unlike
    the high-level ``container.add_stream()``/mp4-muxing API, which was observed, while
    building this fixture, to push parameter sets into the stream's ``extradata``
    instead and strip them from the bitstream -- not wrong, just a different real-world
    shape than this fixture targets, and not what this fixture needs).

    Returns the raw per-access-unit packet bytes (one per message, in encode/arrival
    order -- decode order, not presentation order, since B-frames reorder) and the
    ground-truth frames (one per message, in that SAME arrival-order indexing, H, W, C
    uint8) a correct decoder actually produces for them. Ground truth is built with the
    identical mux-then-recover-by-pts technique ``_decode_gop_window_muxed`` uses at read
    time (see its docstring) -- but decoding the WHOLE clip in one pass, with no early
    exit once some requested range is covered. That distinction matters: a tail-of-stream
    B-frame reorder can place an early-index frame's decode output AFTER a later-index
    one even within the final GOP (observed empirically), so stopping early -- as
    `video_utils.decode_video_frames_pyav`'s seek-forward-and-break strategy does, and
    which was tried here first -- can go to the wrong GOP's last-keyframe on a short,
    hand-built test file and/or exit before a late frame actually arrives. Decoding the
    whole clip to exhaustion sidesteps both: it is still an INDEPENDENT check of the
    reader's output, since the reader never decodes a whole episode in one un-windowed
    pass -- its own correctness rests on how it splits, merges and bounds per-GOP windows
    (_decode_gop_episode), which this ground truth does not replicate.
    """
    enc_ctx = av.CodecContext.create("h264", "w")
    enc_ctx.width = BFRAME_FRAME_SIZE
    enc_ctx.height = BFRAME_FRAME_SIZE
    enc_ctx.pix_fmt = "yuv420p"
    enc_ctx.gop_size = gop_size
    enc_ctx.time_base = Fraction(1, fps)
    enc_ctx.options = {
        "bf": "3",
        "x264-params": f"scenecut=0:keyint={gop_size}:min-keyint={gop_size}:bframes=3:b-adapt=0",
    }

    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, size=(BFRAME_FRAME_SIZE, BFRAME_FRAME_SIZE, 3), dtype=np.uint8)
    packets: list[bytes] = []
    for i in range(n_frames):
        source = np.roll(base, (i * 3) % BFRAME_FRAME_SIZE, axis=1)
        frame = av.VideoFrame.from_ndarray(source, format="rgb24").reformat(format="yuv420p")
        frame.pts = i
        for packet in enc_ctx.encode(frame):
            packets.append(bytes(packet))
    for packet in enc_ctx.encode(None):
        packets.append(bytes(packet))
    assert len(packets) == n_frames

    buf = io.BytesIO()
    gt_container = av.open(buf, mode="w", format="mpegts")
    gt_stream = gt_container.add_stream("h264")
    for i, data in enumerate(packets):
        packet = av.Packet(data)
        packet.pts = i
        packet.dts = i
        packet.time_base = Fraction(1, 1)
        packet.stream = gt_stream
        gt_container.mux(packet)
    gt_container.close()

    buf.seek(0)
    frames: list[np.ndarray | None] = [None] * n_frames
    has_bframes = False
    with av.open(buf) as in_container:
        for frame in in_container.decode(in_container.streams.video[0]):
            frames[round(frame.pts * frame.time_base)] = frame.to_ndarray(format="rgb24")
            if frame.pict_type == av.video.frame.PictureType.B:
                has_bframes = True
    assert has_bframes, "test fixture must actually contain B-frames"
    assert all(f is not None for f in frames), "ground truth must cover every encoded frame"
    return packets, frames  # type: ignore[return-value]


def _write_raw_bframe_mcap(path: Path, packets: list[bytes], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        writer = Writer(f)
        writer.start()
        channel_id = writer.register_channel(topic=BFRAME_TOPIC, message_encoding="h264", schema_id=0)
        for i, data in enumerate(packets):
            t_ns = round(i / fps * 1e9) + 1_000_000_000
            writer.add_message(channel_id=channel_id, log_time=t_ns, data=data, publish_time=t_ns)
        writer.finish()


def test_ingest_rejects_bframe_video(tmp_path):
    """Ingest-time policy: B-frame GOPs are rejected outright rather than supported --
    a B-frame GOP can force decoding an entire episode's worth of video to serve a
    single frame (the pathological case found on real Labelbox data), so a dataset is
    never allowed to carry one in the first place. Replaces the previous
    successful-ingest-and-read tests for this fixture now that the behavior they
    checked is no longer reachable through the public ingest path."""
    packets, _frames = _encode_gop_h264_bframes(BFRAME_N_FRAMES, BFRAME_FPS, BFRAME_GOP_SIZE, seed=0)
    raw_path = tmp_path / "raw_bframe" / "ep_0.mcap"
    _write_raw_bframe_mcap(raw_path, packets, BFRAME_FPS)

    with pytest.raises(ValueError, match="B-frames"):
        ingest_mcap_episodes(
            mcap_paths=[raw_path],
            channels=[ChannelSpec(key=BFRAME_VIDEO_KEY, topic=BFRAME_TOPIC, kind="video", codec="h264")],
            dst_root=tmp_path / "ingested_bframe",
            fps=BFRAME_FPS,
            robot_type="bframe-bench",
            tasks="encode test",
        )


# ── One picture per message ──────────────────────────────────────────────────────────
#
# The reader maps each message position to one frame, so ingest rejects a message
# holding several pictures or the rest of a picture begun in an earlier message, like
# it rejects B-frames. Messages with parameter sets only stay allowed (see the
# leading-parameter-set tests above).


def _ingest_gop_messages(tmp_path: Path, messages: list[bytes], name: str) -> None:
    raw_path = tmp_path / f"raw_{name}" / "ep_0.mcap"
    _write_raw_gop_mcap(raw_path, messages, GOP_FPS)
    ingest_mcap_episodes(
        mcap_paths=[raw_path],
        channels=[ChannelSpec(key=GOP_VIDEO_KEY, topic=GOP_TOPIC, kind="video", codec="h264")],
        dst_root=tmp_path / f"ingested_{name}",
        fps=GOP_FPS,
        robot_type="gop-bench",
        tasks="encode test",
    )


def _encode_two_slice_h264(n_frames: int) -> list[bytes]:
    """Like :func:`_encode_gop_h264`, but every picture is coded as two slices."""
    enc_ctx = av.CodecContext.create("h264", "w")
    enc_ctx.width = GOP_FRAME_SIZE
    enc_ctx.height = GOP_FRAME_SIZE
    enc_ctx.pix_fmt = "yuv420p"
    enc_ctx.time_base = Fraction(1, GOP_FPS)
    enc_ctx.options = {"bf": "0", "x264-params": f"slices=2:scenecut=0:keyint={GOP_SIZE}"}
    base = np.random.default_rng(0).integers(0, 255, size=(GOP_FRAME_SIZE, GOP_FRAME_SIZE, 3), dtype=np.uint8)
    packets: list[bytes] = []
    for i in range(n_frames):
        frame = av.VideoFrame.from_ndarray(np.roll(base, i * 3, axis=1), format="rgb24").reformat(
            format="yuv420p"
        )
        frame.pts = i
        packets += [bytes(p) for p in enc_ctx.encode(frame)]
    packets += [bytes(p) for p in enc_ctx.encode(None)]
    return packets


def _slice_starts(packet: bytes) -> list[int]:
    """Byte offsets of the start codes of the H.264 slice NAL units (types 1 and 5)."""
    starts = []
    for i in range(len(packet) - 3):
        if packet[i : i + 3] == b"\x00\x00\x01" and packet[i + 3] & 0x1F in (1, 5):
            starts.append(i - 1 if i > 0 and packet[i - 1] == 0 else i)
    return starts


def test_count_annexb_pictures():
    packets, _frames = _encode_gop_h264(16, GOP_FPS, GOP_SIZE, seed=0)
    assert all(count_annexb_pictures(p, "h264") == (1, False) for p in packets)
    assert count_annexb_pictures(_sps_pps_only(packets[0]), "h264") == (0, False)
    assert count_annexb_pictures(packets[1] + packets[2], "h264") == (2, False)

    two_slices = _encode_two_slice_h264(4)[1]
    assert count_annexb_pictures(two_slices, "h264") == (1, False)
    second_slice = two_slices[_slice_starts(two_slices)[1] :]
    assert count_annexb_pictures(second_slice, "h264") == (0, True)

    # HEVC: 2-byte NAL header, first_slice_segment_in_pic_flag is the first payload bit.
    vps, trail_first, trail_rest = (
        b"\x00\x00\x01\x40\x01\x0c",
        b"\x00\x00\x01\x02\x01\x80",
        b"\x00\x00\x01\x02\x01\x00",
    )
    assert count_annexb_pictures(vps + trail_first + trail_rest, "hevc") == (1, False)
    assert count_annexb_pictures(trail_rest, "hevc") == (0, True)
    assert count_annexb_pictures(trail_first + trail_first, "hevc") == (2, False)


def test_ingest_rejects_message_with_two_pictures(tmp_path):
    packets, _frames = _encode_gop_h264(16, GOP_FPS, GOP_SIZE, seed=0)
    messages = packets[:3] + [packets[3] + packets[4]] + packets[5:]
    with pytest.raises(ValueError, match="message 3 holds 2 pictures"):
        _ingest_gop_messages(tmp_path, messages, "two_pictures")


def test_ingest_rejects_picture_split_across_messages(tmp_path):
    packets = _encode_two_slice_h264(16)
    split = _slice_starts(packets[3])[1]
    messages = packets[:3] + [packets[3][:split], packets[3][split:]] + packets[4:]
    with pytest.raises(ValueError, match="message 4 continues a picture"):
        _ingest_gop_messages(tmp_path, messages, "split_picture")


def test_ingest_accepts_multi_slice_pictures(tmp_path):
    """Several slices of one picture in one message is still one picture."""
    _ingest_gop_messages(tmp_path, _encode_two_slice_h264(16), "multi_slice")
    ds = LeRobotDataset("gop/mcap", root=tmp_path / "ingested_multi_slice", return_uint8=True)
    assert len(ds) == 16


# ── Direct-packet decoding (pyav read path) ──────────────────────────────────────────


def test_iter_decode_packets_matches_muxed_decode():
    packets, frames = _encode_gop_h264(24, GOP_FPS, GOP_SIZE, seed=0)
    direct = dict(iter_decode_packets_by_position(packets, "h264"))
    muxed = mux_and_decode_by_position(packets, "h264")
    assert sorted(direct) == sorted(muxed) == list(range(24))
    for position in range(24):
        np.testing.assert_array_equal(direct[position].to_ndarray(format="rgb24"), frames[position])
        np.testing.assert_array_equal(
            direct[position].to_ndarray(format="rgb24"), muxed[position].to_ndarray(format="rgb24")
        )


def test_iter_decode_packets_merges_picture_less_messages_forward():
    """A parameter-set-only message is decoded with the next message, and the frame is
    attributed to the message holding the picture (as the ingest index records it); a
    trailing picture-less message is dropped."""
    packets, frames = _encode_gop_h264(16, GOP_FPS, GOP_SIZE, seed=0)
    params = _sps_pps_only(packets[GOP_SIZE])
    messages = [_sps_pps_only(packets[0]), *packets[:GOP_SIZE], params, *packets[GOP_SIZE:], params]
    decoded = dict(iter_decode_packets_by_position(messages, "h264"))
    expected_positions = [*range(1, GOP_SIZE + 1), *range(GOP_SIZE + 2, 16 + 2)]
    assert sorted(decoded) == expected_positions
    for frame_idx, position in enumerate(expected_positions):
        np.testing.assert_array_equal(decoded[position].to_ndarray(format="rgb24"), frames[frame_idx])


def test_ingest_gop_video_with_mid_stream_parameter_set_only_message(tmp_path):
    """End-to-end: a parameter-set-only message sent before a later keyframe must not
    shift any frame, whichever windows the reads fall in."""
    n = 3 * GOP_SIZE
    packets, frames = _encode_gop_h264(n, GOP_FPS, GOP_SIZE, seed=0)
    raw_path = tmp_path / "raw_mid_params" / "ep_0.mcap"
    raw_path.parent.mkdir(parents=True)
    with open(raw_path, "wb") as f:
        writer = Writer(f)
        writer.start()
        channel_id = writer.register_channel(topic=GOP_TOPIC, message_encoding="h264", schema_id=0)
        for i, data in enumerate(packets):
            t_ns = round(i / GOP_FPS * 1e9) + 1_000_000_000
            if i == GOP_SIZE:  # parameter sets sent on their own, 1 ms before the keyframe
                params = _sps_pps_only(data)
                writer.add_message(
                    channel_id=channel_id, log_time=t_ns - 1_000_000, data=params, publish_time=t_ns
                )
            writer.add_message(channel_id=channel_id, log_time=t_ns, data=data, publish_time=t_ns)
        writer.finish()
    ingest_mcap_episodes(
        mcap_paths=[raw_path],
        channels=[ChannelSpec(key=GOP_VIDEO_KEY, topic=GOP_TOPIC, kind="video", codec="h264")],
        dst_root=tmp_path / "ingested_mid_params",
        fps=GOP_FPS,
        robot_type="gop-bench",
        tasks="encode test",
    )
    ds = LeRobotDataset("gop/mcap", root=tmp_path / "ingested_mid_params", return_uint8=True)
    assert len(ds) == n
    for local_idx in [GOP_SIZE + 3, 0, n - 1, GOP_SIZE, GOP_SIZE - 1, *range(n)]:
        actual = ds[local_idx][GOP_VIDEO_KEY].numpy()
        np.testing.assert_array_equal(actual, np.transpose(frames[local_idx], (2, 0, 1)))


def test_frame_to_chw_matches_rgb24_exactly():
    """Served frames keep ``to_ndarray(format="rgb24")``'s exact values (a direct
    yuv420p -> gbrp conversion would differ), as contiguous channel-first arrays."""
    from lerobot.datasets.mcap_backend import _frame_to_chw

    packets, _frames = _encode_gop_h264(4, GOP_FPS, GOP_SIZE, seed=0)
    for _position, frame in iter_decode_packets_by_position(packets, "h264"):
        expected = np.transpose(frame.to_ndarray(format="rgb24"), (2, 0, 1))
        uint8 = _frame_to_chw(frame, np.uint8)
        float32 = _frame_to_chw(frame, np.float32)
        assert uint8.dtype == np.uint8 and uint8.flags.c_contiguous
        assert float32.dtype == np.float32 and float32.flags.c_contiguous
        np.testing.assert_array_equal(uint8, expected)
        np.testing.assert_array_equal(float32, expected.astype(np.float32) / np.float32(255))


def test_batch_items_sharing_a_frame_do_not_alias(gop_ingest_root):
    """A single-frame item takes the decoded array without a copy, but two items of one
    batch landing on the same frame must still get separate tensors."""
    root, _ground_truth = gop_ingest_root
    ds = LeRobotDataset("gop/mcap", root=root, return_uint8=True)
    first, second = ds.__getitems__([5, 5])
    a, b = first[GOP_VIDEO_KEY], second[GOP_VIDEO_KEY]
    assert torch.equal(a, b) and a.is_contiguous() and b.is_contiguous()
    assert a.data_ptr() != b.data_ptr()


# ── Protobuf-wrapped video (foxglove.CompressedVideo) ────────────────────────────────


def _build_compressed_video_message_class():
    """``foxglove.CompressedVideo`` (timestamp, frame_id, data, format) built from a
    FileDescriptorProto, plus the FileDescriptorSet bytes mcap stores as its schema."""
    pytest.importorskip("mcap_protobuf")
    from google.protobuf import descriptor_pb2
    from google.protobuf.descriptor_pool import DescriptorPool
    from google.protobuf.message_factory import GetMessageClass

    fdp = descriptor_pb2.FileDescriptorProto(
        name="foxglove/CompressedVideo.proto", package="foxglove", syntax="proto3"
    )
    msg = fdp.message_type.add(name="CompressedVideo")
    field_type = descriptor_pb2.FieldDescriptorProto
    for number, name, ftype in [
        (1, "seq", field_type.TYPE_UINT64),
        (2, "frame_id", field_type.TYPE_STRING),
        (3, "data", field_type.TYPE_BYTES),
        (4, "format", field_type.TYPE_STRING),
    ]:
        msg.field.add(name=name, number=number, type=ftype, label=field_type.LABEL_OPTIONAL)
    pool = DescriptorPool()
    pool.Add(fdp)
    fds = descriptor_pb2.FileDescriptorSet()
    fds.file.append(fdp)
    return GetMessageClass(pool.FindMessageTypeByName("foxglove.CompressedVideo")), fds.SerializeToString()


def _write_wrapped_gop_mcap(
    path: Path, packets: list[bytes], frame_id: str, encoding: str = "protobuf"
) -> None:
    message_class, schema_data = _build_compressed_video_message_class()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        writer = Writer(f)
        writer.start()
        schema_id = writer.register_schema(
            name="foxglove.CompressedVideo", encoding=encoding, data=schema_data
        )
        channel_id = writer.register_channel(topic=GOP_TOPIC, message_encoding=encoding, schema_id=schema_id)
        for i, data in enumerate(packets):
            t_ns = round(i / GOP_FPS * 1e9) + 1_000_000_000
            wrapped = message_class(seq=i, frame_id=frame_id, data=data, format="h264").SerializeToString()
            writer.add_message(channel_id=channel_id, log_time=t_ns, data=wrapped, publish_time=t_ns)
        writer.finish()


def test_decoder_thread_count_shares_cpus_among_concurrent_decoders(monkeypatch):
    import lerobot.datasets.mcap_backend as mb

    monkeypatch.setattr(mb, "_available_cpus", lambda: 32)
    cases = [(1, 1, 16), (8, 1, 4), (8, 2, 2), (32, 1, 1), (64, 1, 1), (3, 1, 10)]
    for workers, concurrent, expected in cases:  # (DataLoader workers, windows per worker, threads)
        monkeypatch.setattr(mb, "_dataloader_num_workers", lambda workers=workers: workers)
        assert mb._decoder_thread_count(concurrent) == expected


def test_protobuf_bytes_field():
    message_class, schema_data = _build_compressed_video_message_class()
    assert protobuf_bytes_field_number("foxglove.CompressedVideo", schema_data) == 3
    payload = b"\x00\x00\x00\x01\x65" + bytes(range(200))
    wrapped = message_class(seq=300, frame_id="cam", data=payload, format="h264").SerializeToString()
    assert protobuf_bytes_field(wrapped, 3) == payload
    with pytest.raises(ValueError, match="no protobuf field 5"):
        protobuf_bytes_field(wrapped, 5)
    with pytest.raises(ValueError, match="no bytes field"):
        protobuf_bytes_field_number("foxglove.CompressedVideo", schema_data, field_name="format")


def test_ingest_and_read_protobuf_wrapped_gop_video(tmp_path):
    """Only the ``data`` field reaches the decoder, at ingest and at read time: the
    wrapper's frame_id here holds an IDR slice start code, which would otherwise count
    as a second picture in every message."""
    packets, frames = _encode_gop_h264(16, GOP_FPS, GOP_SIZE, seed=0)
    raw_path = tmp_path / "raw_wrapped" / "ep_0.mcap"
    _write_wrapped_gop_mcap(raw_path, packets, frame_id="cam\x00\x00\x01\x65\x88")
    dst = tmp_path / "ingested_wrapped"
    ingest_mcap_episodes(
        mcap_paths=[raw_path],
        channels=[ChannelSpec(key=GOP_VIDEO_KEY, topic=GOP_TOPIC, kind="video", codec="h264")],
        dst_root=dst,
        fps=GOP_FPS,
        robot_type="gop-bench",
        tasks="encode test",
    )
    ds = LeRobotDataset("gop/mcap", root=dst, return_uint8=True)
    assert ds.meta.features[GOP_VIDEO_KEY]["payload_field"] == 3
    for local_idx in [5, 0, 15, *range(16)]:
        np.testing.assert_array_equal(
            ds[local_idx][GOP_VIDEO_KEY].numpy(), np.transpose(frames[local_idx], (2, 0, 1))
        )


def test_ingest_rejects_video_with_unsupported_message_encoding(tmp_path):
    packets, _frames = _encode_gop_h264(8, GOP_FPS, GOP_SIZE, seed=0)
    raw_path = tmp_path / "raw_json" / "ep_0.mcap"
    _write_wrapped_gop_mcap(raw_path, packets, frame_id="cam", encoding="jsonschema")
    with pytest.raises(ValueError, match="encoding 'jsonschema'"):
        ingest_mcap_episodes(
            mcap_paths=[raw_path],
            channels=[ChannelSpec(key=GOP_VIDEO_KEY, topic=GOP_TOPIC, kind="video", codec="h264")],
            dst_root=tmp_path / "ingested_json",
            fps=GOP_FPS,
            robot_type="gop-bench",
            tasks="encode test",
        )


# ── pts/dts identity recovery robustness ──────────────────────────────────────────────
#
# Real streams from a single recording can disagree on which of pts/dts survives the
# mux/demux round trip intact: confirmed on two independent, reproducible failure modes
# -- (a) frames flushed at the very end of a stream (no new packet feeds them) reliably
# lose dts while keeping pts (real bytes, below); (b) a real multi-camera recording
# (Labelbox/robotics-datasets) was found where most non-keyframe frames of two of four
# camera streams lost pts specifically while keeping dts, for a structural reason in
# those streams' own encoding that further investigation didn't pin down. Since neither
# field is universally reliable, mux_and_decode_by_position uses whichever one survives
# per frame rather than assuming either always does.


def test_mux_and_decode_by_position_survives_dts_loss_at_flush_tail():
    """Real, reproducible failure mode: a B-frame stream's flush-tail frames lose dts
    (confirmed empirically -- no new packet is fed for them, so they have no decode
    time to report) while keeping pts. Every position must still be recovered."""
    packets, _frames = _encode_gop_h264_bframes(48, 30, 12, seed=0)
    frames_by_position = mux_and_decode_by_position(packets, "h264")
    assert sorted(frames_by_position.keys()) == list(range(48))
    # Confirm this genuinely exercises the degenerate case, not vacuously.
    assert any(f.dts is None for f in frames_by_position.values())


class _TimestampFrame:
    """Minimal duck-typed stand-in for a decoded av.VideoFrame -- _recover_frames_by_position
    only ever looks at .pts/.dts/.time_base, so a real mux/demux round trip isn't needed
    to test its identity-recovery logic directly."""

    def __init__(self, pts: int | None, dts: int | None, time_base: Fraction) -> None:
        self.pts = pts
        self.dts = dts
        self.time_base = time_base


def test_recover_frames_by_position_pts_fallback_to_dts():
    """A frame with pts=None but a valid dts must still be recovered -- the exact
    pattern the real Labelbox streams hit (most non-keyframe frames there lose pts but
    keep dts)."""
    tb = Fraction(1, 1)
    scripted = [
        _TimestampFrame(pts=0, dts=0, time_base=tb),
        _TimestampFrame(pts=None, dts=1, time_base=tb),
        _TimestampFrame(pts=2, dts=2, time_base=tb),
    ]
    frames_by_position = _recover_frames_by_position(scripted, "h264", n_messages=3)
    assert sorted(frames_by_position.keys()) == [0, 1, 2]


def test_recover_frames_by_position_raises_when_both_timestamps_missing():
    """A frame with neither pts nor dts must raise clearly -- not silently associate
    with the wrong message, and not crash with a raw TypeError."""
    tb = Fraction(1, 1)
    scripted = [
        _TimestampFrame(pts=0, dts=0, time_base=tb),
        _TimestampFrame(pts=None, dts=None, time_base=tb),
    ]
    with pytest.raises(ValueError, match="lost both its pts and dts"):
        _recover_frames_by_position(scripted, "h264", n_messages=2)


def test_recover_frames_by_position_raises_on_duplicate_position():
    """Two frames recovering the SAME position must raise clearly rather than let one
    silently overwrite the other in the result dict."""
    tb = Fraction(1, 1)
    scripted = [
        _TimestampFrame(pts=0, dts=0, time_base=tb),
        _TimestampFrame(pts=0, dts=1, time_base=tb),
    ]
    with pytest.raises(ValueError, match="both recovered position"):
        _recover_frames_by_position(scripted, "h264", n_messages=2)


# ── Oversized SEI bundled with picture data (real Labelbox wrist cameras) ─────────────
#
# A real recording was found where every message of two (of four) camera streams was
# ~1MB, almost entirely a NAL type 39 (HEVC PREFIX_SEI_NUT) bundled alongside the actual
# picture NAL -- versus hundreds of bytes to ~34KB for a comparable stream without this.
# SEI carries no information that affects decoded picture content by spec, so
# mux_and_decode_by_position strips it (_strip_sei_nal_units) before muxing. These tests
# can't reproduce the exact real-world mux/demux misbehavior synthetically (confirmed:
# injecting an oversized SEI NAL of various sizes into synthetic H.264/HEVC streams,
# including the very first keyframe message, at both small and 144-message/~1MB-per-
# message scale, never actually lost pts/dts in this environment) -- but the fix is
# correct independent of that (SEI remove-ability is a spec guarantee, not an empirical
# one), so these verify what's actually checkable: the stripped bytes are byte-identical
# to never having carried the SEI, decoded content is unaffected, and the full ingest
# pipeline doesn't regress when every message (including the first) carries one.


def _make_sei_nal(codec: str, nal_type: int, size: int) -> bytes:
    """A structurally-valid (not semantically meaningful) oversized Annex-B SEI NAL --
    payload bytes avoid 0x00 0x00 sequences so they can never be mistaken for a start
    code by a real NAL splitter."""
    start_code = b"\x00\x00\x00\x01"
    header = bytes([(nal_type << 1) & 0xFE, 0x01]) if codec == "hevc" else bytes([nal_type & 0x1F])
    return start_code + header + bytes([0xFF]) * size


def _inject_sei(data: bytes, sei: bytes) -> bytes:
    return sei + data


def test_strip_sei_nal_units_h264():
    sei = _make_sei_nal("h264", 6, 1_000_000)
    packet = b"\x00\x00\x00\x01\x67SPS_BYTES\x00\x00\x00\x01\x68PPS_BYTES\x00\x00\x00\x01\x65IDR_SLICE"
    bloated = _inject_sei(packet, sei)
    assert len(bloated) > 1_000_000
    assert _strip_sei_nal_units(bloated, "h264") == packet


def test_strip_sei_nal_units_hevc_prefix_and_suffix():
    sei_prefix = _make_sei_nal("hevc", 39, 500_000)
    sei_suffix = _make_sei_nal("hevc", 40, 500_000)
    vps = b"\x00\x00\x00\x01\x40\x01VPS"
    idr = b"\x00\x00\x00\x01\x26\x01IDR_SLICE"
    bloated = sei_prefix + vps + idr + sei_suffix
    assert len(bloated) > 1_000_000
    assert _strip_sei_nal_units(bloated, "hevc") == vps + idr


def test_strip_sei_nal_units_sei_only_message_kept_unstripped():
    """A message that's genuinely SEI-only (no slice/parameter-set NAL) must be left
    as-is, not stripped down to an empty packet (muxing an empty packet reliably
    raises, confirmed empirically, and such a message never decodes to a frame either
    way, so stripping it would gain nothing)."""
    sei_only = _make_sei_nal("hevc", 39, 100)
    assert _strip_sei_nal_units(sei_only, "hevc") == sei_only


def test_strip_sei_nal_units_passthrough_for_unknown_codec():
    data = b"\x00\x00\x00\x01\x06some_sei_payload\x00\x00\x00\x01\x65slice"
    assert _strip_sei_nal_units(data, "av1") == data


def test_ingest_gop_video_with_oversized_sei_on_every_message(tmp_path):
    """End-to-end: every message (including the episode's first, the keyframe) carries
    an oversized SEI NAL bundled with its picture data -- the real-world shape found on
    Labelbox's wrist cameras. Ingest and scattered reads must still produce bit-exact
    correct content; stripping SEI must not touch decoded pixels."""
    packets, frames = _encode_gop_h264(16, GOP_FPS, GOP_SIZE, seed=0)
    sei = _make_sei_nal("h264", 6, 1_000_000)
    bloated_packets = [_inject_sei(p, sei) for p in packets]
    assert all(len(p) > 1_000_000 for p in bloated_packets)

    raw_path = tmp_path / "raw_sei" / "ep_0.mcap"
    _write_raw_gop_mcap(raw_path, bloated_packets, GOP_FPS)
    dst_root = tmp_path / "ingested_sei"
    ingest_mcap_episodes(
        mcap_paths=[raw_path],
        channels=[ChannelSpec(key=GOP_VIDEO_KEY, topic=GOP_TOPIC, kind="video", codec="h264")],
        dst_root=dst_root,
        fps=GOP_FPS,
        robot_type="sei-bench",
        tasks="encode test",
    )

    ds = LeRobotDataset("sei/mcap", root=dst_root, return_uint8=True)
    assert len(ds) == 16
    rng = np.random.default_rng(2)
    for local_idx in rng.permutation(16):
        local_idx = int(local_idx)
        actual = ds[local_idx][GOP_VIDEO_KEY].numpy()
        expected = np.transpose(frames[local_idx], (2, 0, 1))
        np.testing.assert_array_equal(actual, expected)


# --- McapRandomAccess: MessageIndex/offset-based fetch vs. iter_messages ---------------

RA_TOPICS = ["/a", "/b", "/cam"]


def _write_random_access_mcap(path: Path, compression, index_types, chunk_size: int = 2048) -> None:
    """Three interleaved channels at different rates and payload sizes, small chunks (so
    messages span many chunks), and one duplicated timestamp on "/a" (two distinct
    payloads at the same log_time) to pin down tie handling."""
    rng = np.random.default_rng(0)
    with open(path, "wb") as f:
        writer = Writer(f, chunk_size=chunk_size, compression=compression, index_types=index_types)
        writer.start()
        ids = {
            topic: writer.register_channel(topic=topic, message_encoding="raw", schema_id=0)
            for topic in RA_TOPICS
        }
        for i in range(200):
            t = 1_000_000_000 + i * 10_000_000
            writer.add_message(ids["/a"], log_time=t, data=b"a%d" % i, publish_time=t)
            if i == 50:
                writer.add_message(ids["/a"], log_time=t, data=b"a50-dup", publish_time=t)
            if i % 3 == 0:
                writer.add_message(ids["/b"], log_time=t + 1, data=b"b%d" % i, publish_time=t + 1)
            if i % 2 == 0:
                writer.add_message(ids["/cam"], log_time=t + 2, data=rng.bytes(300), publish_time=t + 2)
        writer.finish()


def _iter_messages_reference(path: Path, topics: list[str]) -> list[tuple[str, int, bytes]]:
    with open(path, "rb") as f:
        return [
            (channel.topic, message.log_time, message.data)
            for _s, channel, message in make_reader(f).iter_messages(topics=topics, log_time_order=True)
        ]


@pytest.mark.parametrize(
    "compression",
    [CompressionType.ZSTD, CompressionType.LZ4, CompressionType.NONE],
    ids=["zstd", "lz4", "none"],
)
@pytest.mark.parametrize("index_types", [IndexType.ALL, IndexType.NONE], ids=["indexed", "unindexed"])
def test_random_access_matches_iter_messages(tmp_path, compression, index_types):
    """Every McapRandomAccess entry point must return exactly what iter_messages would --
    via MessageIndex offsets when the file has them, via its iter_messages fallback when
    it doesn't -- for every chunk compression the mcap spec defines."""
    path = tmp_path / "ra.mcap"
    _write_random_access_mcap(path, compression, index_types)
    ref = _iter_messages_reference(path, RA_TOPICS)
    ref_by_topic = {topic: [(t, d) for tp, t, d in ref if tp == topic] for topic in RA_TOPICS}
    access = McapRandomAccess(chunk_cache_bytes=4096)  # small: exercise eviction too

    for topic in RA_TOPICS:
        times = access.log_times(path, topic)
        if index_types == IndexType.NONE:
            assert times is None
        else:
            np.testing.assert_array_equal(times, [t for t, _d in ref_by_topic[topic]])
        assert access.first_message(path, topic) == ref_by_topic[topic][0][1]

    # Range fetch, multi-topic, over windows that start/end mid-chunk and between messages.
    for lo, hi in [(0, 2**62), (1_200_000_000, 1_500_000_001), (1_500_000_001, 1_500_000_001)]:
        got = access.fetch_range(path, RA_TOPICS, lo, hi)
        for topic in RA_TOPICS:
            assert got[topic] == [(t, d) for t, d in ref_by_topic[topic] if lo <= t <= hi]

    # Point fetch, scattered, including a timestamp with no message and the duplicated
    # one (last in iter_messages order wins, like a dict filled from that scan).
    rng = np.random.default_rng(1)
    for _ in range(5):
        wanted = {
            topic: set(rng.choice([t for t, _d in ref_by_topic[topic]], size=7).tolist()) | {123}
            for topic in RA_TOPICS
        }
        wanted["/a"].add(1_000_000_000 + 50 * 10_000_000)
        got = access.fetch_at(path, wanted)
        for topic in RA_TOPICS:
            expected: dict[int, bytes] = {}
            for t, d in ref_by_topic[topic]:
                if t in wanted[topic]:
                    expected[t] = d
            assert got[topic] == expected
    assert got["/a"][1_000_000_000 + 50 * 10_000_000] == b"a50-dup"


def test_random_access_pickles_empty_and_reopens(tmp_path):
    """A pickled McapRandomAccess (as shipped to each DataLoader worker) must carry its
    limits but no open handles or cached data, and work normally afterward."""
    path = tmp_path / "ra.mcap"
    _write_random_access_mcap(path, CompressionType.ZSTD, IndexType.ALL)
    access = McapRandomAccess(max_open_files=3, max_indexed_files=5, chunk_cache_bytes=12345)
    expected = access.fetch_range(path, ["/a"], 0, 2**62)
    clone = pickle.loads(pickle.dumps(access))
    assert (clone.max_open_files, clone.max_indexed_files, clone.chunk_cache_bytes) == (3, 5, 12345)
    assert not clone._handles and not clone._files and not clone._chunks
    assert clone.fetch_range(path, ["/a"], 0, 2**62) == expected
    access.close()
    assert access.fetch_range(path, ["/a"], 0, 2**62) == expected  # reopens lazily after close()


def test_random_access_rejects_index_pointing_at_wrong_message(tmp_path):
    """If a MessageIndex entry and the Message record it points at disagree on log_time
    (a corrupt or hand-edited file), the fetch must raise rather than silently serve
    another message's bytes."""
    path = tmp_path / "ra.mcap"
    _write_random_access_mcap(path, CompressionType.ZSTD, IndexType.ALL)
    access = McapRandomAccess()
    table = access._locked_table(path, "/a")
    table.offset[[0, 1]] = table.offset[[1, 0]]  # swap two messages' offsets in place
    with pytest.raises(ValueError, match="disagrees with its Message record"):
        access.fetch_range(path, ["/a"], int(table.log_time[0]), int(table.log_time[0]))


def test_ingest_and_read_unindexed_source(tmp_path):
    """A raw recording written without message indexes must still ingest and read back
    correctly: ingest persists the tabular log_time_ns column (no cheap way to rebuild
    it), and every read goes through McapRandomAccess's iter_messages fallback."""
    raw = tmp_path / "raw" / "ep0.mcap"
    raw.parent.mkdir()
    values = np.arange(60, dtype=np.float32)
    with open(raw, "wb") as f:
        writer = Writer(f, chunk_size=256, index_types=IndexType.NONE)
        writer.start()
        cid = writer.register_channel(topic="/x", message_encoding="raw", schema_id=0)
        for i, v in enumerate(values):
            t = 1_000_000_000 + round(i / 30 * 1e9)
            writer.add_message(
                cid, log_time=t, data=np.array([v], dtype=np.float32).tobytes(), publish_time=t
            )
        writer.finish()

    dst = tmp_path / "ds"
    ingest_mcap_episodes(
        mcap_paths=[raw],
        channels=[
            ChannelSpec(key="observation.state", topic="/x", kind="tabular", dtype="float32", shape=(1,))
        ],
        dst_root=dst,
        fps=30,
        tasks="t",
    )
    ds = LeRobotDataset("unindexed/mcap", root=dst)
    assert log_time_column("observation.state") in ds.meta.episodes.column_names
    for idx in [0, 17, len(ds) - 1]:
        assert ds[idx]["observation.state"].item() == values[idx]


# --- materialize_mcap_dataset: direct parquet/mp4 writer ---


def _materialized_tables(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(data rows, episode metadata rows without stats) of a default-format dataset."""
    data = pd.concat(
        [pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet"))], ignore_index=True
    )
    episodes = pd.concat(
        [pd.read_parquet(p) for p in sorted((root / "meta" / "episodes").rglob("*.parquet"))],
        ignore_index=True,
    )
    return data, episodes[[c for c in episodes.columns if not c.startswith("stats/")]]


@pytest.mark.parametrize(
    "fixture_name", ["video_dataset_roots", "gop_ingest_root", "tabular_codec_ingest_root"]
)
def test_materialize_matches_writer_path(fixture_name, request, tmp_path):
    """The direct writer must produce the same dataset as going through add_frame /
    save_episode: identical data, episode metadata, tabular stats and video info, and
    videos that decode to the same frames up to lossy-encoding noise."""
    mcap_root = request.getfixturevalue(fixture_name)
    mcap_root = mcap_root[1] if fixture_name == "video_dataset_roots" else mcap_root[0]
    tolerance_s = 1e-4 if fixture_name != "tabular_codec_ingest_root" else 0.05
    direct = materialize_mcap_dataset(mcap_root, tmp_path / "direct", tolerance_s=tolerance_s)
    reference = _materialize_via_writer(
        mcap_root, tmp_path / "writer", "materialized/mcap", True, 256, tolerance_s
    )

    direct_data, direct_eps = _materialized_tables(direct.root)
    ref_data, ref_eps = _materialized_tables(reference.root)
    pd.testing.assert_frame_equal(direct_data, ref_data)
    pd.testing.assert_frame_equal(direct_eps, ref_eps, check_exact=False, rtol=1e-6)

    assert direct.meta.info.features == reference.meta.info.features
    for key, stats in reference.meta.stats.items():
        assert direct.meta.stats[key].keys() == stats.keys(), key
        if key not in reference.meta.video_keys:  # video stats are frame-sampled estimates
            for name, value in stats.items():
                np.testing.assert_allclose(
                    direct.meta.stats[key][name], value, rtol=1e-6, err_msg=f"{key}/{name}"
                )

    # Both paths encode lossily: the direct one must be at least as close to the source frames.
    source = LeRobotDataset("materialized/mcap", root=mcap_root, tolerance_s=tolerance_s)
    for key in reference.meta.video_keys:
        direct_err, ref_err = [], []
        for idx in range(len(reference)):
            expected = source[idx][key]
            assert direct[idx][key].shape == expected.shape
            direct_err.append((direct[idx][key] - expected).abs().mean().item())
            ref_err.append((reference[idx][key] - expected).abs().mean().item())
        assert np.mean(direct_err) <= np.mean(ref_err) * 1.05 + 1e-3, (
            key,
            np.mean(direct_err),
            np.mean(ref_err),
        )


def test_materialize_workers_and_file_rollover_give_same_frames(gop_ingest_root, tmp_path, monkeypatch):
    """Converting episodes in worker processes, and splitting data/video files at a tiny
    size limit (one file per episode), must not change any item."""
    mcap_root, _ = gop_ingest_root
    baseline = materialize_mcap_dataset(mcap_root, tmp_path / "baseline")

    original_create = LeRobotDatasetMetadata.create

    def create_with_tiny_files(*args, **kwargs):
        return original_create(*args, **kwargs, data_files_size_in_mb=1e-6, video_files_size_in_mb=1e-6)

    monkeypatch.setattr(LeRobotDatasetMetadata, "create", create_with_tiny_files)
    split = materialize_mcap_dataset(mcap_root, tmp_path / "split", num_workers=2)

    assert len(list((split.root / "videos").rglob("*.mp4"))) == len(GOP_EPISODE_FRAMES)
    assert len(list((split.root / "data").rglob("*.parquet"))) == len(GOP_EPISODE_FRAMES)
    for idx in range(len(baseline)):
        assert_items_equal(split[idx], baseline[idx])


def test_ingest_rejects_episodes_with_different_camera_resolutions(tmp_path, monkeypatch):
    """A feature has one shape: an episode recorded at another resolution (e.g. a different
    rig) must be rejected at ingest, not stored as frames that don't match the feature."""
    paths = []
    for ep_idx, size in enumerate((GOP_FRAME_SIZE, GOP_FRAME_SIZE // 2)):
        monkeypatch.setattr(sys.modules[__name__], "GOP_FRAME_SIZE", size)
        packets, _ = _encode_gop_h264(GOP_SIZE * 2, GOP_FPS, GOP_SIZE, seed=ep_idx)
        paths.append(tmp_path / f"ep_{ep_idx}.mcap")
        _write_raw_gop_mcap(paths[-1], packets, GOP_FPS)

    with pytest.raises(ValueError, match="same resolution"):
        ingest_mcap_episodes(
            mcap_paths=paths,
            channels=[ChannelSpec(key=GOP_VIDEO_KEY, topic=GOP_TOPIC, kind="video", codec="h264")],
            dst_root=tmp_path / "mixed",
            fps=GOP_FPS,
            tasks="mixed resolutions",
        )


def test_mcap_reader_defaults_to_pyav_and_honors_an_explicit_backend(gop_ingest_root):
    dst_root, _ = gop_ingest_root
    assert LeRobotDataset("gop/mcap", root=dst_root).reader._video_backend == "pyav"
    explicit = LeRobotDataset("gop/mcap", root=dst_root, video_backend="torchcodec")
    assert explicit.reader._video_backend == "torchcodec"


def test_memory_limit_honors_container_cgroup_limit(tmp_path, monkeypatch):
    """Inside a container, os.sysconf reports the host's RAM: a lower cgroup limit wins,
    and an unlimited ("max") one is ignored."""
    import lerobot.datasets.mcap_backend as mcap_backend

    unlimited, limited = tmp_path / "memory.max", tmp_path / "memory.limit_in_bytes"
    unlimited.write_text("max\n")
    limited.write_text(f"{1 << 30}\n")
    monkeypatch.setattr(mcap_backend, "_CGROUP_MEMORY_LIMIT_FILES", (unlimited, tmp_path / "missing"))
    host = mcap_backend._physical_memory_bytes()
    assert host is not None and host > 1 << 30
    monkeypatch.setattr(mcap_backend, "_CGROUP_MEMORY_LIMIT_FILES", (unlimited, limited))
    assert mcap_backend._physical_memory_bytes() == 1 << 30


@pytest.mark.parametrize("leading_parameter_sets", [False, True])
def test_torchcodec_decode_matches_pyav_by_position(leading_parameter_sets):
    """The torchcodec path (approximate seek mode, no index scan) recovers the same
    positions and pixels as the pyav path, including when a parameter-set-only message
    merges into the next picture."""
    if get_safe_default_video_backend() != "torchcodec":
        pytest.skip("torchcodec cannot decode on this platform")
    packets, _ = _encode_gop_h264(GOP_SIZE * 3 + 5, GOP_FPS, GOP_SIZE, seed=3)
    if leading_parameter_sets:
        packets = [_sps_pps_only(packets[0])] + packets

    expected = {
        pos: frame.to_ndarray(format="rgb24").transpose(2, 0, 1)
        for pos, frame in mux_and_decode_by_position(packets, "h264").items()
    }
    actual = mux_and_decode_by_position_torchcodec(packets, "h264")
    assert sorted(actual) == sorted(expected)
    for pos, frame in expected.items():
        assert np.abs(actual[pos].astype(int) - frame.astype(int)).max() <= 2, pos


@pytest.mark.parametrize("leading_parameter_sets", [False, True])
def test_torchcodec_decodes_only_requested_positions(leading_parameter_sets):
    if get_safe_default_video_backend() != "torchcodec":
        pytest.skip("torchcodec cannot decode on this platform")
    packets, _ = _encode_gop_h264(GOP_SIZE * 2, GOP_FPS, GOP_SIZE, seed=4)
    if leading_parameter_sets:
        packets = [_sps_pps_only(packets[0])] + packets
    every = mux_and_decode_by_position_torchcodec(packets, "h264")
    wanted = [p for p in (1, 5, len(packets) - 1) if p in every]
    some = mux_and_decode_by_position_torchcodec(packets, "h264", positions=wanted)
    assert sorted(some) == wanted
    for p in wanted:
        np.testing.assert_array_equal(some[p], every[p])
