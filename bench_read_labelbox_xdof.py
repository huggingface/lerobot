#!/usr/bin/env python
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "lerobot[mcap] @ git+https://github.com/huggingface/lerobot.git@test/mcap-gop-bench-tmp",
#   "mcap-protobuf-support",
#   "av",
#   "pillow",
# ]
# ///
# NOTE: pinned to the throwaway branch test/mcap-gop-bench-tmp (not feat/mcap-dataloader
# itself) because the native GOP-stream decode + tabular-codec work is still uncommitted
# on the real PR branch -- this lets the remote job install it. Delete that branch after
# this job.
"""Read-only benchmark (build time + size + fetch latency, NO GPU training-step) across
A (raw/native mcap) / B (time-aligned mcap) / C (LeRobot default parquet/mp4), for BOTH
real datasets. BOTH now use the same native-ingest path: one vendor topic = one LeRobot
feature, NO cross-topic/cross-arm merge, NO convert-time protobuf transcode -- raw H.264
GOP packet copy for video (ChannelSpec(kind="video", codec=...)) and raw protobuf byte
copy for tabular channels (ChannelSpec(kind="tabular", codec="protobuf",
field_paths=...)), decoded only at read time by McapDatasetReader._decode_message:

  - Labelbox/robotics-datasets (fold_tshirt): 4 video + 6 tabular features (left/right
    arm+eef proprio as observation.state.*, left/right leader pose as action.*).
    Previously this used an older merge+pack_tensor path (dual-arm nearest-match merge
    into one observation.state/action) -- dropped once we agreed 1-topic-1-feature is
    the design for both datasets, same as XDOF.

  - XDOF/ABC-130k (gated): 3 video + 8 tabular features (left/right arm+ee state/action).

Both datasets' B is a byte-for-byte channel copy of A under renamed topics (no
resampling -- see generic_build_time_aligned_mcap's docstring), and C is
materialize_mcap_dataset from A (full decode/re-encode into the classic format).

    hf jobs uv run --flavor cpu-performance --timeout 90m --secrets HF_TOKEN \\
        bench_read_labelbox_xdof.py -- --episodes 3 --duration 10
"""

import argparse
import base64
import shutil
import statistics
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

import av
import numpy as np
import pandas as pd
import requests
import torch
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from mcap.reader import make_reader
from mcap.records import Channel, Message, Schema
from mcap.stream_reader import StreamReader
from mcap.writer import Writer
from mcap_protobuf.decoder import DecoderFactory

import datasets as hf_datasets
import lerobot.datasets.mcap_convert as mcap_convert_mod
from lerobot.datasets.io_utils import load_info, load_stats, write_episodes, write_info, write_stats, write_tasks
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.datasets.mcap_convert import ChannelSpec, materialize_mcap_dataset
from lerobot.datasets.mcap_utils import (
    EPISODE_START_TIME_COLUMN,
    MCAP_CHUNK_INDEX_COLUMN,
    MCAP_FILE_INDEX_COLUMN,
    build_gop_time_and_keyframe_index,
    channel_schema_json,
    episode_mcap_path,
    keyframe_index_column,
    load_topic_map,
    log_time_column,
    topic_for_key,
    write_topic_map,
)

_COMPUTED_KEYS = ("timestamp", "frame_index", "episode_index", "index")


def du_bytes(path: Path) -> int:
    import subprocess

    out = subprocess.run(["du", "-sk", str(path)], capture_output=True, text=True, check=True)
    return int(out.stdout.split()[0]) * 1024


def human(n: int) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def push_dataset(root: Path, repo_suffix: str, description: str) -> str:
    api = HfApi()
    username = api.whoami()["name"]
    repo_id = f"{username}/{repo_suffix}"
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    (root / "README.md").write_text(f"# {repo_suffix}\n\n{description}\n")
    print(f"  pushing {root} -> {repo_id} (private) ...")
    api.upload_folder(folder_path=str(root), repo_id=repo_id, repo_type="dataset")
    return repo_id


def run_loader(ds, batch_size: int, num_workers: int, n_batches: int) -> list[float]:
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, num_workers=num_workers, shuffle=True, persistent_workers=num_workers > 0
    )
    it = iter(loader)
    next(it)
    times = []
    for _ in range(n_batches):
        t0 = time.perf_counter()
        next(it)
        times.append((time.perf_counter() - t0) * 1000 / batch_size)
    del it, loader
    return times


def report_fetch(label: str, times: list[float]) -> None:
    print(f"    {label:28s} mean={statistics.mean(times):7.3f}ms/item  median={statistics.median(times):7.3f}ms/item")


# =====================================================================================
# Labelbox/robotics-datasets (fold_tshirt) -- A/B/C exactly as in bench_labelbox_full.py.
# =====================================================================================

LB_SRC_REPO_ID = "Labelbox/robotics-datasets"
LB_TASK_PATH = "data/bimanual/xarm6/fold_tshirt"
LB_RECORDINGS_BY_SIZE_ASC = [1, 2, 9, 12, 10, 11, 13, 4, 8, 3, 7, 5, 6]
LB_FPS = 30
LB_TOLERANCE_S = 0.2
LB_CODEC = "hevc"
LB_VIDEO_CHANNELS = [
    ("observation.images.top_left", "/top-left-camera/image-raw"),
    ("observation.images.top_right", "/top-right-camera/image-raw"),
    ("observation.images.left_wrist", "/left-wrist-camera/image-raw"),
    ("observation.images.right_wrist", "/right-wrist-camera/image-raw"),
]
# (key, topic, shape, field_paths) -- one LeRobot feature PER vendor topic, no cross-arm
# merge: mirrors XDOF_TABULAR_CHANNELS exactly. /left-arm-leader and /right-arm-leader
# carry a Pose (position xyz + orientation xyzw), addressed via dotted field_paths.
_LB_POSE_FIELDS = [
    "pose.position.x", "pose.position.y", "pose.position.z",
    "pose.orientation.x", "pose.orientation.y", "pose.orientation.z", "pose.orientation.w",
]
LB_TABULAR_CHANNELS = [
    ("observation.state.left_arm", "/left-arm-proprio", (6,), ["position"]),
    ("observation.state.left_eef", "/left-eef-proprio", (6,), ["position"]),
    ("observation.state.right_arm", "/right-arm-proprio", (6,), ["position"]),
    ("observation.state.right_eef", "/right-eef-proprio", (6,), ["position"]),
    ("action.left", "/left-arm-leader", (7,), _LB_POSE_FIELDS),
    ("action.right", "/right-arm-leader", (7,), _LB_POSE_FIELDS),
]


def lb_download_recording_prefix(idx: int, cache_dir: Path, prefix_bytes: int) -> Path:
    rel_path = f"{LB_TASK_PATH}/recording_{idx:04d}.mcap"
    url = hf_hub_url(LB_SRC_REPO_ID, rel_path, repo_type="dataset")
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / f"recording_{idx:04d}.partial.mcap"
    r = requests.get(url, headers={"Range": f"bytes=0-{prefix_bytes - 1}"}, stream=True, timeout=120)
    r.raise_for_status()
    with open(dst, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 20):
            f.write(chunk)
    return dst


@dataclass
class BuildTiming:
    """Breakdown of an A-build's wall-clock cost, so a benchmark summary never conflates
    these three very different things under one "build" number:
      - trim_s: the raw record-level truncate/filter pass (lb_truncate_episode_mcap_raw /
        xdof_truncate_episode_mcap) -- benchmark-only data-staging scaffolding (carving a
        duration-bound, topic-filtered per-episode file out of a raw downloaded
        recording), not part of ingest_mcap_episodes or the tabular-codec feature itself.
      - ingest_s: ingest_mcap_episodes minus meta_s below -- the file copy
        (shutil.copy2) plus the per-channel time-index/keyframe-index scan
        (build_channel_time_index / build_gop_time_and_keyframe_index). This is the real,
        unavoidable-per-backend cost of turning a raw mcap into a readable episode.
      - meta_s: just the final write_info/write_tasks/write_episodes/write_topic_map
        calls inside ingest_mcap_episodes -- small bookkeeping files, timed separately via
        _timed_ingest_mcap_episodes's monkeypatch so it's visible but doesn't inflate
        ingest_s.
    """

    trim_s: float
    ingest_s: float
    meta_s: float

    @property
    def total_s(self) -> float:
        return self.trim_s + self.ingest_s + self.meta_s


def _timed_ingest_mcap_episodes(**kwargs) -> tuple[float, float]:
    """Calls ingest_mcap_episodes, temporarily wrapping the four meta/-writing functions
    it calls (looked up as module globals on lerobot.datasets.mcap_convert, not via this
    script's own same-named imports) so their combined wall-clock time is measured
    separately from the dominant copy+index-scan cost. Returns (ingest_s, meta_s) where
    ingest_s already excludes meta_s."""
    meta_s = 0.0
    originals = {
        name: getattr(mcap_convert_mod, name)
        for name in ("write_info", "write_tasks", "write_episodes", "write_topic_map")
    }

    def _wrap(fn):
        def wrapped(*a, **kw):
            nonlocal meta_s
            t0 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                meta_s += time.perf_counter() - t0

        return wrapped

    for name, fn in originals.items():
        setattr(mcap_convert_mod, name, _wrap(fn))
    t0 = time.perf_counter()
    try:
        mcap_convert_mod.ingest_mcap_episodes(**kwargs)
    finally:
        total_s = time.perf_counter() - t0
        for name, fn in originals.items():
            setattr(mcap_convert_mod, name, fn)
    return total_s - meta_s, meta_s


def lb_truncate_episode_mcap_raw(src_path: Path, dst_path: Path, duration_s: float, topics: set[str]) -> None:
    """Raw record-level copy of the first duration_s seconds of one Labelbox recording's
    byte-range prefix -- every channel/schema and every message's bytes passed through
    completely unchanged (no protobuf decode, no video decode). Same intent as
    xdof_truncate_episode_mcap, but tolerant of a partial/truncated source file: Labelbox
    recordings are downloaded as byte-range prefixes (no trailing summary/index section),
    so this reads raw records sequentially (like lb_iter_decoded_messages_tolerant used
    to, minus the decode) instead of using mcap.reader's log_time_order=True, which
    requires that missing index."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with open(src_path, "rb") as in_f, open(dst_path, "wb") as out_f:
        reader = StreamReader(in_f, validate_crcs=False)
        writer = Writer(out_f)
        writer.start()
        channels_by_id: dict[int, Channel] = {}
        schema_ids: dict[int, int] = {}
        channel_ids: dict[int, int] = {}
        first_ns: int | None = None
        try:
            for rec in reader.records:
                if isinstance(rec, Schema):
                    if rec.id not in schema_ids:
                        schema_ids[rec.id] = writer.register_schema(name=rec.name, encoding=rec.encoding, data=rec.data)
                elif isinstance(rec, Channel):
                    channels_by_id[rec.id] = rec
                elif isinstance(rec, Message):
                    channel = channels_by_id[rec.channel_id]
                    if channel.topic not in topics:
                        continue
                    if first_ns is None:
                        first_ns = rec.log_time
                    if rec.log_time - first_ns > duration_s * 1e9:
                        continue
                    if rec.channel_id not in channel_ids:
                        channel_ids[rec.channel_id] = writer.register_channel(
                            topic=channel.topic, message_encoding=channel.message_encoding,
                            schema_id=schema_ids.get(channel.schema_id, 0),
                        )
                    writer.add_message(channel_id=channel_ids[rec.channel_id], log_time=rec.log_time, data=rec.data, publish_time=rec.publish_time)
        except Exception:  # noqa: BLE001 -- expected: truncated byte-range prefix ends mid-record.
            pass
        writer.finish()


def lb_build_native_gop_mcap_v2(dst_root: Path, episode_paths: list[Path], duration_s: float, tmp_dir: Path) -> BuildTiming:
    """Same intent as xdof_build_native_gop_mcap: one vendor topic = one LeRobot feature,
    no cross-arm merge, no convert-time protobuf decode -- via the new tabular-codec
    ChannelSpec dispatch. Supersedes the old merge+pack_tensor approach (dropped; see
    conversation history) now that 1-topic-1-feature is the agreed design for both
    datasets, matching xdof_build_native_gop_mcap exactly.

    Returns a BuildTiming breakdown (trim/ingest/meta) instead of one lump build time --
    see BuildTiming's docstring for why those three costs are kept separate."""
    all_topics = {t for _, t, _, _ in LB_TABULAR_CHANNELS} | {t for _, t in LB_VIDEO_CHANNELS}
    channels = [ChannelSpec(key=k, topic=t, kind="video", codec=LB_CODEC) for k, t in LB_VIDEO_CHANNELS] + [
        ChannelSpec(key=k, topic=t, kind="tabular", dtype="float32", shape=shape, codec="protobuf", field_paths=fp)
        for k, t, shape, fp in LB_TABULAR_CHANNELS
    ]
    trim_dir = tmp_dir / "lb_trimmed"
    trimmed_paths = []
    t0 = time.perf_counter()
    for i, src in enumerate(episode_paths):
        print(f"  [LB A-GOP-v2] trimming + ingesting episode {i} ({src.name}) ...")
        trimmed = trim_dir / f"ep_{i}.mcap"
        lb_truncate_episode_mcap_raw(src, trimmed, duration_s, all_topics)
        trimmed_paths.append(trimmed)
    trim_s = time.perf_counter() - t0
    ingest_s, meta_s = _timed_ingest_mcap_episodes(
        mcap_paths=trimmed_paths, channels=channels, dst_root=dst_root,
        fps=LB_FPS, robot_type="xarm6-bimanual", tasks=["fold tshirt"] * len(episode_paths),
    )
    return BuildTiming(trim_s=trim_s, ingest_s=ingest_s, meta_s=meta_s)


def _channel_messages(path: Path, topic: str) -> tuple[np.ndarray, list[bytes]]:
    with open(path, "rb") as f:
        reader = make_reader(f)
        rows = sorted(((m.log_time, m.data) for _s, ch, m in reader.iter_messages(topics=[topic])), key=lambda r: r[0])
    return np.array([t for t, _ in rows], dtype=np.int64), [d for _, d in rows]


# =====================================================================================
# XDOF/ABC-130k (gated) -- same native-ingest path as Labelbox above: raw GOP video copy
# via ChannelSpec(kind="video", codec="h264") and per-topic protobuf tabular decode via
# ChannelSpec(kind="tabular", codec="protobuf", field_paths=...) -- 8 separate features,
# no merge, no convert-time transcode at all.
# =====================================================================================

XDOF_REPO_ID = "XDOF/ABC-130k"
XDOF_TASK_DIR = "erase_the_whiteboard"
XDOF_EPISODE_IDS = [
    "0061f465-ee81-48bc-b4ee-e49d453d5049", "00da3629-152a-4589-b928-ce8df0469bd0",
    "01170aff-11ba-42f6-ad12-2dd645fc9111", "01253ab5-f4e6-450c-8d7c-ae2fce53aec2",
    "014fc8d2-4f00-41ad-92de-3099dd31542d", "0161e19f-7266-43df-9e4f-48ec8d7f86b1",
    "021726cc-8a3c-4471-840a-2af49f2354f6", "0250ec75-c467-432b-a9e3-dbe0410e81e5",
    "02e496eb-5f54-493c-9e4c-28de52cd7581", "03d0baa9-7fa5-4382-ae65-19c56d83bdf7",
    "03d9b5b8-85aa-4861-b9e9-8f0199d2eea6", "03ed6b9b-614b-4895-b2b8-923af8954862",
    "03f3499c-85ed-4b51-9572-b239979d87ba", "04412e90-1722-47eb-ab57-efd6d209ba09",
    "046e717b-c7fd-4346-9cf7-7c22557efdf2", "047b0434-48ba-488a-8ee4-04c49d93d046",
    "04f9a092-9f1b-4911-bf73-312c36581c43", "050a10cc-55de-47b1-8f7b-9837bf386a0f",
    "0544327a-2c56-4a23-9c28-55c621319d33", "05561a60-ee3a-4480-9257-7b8da1948deb",
]
XDOF_FPS = 30
XDOF_TOLERANCE_S = 0.06
XDOF_VIDEO_CHANNELS = [
    ("observation.images.top", "/top-camera"),
    ("observation.images.left_wrist", "/left-wrist-camera"),
    ("observation.images.right_wrist", "/right-wrist-camera"),
]
# (key, topic, shape, field_paths) -- one LeRobot feature PER vendor topic, no merge.
XDOF_TABULAR_CHANNELS = [
    ("observation.state.left_arm", "/left-arm-state", (6,), ["position"]),
    ("observation.state.left_ee", "/left-ee-state", (1,), ["position"]),
    ("observation.state.right_arm", "/right-arm-state", (6,), ["position"]),
    ("observation.state.right_ee", "/right-ee-state", (1,), ["position"]),
    ("action.left_arm", "/left-arm-action", (6,), ["position"]),
    ("action.left_ee", "/left-ee-action", (1,), ["position"]),
    ("action.right_arm", "/right-arm-action", (6,), ["position"]),
    ("action.right_ee", "/right-ee-action", (1,), ["position"]),
]
XDOF_TASK_TOPIC = "/instruction"


def xdof_download_episode(episode_id: str, cache_dir: Path) -> Path:
    rel_path = f"data/train/{XDOF_TASK_DIR}/episode_{episode_id}/episode.mcap"
    return Path(hf_hub_download(XDOF_REPO_ID, rel_path, repo_type="dataset", local_dir=str(cache_dir)))


def xdof_peek_task_label(src_path: Path, task_topic: str = XDOF_TASK_TOPIC) -> str:
    with open(src_path, "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for _schema, _channel, _message, proto_msg in reader.iter_decoded_messages(topics=[task_topic]):
            return proto_msg.data
    return "unspecified task"


def xdof_truncate_episode_mcap(src_path: Path, dst_path: Path, duration_s: float, exclude_topics: set[str]) -> None:
    """Raw record-level copy of the first duration_s seconds of one XDOF episode.mcap --
    every channel/schema and every message's bytes passed through completely unchanged
    (no protobuf decode, no video decode). This is the only new per-episode processing
    step XDOF's native ingest needs; everything else is ingest_mcap_episodes itself."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with open(src_path, "rb") as in_f, open(dst_path, "wb") as out_f:
        reader = make_reader(in_f)
        writer = Writer(out_f)
        writer.start()
        schema_ids: dict[int, int] = {}
        channel_ids: dict[int, int] = {}
        first_ns: int | None = None
        for schema, channel, message in reader.iter_messages(log_time_order=True):
            if channel.topic in exclude_topics:
                continue
            if first_ns is None:
                first_ns = message.log_time
            if message.log_time - first_ns > duration_s * 1e9:
                continue
            if channel.id not in channel_ids:
                schema_id = 0
                if schema is not None:
                    if schema.id not in schema_ids:
                        schema_ids[schema.id] = writer.register_schema(name=schema.name, encoding=schema.encoding, data=schema.data)
                    schema_id = schema_ids[schema.id]
                channel_ids[channel.id] = writer.register_channel(topic=channel.topic, message_encoding=channel.message_encoding, schema_id=schema_id)
            writer.add_message(channel_id=channel_ids[channel.id], log_time=message.log_time, data=message.data, publish_time=message.publish_time)
        writer.finish()


def xdof_build_native_gop_mcap(dst_root: Path, raw_episode_paths: list[Path], duration_s: float, tmp_dir: Path) -> BuildTiming:
    """Returns a BuildTiming breakdown (trim/ingest/meta) instead of one lump build time --
    see BuildTiming's docstring for why those three costs are kept separate."""
    channels = [ChannelSpec(key=k, topic=t, kind="video", codec="h264") for k, t in XDOF_VIDEO_CHANNELS] + [
        ChannelSpec(key=k, topic=t, kind="tabular", dtype="float32", shape=shape, codec="protobuf", field_paths=fp)
        for k, t, shape, fp in XDOF_TABULAR_CHANNELS
    ]
    trim_dir = tmp_dir / "xdof_trimmed"
    trimmed_paths, tasks = [], []
    t0 = time.perf_counter()
    for i, src in enumerate(raw_episode_paths):
        print(f"  [XDOF A-GOP] trimming + ingesting episode {i} ({src.parent.name}) ...")
        trimmed = trim_dir / f"ep_{i}.mcap"
        xdof_truncate_episode_mcap(src, trimmed, duration_s, exclude_topics={XDOF_TASK_TOPIC})
        trimmed_paths.append(trimmed)
        tasks.append(xdof_peek_task_label(src))
    trim_s = time.perf_counter() - t0
    ingest_s, meta_s = _timed_ingest_mcap_episodes(
        mcap_paths=trimmed_paths, channels=channels, dst_root=dst_root,
        fps=XDOF_FPS, robot_type="xdof-bimanual", tasks=tasks,
    )
    return BuildTiming(trim_s=trim_s, ingest_s=ingest_s, meta_s=meta_s)


def generic_build_time_aligned_mcap(
    native_root: Path, aligned_root: Path, n_episodes: int, fps: int, *, group_by_modality: bool = False
) -> None:
    """"No resampling needed, just copy+rename" B, for either dataset: generalized over
    whatever stored keys/schemas native_root's own meta/info.json declares, since both
    datasets now use 1-topic-1-feature tabular-codec keys (no merged
    observation.state/action).

    group_by_modality=True switches the write order again, per Dyna's "topic group
    chunking" (dyna.co/research/dyna-2-infrastructure#episode-container-mcap-and-topic-
    group-chunking): video and tabular channels are written as two separate
    chronological streams -- each internally time-major across its own channels -- with
    a forced chunk boundary between them, instead of one single chronological stream
    across every channel."""
    info = load_info(native_root)
    topic_map = load_topic_map(native_root)
    native_meta = LeRobotDatasetMetadata("bench/xdof-b-source", root=native_root)
    # A key is a real per-message mcap channel iff it has its own log_time column --
    # the same test McapDatasetReader._task_index_is_channel uses. task_index itself is
    # a per-episode constant int column for a raw ingest (no real "task label" topic in
    # a robot's own recording), not a topic-backed channel, so it must be excluded here
    # too or _channel_messages would look up a topic that was never written at all.
    stored_keys = [
        k for k in info.features if k not in _COMPUTED_KEYS and log_time_column(k) in native_meta.episodes.column_names
    ]
    topics = {k: topic_map.get(k, topic_for_key(k)) for k in stored_keys}

    episode_records = []
    abs_idx = 0
    for ep_idx in range(n_episodes):
        src_path = episode_mcap_path(native_root, 0, ep_idx)
        channels = {k: _channel_messages(src_path, topics[k]) for k in stored_keys}
        episode_start_ns = max(int(times[0]) for times, _ in channels.values())
        episode_end_ns = min(int(times[-1]) for times, _ in channels.values())
        n_frames = max(1, round((episode_end_ns - episode_start_ns) / 1e9 * fps) + 1)

        dst_path = episode_mcap_path(aligned_root, 0, ep_idx)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dst_path, "wb") as f:
            writer = Writer(f)
            writer.start()
            channel_ids = {}
            for key in stored_keys:
                ft = info.features[key]
                if "schema_data" in ft:  # tabular-codec channel -- reuse captured schema verbatim
                    schema_id = writer.register_schema(name=ft["schema_name"], encoding=ft["schema_encoding"], data=base64.b64decode(ft["schema_data"]))
                    message_encoding = ft["schema_encoding"]
                elif ft["dtype"] == "video":
                    schema_id, message_encoding = 0, ft.get("video_codec", "png")
                else:
                    schema_id = writer.register_schema(name=key, encoding="jsonschema", data=channel_schema_json(ft["dtype"], tuple(ft["shape"])))
                    message_encoding = "raw"
                channel_ids[key] = writer.register_channel(topic=topics[key], message_encoding=message_encoding, schema_id=schema_id)

            # Chronological, cross-channel write order (see bench_xdof_train.py's
            # generic_build_time_aligned_mcap for the full rationale/profiling evidence):
            # avoids packing each ~1MB chunk with thousands of messages from a single
            # channel, which would force a single training sample to decompress several
            # separate, densely single-channel chunks instead of the few chunks A's
            # naturally time-interleaved recording needs for the same query.
            if group_by_modality:
                video_group = [k for k in stored_keys if info.features[k]["dtype"] == "video"]
                tabular_group = [k for k in stored_keys if info.features[k]["dtype"] != "video"]
                groups = [g for g in (video_group, tabular_group) if g]
            else:
                groups = [stored_keys]

            copied_log_times: dict[str, list[int]] = {key: [] for key in stored_keys}
            for group_idx, group_keys in enumerate(groups):
                group_messages = sorted(
                    ((int(t), key, d) for key in group_keys for t, d in zip(*channels[key], strict=True)),
                    key=lambda row: row[0],
                )
                for t, key, d in group_messages:
                    writer.add_message(channel_id=channel_ids[key], log_time=t, data=d, publish_time=t)
                    copied_log_times[key].append(t)
                if group_by_modality and group_idx < len(groups) - 1:
                    # Force a chunk boundary between modality groups (Dyna's "the two
                    # never share a chunk") -- no public Writer API for this; reuses the
                    # library's own end-of-file flush (Writer.finish()) early. Acceptable
                    # for this benchmark prototype; production use needs a real upstream
                    # API or raw chunk-boundary control.
                    writer._Writer__finalize_chunk()  # noqa: SLF001
            writer.finish()

        ep_meta = native_meta.episodes[ep_idx]
        record = {
            "episode_index": ep_idx, "dataset_from_index": abs_idx, "dataset_to_index": abs_idx + n_frames,
            MCAP_CHUNK_INDEX_COLUMN: 0, MCAP_FILE_INDEX_COLUMN: ep_idx, EPISODE_START_TIME_COLUMN: episode_start_ns,
            "task_index": int(ep_meta["task_index"]), "tasks": ep_meta["tasks"],
        }
        for key in stored_keys:
            ft = info.features[key]
            if ft["dtype"] == "video" and ft.get("video_codec"):
                filtered_log_time_ns, kf, _hb, _shape = build_gop_time_and_keyframe_index(dst_path, topics[key], ft["video_codec"])
                record[log_time_column(key)] = filtered_log_time_ns.tolist()
                record[keyframe_index_column(key)] = kf.tolist()
            else:
                record[log_time_column(key)] = copied_log_times[key]
        episode_records.append(record)
        abs_idx += n_frames

    write_info(replace(load_info(native_root), total_frames=abs_idx), aligned_root)
    write_tasks(native_meta.tasks, aligned_root)
    write_episodes(hf_datasets.Dataset.from_list(episode_records), aligned_root)
    write_topic_map(aligned_root, topics)


# =====================================================================================


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3, help="Labelbox episode count")
    # XDOF defaults to 1: different XDOF stations use different camera resolutions for the
    # SAME feature key (e.g. observation.images.top is 848x480 in episode 0061f465 but
    # 640x480 in episode 00da3629) -- the native-GOP-copy path never decodes/resizes
    # frames, unlike the old PNG-transcode pipeline, so a GOP video feature's shape is
    # fixed from whichever episode declares it first; mixing resolutions across episodes
    # makes later episodes fail HF `datasets`' feature-shape validation. Confirmed by a
    # real failed run tonight. A real fix (grouping episodes by native resolution, or a
    # per-episode-variable-shape feature) is a separate follow-up, not attempted here.
    parser.add_argument("--xdof-episodes", type=int, default=1, help="XDOF episode count")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--prefix-gb", type=float, default=1.5, help="Labelbox byte-range prefix per recording")
    parser.add_argument("--no-push", action="store_true", help="skip pushing B/C to the HF Hub")
    args = parser.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="read_bench_"))
    try:
        # --- Labelbox: A/B/C ---
        print("=" * 90)
        print("LABELBOX/robotics-datasets (fold_tshirt)")
        print("=" * 90)
        lb_cache = tmp / "labelbox_cache"
        n_lb = min(args.episodes, len(LB_RECORDINGS_BY_SIZE_ASC))
        lb_indices = LB_RECORDINGS_BY_SIZE_ASC[:n_lb]
        prefix_bytes = int(args.prefix_gb * 1e9)
        print(f"Downloading {n_lb} recordings as {args.prefix_gb}GB byte-range prefixes: {lb_indices}")
        lb_episode_paths = [lb_download_recording_prefix(i, lb_cache, prefix_bytes) for i in lb_indices]

        lb_native = tmp / "lb_a_native"
        lb_a_timing = lb_build_native_gop_mcap_v2(lb_native, lb_episode_paths, args.duration, tmp)
        lb_a_size = du_bytes(lb_native)
        print(
            f"  (A) trim={lb_a_timing.trim_s:.1f}s ingest={lb_a_timing.ingest_s:.1f}s "
            f"meta={lb_a_timing.meta_s:.1f}s total={lb_a_timing.total_s:.1f}s size={human(lb_a_size)}"
        )

        lb_materialized = tmp / "lb_c_lerobot"
        t0 = time.perf_counter()
        materialize_mcap_dataset(lb_native, lb_materialized, repo_id="bench/lb-full", tolerance_s=LB_TOLERANCE_S)
        lb_c_time, lb_c_size = time.perf_counter() - t0, du_bytes(lb_materialized)
        print(f"  (C) build={lb_c_time:.1f}s size={human(lb_c_size)}")
        write_stats(load_stats(lb_materialized), lb_native)

        lb_aligned = tmp / "lb_b_aligned"
        t0 = time.perf_counter()
        generic_build_time_aligned_mcap(lb_native, lb_aligned, n_lb, LB_FPS)
        lb_b_time, lb_b_size = time.perf_counter() - t0, du_bytes(lb_aligned)
        print(f"  (B) build={lb_b_time:.1f}s size={human(lb_b_size)}")
        write_stats(load_stats(lb_materialized), lb_aligned)

        # --- XDOF: A/B/C ---
        print("\n" + "=" * 90)
        print("XDOF/ABC-130k (gated)")
        print("=" * 90)
        xdof_cache = tmp / "xdof_cache"
        n_xdof = min(args.xdof_episodes, len(XDOF_EPISODE_IDS))
        print(f"Downloading {n_xdof} full real episodes (gated dataset, terms must already be accepted) ...")
        xdof_raw_paths = [xdof_download_episode(eid, xdof_cache) for eid in XDOF_EPISODE_IDS[:n_xdof]]

        xdof_native = tmp / "xdof_a_native"
        xdof_a_timing = xdof_build_native_gop_mcap(xdof_native, xdof_raw_paths, args.duration, tmp)
        xdof_a_size = du_bytes(xdof_native)
        print(
            f"  (A) trim={xdof_a_timing.trim_s:.1f}s ingest={xdof_a_timing.ingest_s:.1f}s "
            f"meta={xdof_a_timing.meta_s:.1f}s total={xdof_a_timing.total_s:.1f}s size={human(xdof_a_size)}"
        )

        xdof_materialized = tmp / "xdof_c_lerobot"
        t0 = time.perf_counter()
        materialize_mcap_dataset(xdof_native, xdof_materialized, repo_id="bench/xdof-full", tolerance_s=XDOF_TOLERANCE_S)
        xdof_c_time, xdof_c_size = time.perf_counter() - t0, du_bytes(xdof_materialized)
        print(f"  (C) build={xdof_c_time:.1f}s size={human(xdof_c_size)}")
        write_stats(load_stats(xdof_materialized), xdof_native)

        xdof_aligned = tmp / "xdof_b_aligned"
        t0 = time.perf_counter()
        generic_build_time_aligned_mcap(xdof_native, xdof_aligned, n_xdof, XDOF_FPS)
        xdof_b_time, xdof_b_size = time.perf_counter() - t0, du_bytes(xdof_aligned)
        print(f"  (B) build={xdof_b_time:.1f}s size={human(xdof_b_size)}")
        write_stats(load_stats(xdof_materialized), xdof_aligned)

        print("\n" + "=" * 90)
        print("BUILD TIME & SIZE SUMMARY")
        print("=" * 90)
        for label, a_timing, a_s, b_t, b_s, c_t, c_s in [
            ("Labelbox", lb_a_timing, lb_a_size, lb_b_time, lb_b_size, lb_c_time, lb_c_size),
            ("XDOF", xdof_a_timing, xdof_a_size, xdof_b_time, xdof_b_size, xdof_c_time, xdof_c_size),
        ]:
            a_t = a_timing.total_s
            print(
                f"  {label}: A[trim={a_timing.trim_s:5.1f}s ingest={a_timing.ingest_s:5.1f}s meta={a_timing.meta_s:5.1f}s]"
                f"={a_t:7.1f}s/{human(a_s):>9s}  B={b_t:7.1f}s/{human(b_s):>9s}  C={c_t:7.1f}s/{human(c_s):>9s}  (C is {c_t / a_t:.1f}x A)"
            )

        if not args.no_push:
            print("\n" + "=" * 90)
            print("Pushing B and C to your HF Hub namespace (private repos)")
            print("=" * 90)
            for label, b_root, c_root, desc in [
                ("Labelbox", lb_aligned, lb_materialized, f"subset of {LB_SRC_REPO_ID} ({n_lb} episodes, {args.duration}s each; native tabular-codec ingest, no merge)"),
                ("XDOF", xdof_aligned, xdof_materialized, f"subset of {XDOF_REPO_ID} (gated; {n_xdof} episodes, {args.duration}s each; native tabular-codec ingest, no merge)"),
            ]:
                b_repo = push_dataset(b_root, f"read-bench-{label.lower()}-b-aligned", f"Time-aligned mcap, {desc}.")
                c_repo = push_dataset(c_root, f"read-bench-{label.lower()}-c-lerobot", f"Default LeRobot format, {desc}.")
                print(f"  {label} B: https://huggingface.co/datasets/{b_repo}")
                print(f"  {label} C: https://huggingface.co/datasets/{c_repo}")

        print("\n" + "=" * 90)
        print("DATA-FETCH TIMING (shuffled DataLoader, ms/item)")
        print("=" * 90)

        def _safe_fetch(label: str, build_ds, batch_size: int, num_workers: int) -> None:
            import gc

            ds = None
            try:
                ds = build_ds()
                report_fetch(label, run_loader(ds, batch_size, num_workers, 10))
            except Exception as e:  # noqa: BLE001 -- one config's crash must not take down the rest.
                print(f"    {label:28s} batch={batch_size:3d} workers={num_workers}  FAILED: {type(e).__name__}: {str(e)[:200]}")
            finally:
                del ds
                gc.collect()

        # (32, 2) skipped: confirmed (bench_labelbox_full.py) to OOM at this exact
        # combination regardless of dataset -- not what this benchmark is measuring.
        for batch_size, num_workers in ((1, 0), (1, 2), (32, 0)):
            print(f"\n=== batch_size={batch_size}  num_workers={num_workers} ===")
            print("  -- Labelbox --")
            _safe_fetch("LB A (native mcap)", lambda: LeRobotDataset("bench/lb-full", root=lb_native, tolerance_s=LB_TOLERANCE_S, video_backend="pyav"), batch_size, num_workers)
            _safe_fetch("LB B (time-aligned)", lambda: LeRobotDataset("bench/lb-full", root=lb_aligned, tolerance_s=LB_TOLERANCE_S, video_backend="pyav"), batch_size, num_workers)
            _safe_fetch("LB C (LeRobot default)", lambda: LeRobotDataset("bench/lb-full", root=lb_materialized, video_backend="pyav"), batch_size, num_workers)
            print("  -- XDOF --")
            _safe_fetch("XDOF A (native mcap)", lambda: LeRobotDataset("bench/xdof-full", root=xdof_native, tolerance_s=XDOF_TOLERANCE_S, video_backend="pyav"), batch_size, num_workers)
            _safe_fetch("XDOF B (time-aligned)", lambda: LeRobotDataset("bench/xdof-full", root=xdof_aligned, tolerance_s=XDOF_TOLERANCE_S, video_backend="pyav"), batch_size, num_workers)
            _safe_fetch("XDOF C (LeRobot default)", lambda: LeRobotDataset("bench/xdof-full", root=xdof_materialized, video_backend="pyav"), batch_size, num_workers)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
