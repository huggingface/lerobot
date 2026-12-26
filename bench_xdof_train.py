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
# itself) -- same reason as bench_read_labelbox_xdof.py: the native GOP-stream decode +
# tabular-codec work is still uncommitted on the real PR branch. Delete that branch after.
"""XDOF-only benchmark, three parts:

1. A (raw/native mcap) built FRESH -- reports its cost as pre-processing (episode +
   metadata creation, episode layout enforcement: the per-channel time/keyframe index scan
   and the dataset-layout file placement), explicitly NOT as "build time". The duration/topic
   trim pass is excluded from that accounting entirely (confirmed this session: XDOF's raw
   per-episode files are already complete, valid, one-file-per-episode mcaps -- unlike
   Labelbox -- so the trim is pure benchmark-only duration/topic scaffolding, arbitrary
   boundaries, not a real cost the feature or a production ingest would pay).

2. B (time-aligned) and C (LeRobot default) built FRESH too, at the SAME size as A (not
   reused from the prior run's small Hub datasets): a real run confirmed those reused
   datasets had only ~147 frames (vs A's ~300+ at the default --duration), too few for
   batch_size=32 fetches or a 30-step train loop -- both failed with StopIteration (the
   DataLoader iterator isn't recreated once one epoch is exhausted). Building all three
   fresh at a shared, large-enough size avoids that mismatch entirely. Their build times
   ARE measured and reported this time (previously only carried over from an old run).

3. An actual small training loop (tiny conv+MLP policy, real forward/backward/optimizer
   step) run across A/B/C, measuring per-sample throughput in a train-like situation --
   not just DataLoader fetch latency.

    hf jobs uv run --flavor cpu-performance --timeout 90m --secrets HF_TOKEN \\
        bench_xdof_train.py -- --xdof-episodes 1 --duration 30
"""
import argparse
import base64
import shutil
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from mcap.reader import make_reader
from mcap.writer import Writer
from mcap_protobuf.decoder import DecoderFactory

import datasets as hf_datasets
import lerobot.datasets.mcap_convert as mcap_convert_mod
from lerobot.datasets.io_utils import load_info, load_stats, write_episodes, write_info, write_stats, write_tasks
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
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

XDOF_REPO_ID = "XDOF/ABC-130k"
XDOF_TASK_DIR = "erase_the_whiteboard"
XDOF_TASK_TOPIC = "/task"
XDOF_EPISODE_IDS = [
    "0061f465-ee81-48bc-b4ee-e49d453d5049", "00da3629-152a-4589-b928-ce8df0469bd0",
    "01170aff-11ba-42f6-ad12-2dd645fc9111", "01253ab5-f4e6-450c-8d7c-ae2fce53aec2",
    "014fc8d2-4f00-41ad-92de-3099dd31542d", "0161e19f-7266-43df-9e4f-48ec8d7f86b1",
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
STATE_KEYS = [k for k, *_ in XDOF_TABULAR_CHANNELS if k.startswith("observation.state")]
ACTION_KEYS = [k for k, *_ in XDOF_TABULAR_CHANNELS if k.startswith("action")]
VIDEO_KEYS = [k for k, _ in XDOF_VIDEO_CHANNELS]


def du_bytes(path: Path) -> int:
    return int(subprocess.check_output(["du", "-sb", str(path)]).split()[0])


def human(n: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


@dataclass
class BuildTiming:
    """Breakdown of A's wall-clock cost. trim_s is reported but never summed into anything
    labeled "build" -- it's benchmark-only duration/topic staging (arbitrary boundaries,
    confirmed this session not a real production cost for XDOF, whose raw per-episode files
    are already complete and one-file-per-episode). preprocessing_s = ingest_s + meta_s is
    the real, unavoidable cost: ingest_s is the per-channel time/keyframe index scan plus the
    file-copy that places the episode in the dataset's chunked layout ("episode layout
    enforcement"); meta_s is just serializing that already-computed index/layout info to
    info.json/episodes/tasks/topic_map ("metadata creation")."""

    trim_s: float
    ingest_s: float
    meta_s: float

    @property
    def preprocessing_s(self) -> float:
        return self.ingest_s + self.meta_s


def _timed_ingest_mcap_episodes(**kwargs) -> tuple[float, float]:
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
    """Arbitrary duration/topic crop -- benchmark-only staging, not counted as build/
    pre-processing time (timed and reported separately as trim_s, excluded from
    BuildTiming.preprocessing_s)."""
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


def _channel_messages(path: Path, topic: str) -> tuple[np.ndarray, list[bytes]]:
    with open(path, "rb") as f:
        reader = make_reader(f)
        rows = sorted(((m.log_time, m.data) for _s, ch, m in reader.iter_messages(topics=[topic])), key=lambda r: r[0])
    return np.array([t for t, _ in rows], dtype=np.int64), [d for _, d in rows]


def generic_build_time_aligned_mcap(
    native_root: Path, aligned_root: Path, n_episodes: int, fps: int, *, group_by_modality: bool = False
) -> float:
    """"No resampling needed, just copy+rename" B: generalized over whatever stored
    keys/schemas native_root's own meta/info.json declares. Returns build time (this is a
    genuine build, not pre-processing -- the whole point of B is a real, measurable cost
    for comparison against A and C).

    group_by_modality=True switches the write order again, this time per Dyna's "topic
    group chunking" (dyna.co/research/dyna-2-infrastructure#episode-container-mcap-and-
    topic-group-chunking): instead of one single chronological stream across every
    channel (our fix above, which still lets a tabular-heavy chunk drag in video bytes a
    narrow GOP read never needed, or vice versa), video and tabular channels are written
    as two separate chronological streams -- each internally time-major across its own
    channels -- with a forced chunk boundary between them, so a chunk is never shared
    across the two modalities."""
    t0 = time.perf_counter()
    info = load_info(native_root)
    topic_map = load_topic_map(native_root)
    native_meta = LeRobotDatasetMetadata("bench/xdof-b-source", root=native_root)
    stored_keys = [
        k for k in info.features if k not in ("timestamp", "frame_index", "episode_index", "index") and log_time_column(k) in native_meta.episodes.column_names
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
                if "schema_data" in ft:
                    schema_id = writer.register_schema(name=ft["schema_name"], encoding=ft["schema_encoding"], data=base64.b64decode(ft["schema_data"]))
                    message_encoding = ft["schema_encoding"]
                elif ft["dtype"] == "video":
                    schema_id, message_encoding = 0, ft.get("video_codec", "png")
                else:
                    schema_id = writer.register_schema(name=key, encoding="jsonschema", data=channel_schema_json(ft["dtype"], tuple(ft["shape"])))
                    message_encoding = "raw"
                channel_ids[key] = writer.register_channel(topic=topics[key], message_encoding=message_encoding, schema_id=schema_id)

            # Chronological, cross-channel write order -- NOT channel-by-channel. Confirmed
            # via direct profiling (cProfile + a monkeypatched mcap.stream_reader.breakup_chunk)
            # that writing all of one channel's messages consecutively packs each ~1MB chunk
            # with thousands of messages from a SINGLE channel, so a single training sample
            # (which needs ~10 different channels near one timestamp) must decompress several
            # separate, densely single-channel chunks: 7 chunks / 9115 records parsed for one
            # ds[0], vs A's naturally time-interleaved chunks needing only 4 chunks / 1228
            # records for the identical query. Merging all channels by time before writing
            # (same idea as foxglove-sdk PR #1589's write_aligned(), which emits one message
            # per topic per output target before advancing in time) restores the same kind of
            # "a bit of everything near this moment" chunk locality A gets for free from being
            # a real live recording. No resampling, no semantics change -- same messages,
            # same per-channel payloads, just a different order on disk.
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
                    # Force a chunk boundary between modality groups so they never share a
                    # physical chunk -- mirrors Dyna's "the two never share a chunk". No
                    # public Writer API for this; _Writer__finalize_chunk is the library's
                    # own end-of-file flush (see Writer.finish()), called early here instead.
                    # Acceptable for this benchmark prototype; would need a real upstream API
                    # (or raw chunk-boundary control) for production use.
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
    return time.perf_counter() - t0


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
# NEW: train-like throughput -- a tiny conv+MLP policy, real forward/backward/optimizer
# step, measuring per-sample wall-clock throughput (not just DataLoader fetch latency).
# Deliberately tiny (few conv channels, aggressive downsampling) so data-loading cost
# dominates step time -- otherwise identical model compute across A/B/C would wash out
# the very dataloading differences this benchmark exists to compare.
# =====================================================================================


class TinyPolicy(nn.Module):
    """As close to a no-op as a real trainable model gets: a zero-parameter global-average
    pool per camera (no conv, no spatial processing at all) concatenated with state, fed
    through ONE Linear layer to the action vector. The point is a short inference that
    demands high throughput FROM the dataset -- model compute should be negligible next to
    fetch cost, so a measured train-loop time reflects what the dataset can deliver, not
    how fast this architecture is. Still a genuine forward/backward/optimizer.step (real
    autograd + gradient descent through the one Linear layer), so it's still training, not
    just a fetch loop with extra steps."""

    def __init__(self, state_dim: int, action_dim: int, n_cams: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(3 * n_cams + state_dim, action_dim)

    def forward(self, images: list[torch.Tensor], state: torch.Tensor) -> torch.Tensor:
        feats = [self.pool(img).flatten(1) for img in images]
        return self.head(torch.cat([*feats, state], dim=-1))


def run_training(ds, batch_size: int, num_workers: int, n_steps: int) -> list[float]:
    """One optimizer step per batch (MSE against the real recorded action) -- throughput
    (ms/sample) in an actual train-like loop, not just a fetch benchmark."""
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, num_workers=num_workers, shuffle=True, persistent_workers=num_workers > 0
    )
    state_dim = sum(shape[0] for k, _, shape, _ in XDOF_TABULAR_CHANNELS if k in STATE_KEYS)
    action_dim = sum(shape[0] for k, _, shape, _ in XDOF_TABULAR_CHANNELS if k in ACTION_KEYS)
    model = TinyPolicy(state_dim=state_dim, action_dim=action_dim, n_cams=len(VIDEO_KEYS))
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    it = iter(loader)
    next(it)  # warmup: first batch pays worker-startup cost, not representative
    times = []
    for _ in range(n_steps):
        t0 = time.perf_counter()
        batch = next(it)
        bsz = len(batch[STATE_KEYS[0]])
        # .reshape(bsz, -1): a (1,)-shaped feature (e.g. observation.state.left_ee) isn't
        # reliably returned 2D after batching -- confirmed via a real failure
        # ("Tensors must have same number of dimensions: got 2 and 1") against a (6,)-shaped
        # sibling key. Reshaping per key makes concatenation robust regardless of rank.
        state = torch.cat([batch[k].float().reshape(bsz, -1) for k in STATE_KEYS], dim=-1)
        action = torch.cat([batch[k].float().reshape(bsz, -1) for k in ACTION_KEYS], dim=-1)
        images = [batch[k].float() for k in VIDEO_KEYS]
        pred = model(images, state)
        loss = F.mse_loss(pred, action)
        opt.zero_grad()
        loss.backward()
        opt.step()
        times.append((time.perf_counter() - t0) * 1000 / batch_size)
    del it, loader
    return times


def report_train(label: str, times: list[float]) -> None:
    print(f"    {label:28s} mean={statistics.mean(times):7.3f}ms/sample  median={statistics.median(times):7.3f}ms/sample")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xdof-episodes", type=int, default=1, help="XDOF episode count (default 1: avoids the cross-episode camera-resolution mismatch noted in bench_read_labelbox_xdof.py)")
    # Default 30, not 10: confirmed via a real job run that 10s (~300 frames at 30fps) is
    # too few for batch_size=32 fetches (needs ~352) and just barely enough for a 30-step
    # train loop at batch_size=8 (needs 248) -- both B and C, if smaller, hit StopIteration.
    # 30s gives headroom on all three without needing extra downloads (duration only trims
    # how much of the already-fully-downloaded raw episode file is kept).
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--train-steps", type=int, default=30)
    parser.add_argument("--train-batch-size", type=int, default=8)
    # Default 0, not >0: a real HF Jobs run confirmed num_workers>0 hangs indefinitely on the
    # mcap GOP-decode reader (McapDatasetReader's internal ThreadPoolExecutor for GOP-decode
    # futures doesn't survive DataLoader's fork()'d worker processes -- a classic
    # fork-after-thread-pool-creation deadlock, pre-existing in mcap_backend.py, not
    # introduced here). Confirmed: the job sat hung at batch_size=1/num_workers=2 for ~58
    # minutes until its 60m timeout, never reaching the train-throughput section at all.
    # Worth a real fix in mcap_backend.py separately; not attempted in this benchmark script.
    parser.add_argument("--train-workers", type=int, default=0)
    args = parser.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="xdof_train_bench_"))
    try:
        print("=" * 90)
        print("XDOF/ABC-130k (gated)")
        print("=" * 90)
        xdof_cache = tmp / "xdof_cache"
        n_xdof = min(args.xdof_episodes, len(XDOF_EPISODE_IDS))
        print(f"Downloading {n_xdof} full real episode(s) (gated dataset, terms must already be accepted) ...")
        xdof_raw_paths = [xdof_download_episode(eid, xdof_cache) for eid in XDOF_EPISODE_IDS[:n_xdof]]

        xdof_native = tmp / "xdof_a_native"
        timing = xdof_build_native_gop_mcap(xdof_native, xdof_raw_paths, args.duration, tmp)
        xdof_a_size = du_bytes(xdof_native)

        print("\n" + "=" * 90)
        print("A -- PRE-PROCESSING (episode + metadata creation, episode layout enforcement)")
        print("No build time for raw data: only the real, unavoidable costs below are counted.")
        print("=" * 90)
        print(f"  trim (arbitrary duration/topic crop -- excluded, not a real/production cost): {timing.trim_s:.2f}s")
        print(f"  ingest (per-channel time/keyframe index scan + episode-layout file placement): {timing.ingest_s:.2f}s")
        print(f"  meta (info.json/episodes/tasks/topic_map write): {timing.meta_s:.2f}s")
        print(f"  preprocessing total (ingest + meta): {timing.preprocessing_s:.2f}s")
        print(f"  size: {human(xdof_a_size)}")

        xdof_aligned = tmp / "xdof_b_aligned"
        b_build_s = generic_build_time_aligned_mcap(xdof_native, xdof_aligned, n_xdof, XDOF_FPS)
        xdof_b_size = du_bytes(xdof_aligned)

        xdof_dyna = tmp / "xdof_d_dyna"
        d_build_s = generic_build_time_aligned_mcap(
            xdof_native, xdof_dyna, n_xdof, XDOF_FPS, group_by_modality=True
        )
        xdof_d_size = du_bytes(xdof_dyna)

        xdof_materialized = tmp / "xdof_c_lerobot"
        t0 = time.perf_counter()
        materialize_mcap_dataset(xdof_native, xdof_materialized, repo_id="bench/xdof-full", tolerance_s=XDOF_TOLERANCE_S)
        c_build_s = time.perf_counter() - t0
        xdof_c_size = du_bytes(xdof_materialized)
        write_stats(load_stats(xdof_materialized), xdof_native)
        write_stats(load_stats(xdof_materialized), xdof_aligned)
        write_stats(load_stats(xdof_materialized), xdof_dyna)

        print("\n" + "=" * 90)
        print("B, D, C -- BUILD TIME (genuine builds, same size as A -- not pre-processing)")
        print("=" * 90)
        print(f"  B (time-aligned): build={b_build_s:.2f}s size={human(xdof_b_size)}")
        print(f"  D (Dyna topic-grouped): build={d_build_s:.2f}s size={human(xdof_d_size)}")
        print(f"  C (LeRobot default): build={c_build_s:.2f}s size={human(xdof_c_size)}")

        # Each entry is a BUILDER, not a built dataset: McapDatasetReader keeps a
        # _GopFrameLRU decoded-frame cache per instance (mcap_backend.py:101-133), and a
        # real run showed A's train-throughput numbers were dramatically faster than its
        # own batch=1 fetch numbers -- traced to this benchmark reusing ONE dataset/reader
        # instance (and its warmed-up cache) across every test section. Calling the builder
        # fresh immediately before EACH test gives every test a genuinely empty cache
        # (__init__ always allocates a new _GopFrameLRU), so no test benefits from a
        # previous test's warm-up. Within one test's own run (consecutive steps/batches),
        # the cache still legitimately warms up -- that's real, intended behavior for an
        # actual training loop; only CROSS-test leakage is what's being eliminated here.
        builders: dict[str, object] = {
            "A (native mcap)": lambda: LeRobotDataset("bench/xdof-full", root=xdof_native, tolerance_s=XDOF_TOLERANCE_S, video_backend="pyav"),
            "B (time-aligned)": lambda: LeRobotDataset("bench/xdof-full", root=xdof_aligned, tolerance_s=XDOF_TOLERANCE_S, video_backend="pyav"),
            "D (Dyna topic-grouped)": lambda: LeRobotDataset("bench/xdof-full", root=xdof_dyna, tolerance_s=XDOF_TOLERANCE_S, video_backend="pyav"),
            "C (LeRobot default)": lambda: LeRobotDataset("bench/xdof-full", root=xdof_materialized, video_backend="pyav"),
        }

        print("\n" + "=" * 90)
        print("DATA-FETCH TIMING (shuffled DataLoader, ms/item, cold cache per test)")
        print("=" * 90)
        # (1, 2) dropped: confirmed via a real job run to hang indefinitely (same
        # fork-after-thread-pool-creation hazard noted above for --train-workers), not a
        # fluke -- burned a full 60m timeout without ever reaching the next config.
        for batch_size, num_workers in ((1, 0), (32, 0)):
            print(f"\n=== batch_size={batch_size}  num_workers={num_workers} ===")
            for label, build in builders.items():
                try:
                    report_fetch(label, run_loader(build(), batch_size, num_workers, 10))
                except Exception as e:  # noqa: BLE001
                    print(f"    {label:28s} FAILED: {type(e).__name__}: {str(e)[:200]}")

        print("\n" + "=" * 90)
        print(f"TRAIN-LIKE THROUGHPUT (minimal-compute policy, real forward/backward/optimizer.step, batch_size={args.train_batch_size} workers={args.train_workers}, cold cache per test)")
        print("=" * 90)
        for label, build in builders.items():
            try:
                report_train(label, run_training(build(), args.train_batch_size, args.train_workers, args.train_steps))
            except Exception as e:  # noqa: BLE001
                print(f"    {label:28s} FAILED: {type(e).__name__}: {str(e)[:200]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
