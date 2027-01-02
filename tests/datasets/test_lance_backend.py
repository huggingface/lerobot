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
"""Lance storage backend: LeRobotDataset over a Lance root must return the same
items as over the default parquet/mp4 layout, through the same public class."""

import importlib
import json
import pickle
import shutil
import weakref
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")
pytest.importorskip("lancedb")
pytest.importorskip("lerobot_lancedb", reason="lerobot-lancedb converts the test fixtures")

import lancedb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot_lancedb.convert import convert

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import lance_backend, lance_utils
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.dataset_reader import DatasetReader
from lerobot.datasets.dataset_tools import recompute_stats
from lerobot.datasets.factory import make_dataset, make_train_eval_datasets
from lerobot.datasets.io_utils import load_stats
from lerobot.datasets.lance_backend import (
    HubRateLimitError,
    LanceDatasetReader,
    _EpisodeSubsetIndexMapping,
    _unpack_list_column,
    lance_mp_context,
)
from lerobot.datasets.language import (
    LANGUAGE_COLUMNS,
    language_events_arrow_type,
    language_feature_info,
    language_persistent_arrow_type,
)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.storage import localize_remote_root
from lerobot.datasets.video_utils import FrameTimestampError
from lerobot.policies.factory import make_policy_config
from lerobot.scripts.lerobot_edit_dataset import (
    EditDatasetConfig,
    RecomputeStatsConfig,
    handle_recompute_stats,
)
from lerobot.utils import import_utils
from lerobot.utils.constants import LANGUAGE_EVENTS, LANGUAGE_PERSISTENT
from tests.fixtures.constants import (
    DEFAULT_FPS,
    DUMMY_CAMERA_FEATURES_WITH_DEPTH,
    DUMMY_REPO_ID,
)
from tests.utils import require_torchcodec

pytestmark = pytest.mark.dataset


def _storage_type(dtype: pa.DataType) -> pa.DataType:
    """Extension type -> its storage type (pa.array can't build extension values directly)."""
    if isinstance(dtype, pa.BaseExtensionType):
        return _storage_type(dtype.storage_type)
    if pa.types.is_list(dtype):
        return pa.list_(_storage_type(dtype.value_type))
    if pa.types.is_large_list(dtype):
        return pa.large_list(_storage_type(dtype.value_type))
    if pa.types.is_struct(dtype):
        return pa.struct([field.with_type(_storage_type(field.type)) for field in dtype])
    return dtype


@pytest.fixture
def dataset_roots(tmp_path, lerobot_dataset_factory) -> tuple[Path, Path]:
    src_root = tmp_path / "src"
    lerobot_dataset_factory(
        root=src_root, total_episodes=3, total_frames=90, use_videos=False, camera_features={}
    )
    lance_root = tmp_path / "lance"
    convert(lance_root, root=src_root)
    return src_root, lance_root


@pytest.fixture
def remote_lance_dataset(dataset_roots, tmp_path, monkeypatch) -> tuple[LeRobotDataset, str, Callable]:
    """A Lance dataset addressed by an hf:// root, backed by a local connection during setup."""
    _, lance_root = dataset_roots
    remote_root = f"hf://datasets/{DUMMY_REPO_ID}"
    local_connect = lancedb.connect

    def connect_local(uri, **kwargs):
        assert uri in (remote_root, str(lance_root))
        return local_connect(str(lance_root), **kwargs)

    monkeypatch.setattr(lance_utils, "HF_LEROBOT_HOME", tmp_path / "cache")
    monkeypatch.setattr(lancedb, "connect", connect_local)
    return LeRobotDataset(DUMMY_REPO_ID, root=remote_root), remote_root, connect_local


def assert_items_equal(actual: dict, expected: dict, atol: float = 0.0) -> None:
    assert set(actual) == set(expected)
    for key, expected_val in expected.items():
        if isinstance(expected_val, str):
            assert actual[key] == expected_val, key
        else:
            assert actual[key].dtype == expected_val.dtype, key
            assert actual[key].shape == expected_val.shape, key
            torch.testing.assert_close(actual[key], expected_val, rtol=0, atol=atol, msg=key)


class _ImportlibProxy:
    """``importlib`` with selected lookups replaced; every other attribute stays real.

    Tests replace only the lookup they exercise, so unrelated callers such as
    :func:`lerobot.utils.import_utils.require_package` keep ``importlib.metadata``.
    """

    def __init__(self, **overrides: object) -> None:
        self._overrides = overrides

    def __getattr__(self, name: str) -> object:
        if name in self._overrides:
            return self._overrides[name]
        return getattr(importlib, name)


class _FakeRGBDecoder:
    metadata = SimpleNamespace(average_fps=10.0)

    def __init__(self):
        self.calls = []

    def get_frames_at(self, indices):
        self.calls.append(indices)
        return SimpleNamespace(
            data=torch.stack([torch.full((3, 2, 2), index, dtype=torch.uint8) for index in indices]),
            pts_seconds=torch.tensor(indices, dtype=torch.float64) / self.metadata.average_fps,
        )


def _depth_decode_reader(
    file_key: tuple[str, int, int], shape: tuple[int, int, int] = (2, 2, 1)
) -> tuple[LanceDatasetReader, list[list[float]]]:
    reader = LanceDatasetReader.__new__(LanceDatasetReader)
    reader.meta = SimpleNamespace(fps=10, features={file_key[0]: {"shape": shape}})
    reader.tolerance_s = 1e-4
    calls: list[list[float]] = []

    def decode_depth_frames(source, timestamps: list[float], key: tuple) -> torch.Tensor:
        calls.append(timestamps)
        return torch.tensor(timestamps, dtype=torch.float32).reshape(-1, 1, 1, 1)

    reader._decode_depth_frames = decode_depth_frames
    return reader, calls


def test_tabular_parity(dataset_roots):
    src_root, lance_root = dataset_roots
    upstream = LeRobotDataset(DUMMY_REPO_ID, root=src_root)
    lance_ds = LeRobotDataset(DUMMY_REPO_ID, root=lance_root)
    assert isinstance(lance_ds.reader, LanceDatasetReader)
    assert len(lance_ds) == len(upstream)
    for idx in [0, len(upstream) // 2, len(upstream) - 1]:
        assert_items_equal(lance_ds[idx], upstream[idx])

    # delta windows: first/last frames of an episode exercise clamping + pads
    fps = upstream.meta.fps
    delta_timestamps = {"state": [-2 / fps, -1 / fps, 0.0], "action": [0.0, 1 / fps, 2 / fps, 3 / fps]}
    upstream_d = LeRobotDataset(DUMMY_REPO_ID, root=src_root, delta_timestamps=delta_timestamps)
    lance_d = LeRobotDataset(DUMMY_REPO_ID, root=lance_root, delta_timestamps=delta_timestamps)
    ep_start = int(upstream_d.meta.episodes[1]["dataset_from_index"])
    ep_end = int(upstream_d.meta.episodes[1]["dataset_to_index"])
    for idx in [ep_start, ep_start + 5, ep_end - 1]:
        expected = upstream_d[idx]
        actual = lance_d[idx]
        assert actual["pad.time.state"].any() == expected["pad.time.state"].any()
        assert_items_equal(actual, expected)

    # batched fetch must equal singles (duplicates included)
    indices = [3, 3, 17, 55]
    for idx, item in zip(indices, lance_ds.__getitems__(indices), strict=True):
        assert_items_equal(item, lance_ds[idx])

    # negative indexing mirrors upstream; out-of-range raises
    assert_items_equal(lance_ds[-1], upstream[-1])
    with pytest.raises(IndexError):
        lance_ds[len(lance_ds)]

    # out-of-range episode indices are dropped (same resolve_episode_indices helper);
    # an all-invalid selection errors on both readers rather than wrapping around
    with pytest.raises(ValueError):
        LeRobotDataset(DUMMY_REPO_ID, root=src_root, episodes=[-1])[0]
    with pytest.raises(ValueError, match="None of the requested episodes"):
        LeRobotDataset(DUMMY_REPO_ID, root=lance_root, episodes=[-1])
    upstream_m = LeRobotDataset(DUMMY_REPO_ID, root=src_root, episodes=[-1, 1])
    lance_m = LeRobotDataset(DUMMY_REPO_ID, root=lance_root, episodes=[-1, 1])
    assert len(lance_m) == len(upstream_m)
    assert lance_m.num_episodes == upstream_m.num_episodes
    assert lance_m.episodes == [1]
    assert_items_equal(lance_m[0], upstream_m[0])

    # episode subset: relative/absolute mapping mirrors upstream
    upstream_s = LeRobotDataset(DUMMY_REPO_ID, root=src_root, episodes=[1])
    lance_s = LeRobotDataset(DUMMY_REPO_ID, root=lance_root, episodes=[1])
    assert len(lance_s) == len(upstream_s)
    assert lance_s.num_episodes == upstream_s.num_episodes
    assert isinstance(lance_s.absolute_to_relative_idx, _EpisodeSubsetIndexMapping)
    assert lance_s.absolute_to_relative_idx == upstream_s.absolute_to_relative_idx
    for idx in [0, len(upstream_s) - 1]:
        assert_items_equal(lance_s[idx], upstream_s[idx])

    # unordered episodes list: user order kept on .episodes, row order mirrors upstream
    upstream_u = LeRobotDataset(DUMMY_REPO_ID, root=src_root, episodes=[1, 0])
    lance_u = LeRobotDataset(DUMMY_REPO_ID, root=lance_root, episodes=[1, 0])
    assert lance_u.episodes == upstream_u.episodes == [1, 0]
    for idx in [0, len(upstream_u) // 2, len(upstream_u) - 1]:
        assert_items_equal(lance_u[idx], upstream_u[idx])

    # duplicate episodes: each served once, mirroring upstream's parquet isin() filter
    upstream_dup = LeRobotDataset(DUMMY_REPO_ID, root=src_root, episodes=[1, 1])
    lance_dup = LeRobotDataset(DUMMY_REPO_ID, root=lance_root, episodes=[1, 1])
    assert len(lance_dup) == len(upstream_dup) == len(upstream_s)
    assert lance_dup.absolute_to_relative_idx == upstream_dup.absolute_to_relative_idx
    for idx in [0, len(upstream_dup) - 1]:
        assert_items_equal(lance_dup[idx], upstream_dup[idx])

    # close() releases pools/handles; the next read reopens
    lance_ds.reader.close()
    assert_items_equal(lance_ds[0], upstream[0])


@pytest.fixture
def video_dataset_roots(tmp_path, lerobot_dataset_factory) -> tuple[Path, Path]:
    src_root = tmp_path / "src_video"
    lerobot_dataset_factory(
        root=src_root,
        total_episodes=2,
        total_frames=40,
        use_videos=True,
        camera_features=DUMMY_CAMERA_FEATURES_WITH_DEPTH,
    )
    lance_root = tmp_path / "lance_video"
    convert(lance_root, root=src_root)
    return src_root, lance_root


@require_torchcodec
def test_video_parity(video_dataset_roots):
    src_root, lance_root = video_dataset_roots
    upstream = LeRobotDataset(DUMMY_REPO_ID, root=src_root, video_backend="torchcodec")
    lance_ds = LeRobotDataset(DUMMY_REPO_ID, root=lance_root)
    for idx in [0, len(upstream) // 2, len(upstream) - 1]:
        assert_items_equal(lance_ds[idx], upstream[idx])

    # depth maps ride the same fixture (static items covered by the compare above)
    assert upstream.meta.depth_keys

    fps = upstream.meta.fps
    video_key = upstream.meta.video_keys[0]
    depth_key = upstream.meta.depth_keys[0]
    # delta windows over both an rgb and a depth camera in one shot
    delta_timestamps = {
        video_key: [-1 / fps, 0.0, 1 / fps],
        depth_key: [-1 / fps, 0.0, 1 / fps],
        "action": [0.0, 1 / fps],
    }
    upstream_d = LeRobotDataset(
        DUMMY_REPO_ID, root=src_root, delta_timestamps=delta_timestamps, video_backend="torchcodec"
    )
    lance_d = LeRobotDataset(DUMMY_REPO_ID, root=lance_root, delta_timestamps=delta_timestamps)
    ep_start = int(upstream_d.meta.episodes[1]["dataset_from_index"])
    for idx in [0, ep_start - 1, ep_start]:
        expected = upstream_d[idx]
        actual = lance_d[idx]
        assert actual[f"pad.time.{video_key}"].tolist() == expected[f"pad.time.{video_key}"].tolist()
        assert_items_equal(actual, expected)

    # Batched depth windows share a PyAV open/seek but must remain identical to
    # individual reads, including duplicate and adjacent sample indices.
    indices = [3, 4, 4, 5]
    for idx, item in zip(indices, lance_d.__getitems__(indices), strict=True):
        assert_items_equal(item, lance_d[idx])

    # one-element window: squeeze semantics must match upstream's shape
    single = {video_key: [0.0]}
    upstream_1 = LeRobotDataset(
        DUMMY_REPO_ID, root=src_root, delta_timestamps=single, video_backend="torchcodec"
    )
    lance_1 = LeRobotDataset(DUMMY_REPO_ID, root=lance_root, delta_timestamps=single)
    for idx in [0, len(upstream_1) - 1]:
        assert_items_equal(lance_1[idx], upstream_1[idx])

    # return_uint8: raw frames, no normalization
    lance_u8 = LeRobotDataset(DUMMY_REPO_ID, root=lance_root, return_uint8=True)
    item = lance_u8[0]
    assert item[video_key].dtype == torch.uint8

    # A real TorchCodec batch must remain byte-identical to individual reads,
    # including duplicate and adjacent sample indices.
    indices = [3, 3, 17, 18]
    for idx, item in zip(indices, lance_u8.__getitems__(indices), strict=True):
        assert_items_equal(item, lance_u8[idx])


# TorchCodec and PyAV both decode through libavcodec. The same MP4 maps to the same
# rgb24 pixels on one FFmpeg build; another build may differ by float rounding of the
# integer RGB conversion, so allow 1e-6 (0.00026 of one uint8 level). Frame-selection
# or normalization bugs are orders of magnitude larger.
_DECODE_ATOL = 1e-6


@require_torchcodec
def test_pyav_video_backend_matches_torchcodec(video_dataset_roots):
    src_root, lance_root = video_dataset_roots
    # Raw uint8 frames keep TorchCodec's dtype and values.
    torchcodec_u8 = LeRobotDataset(
        DUMMY_REPO_ID, root=src_root, video_backend="torchcodec", return_uint8=True
    )
    pyav_u8 = LeRobotDataset(DUMMY_REPO_ID, root=lance_root, video_backend="pyav", return_uint8=True)
    for idx in [0, len(torchcodec_u8) - 1]:
        assert_items_equal(pyav_u8[idx], torchcodec_u8[idx])

    # Delta windows keep frame selection, order and padding on the PyAV path.
    fps = torchcodec_u8.meta.fps
    delta_timestamps = {key: [-1 / fps, 0.0, 1 / fps] for key in torchcodec_u8.meta.video_keys}
    torchcodec_d = LeRobotDataset(
        DUMMY_REPO_ID, root=src_root, video_backend="torchcodec", delta_timestamps=delta_timestamps
    )
    pyav_d = LeRobotDataset(
        DUMMY_REPO_ID, root=lance_root, video_backend="pyav", delta_timestamps=delta_timestamps
    )
    ep_start = int(torchcodec_d.meta.episodes[1]["dataset_from_index"])
    for idx in [0, ep_start - 1, ep_start]:
        assert_items_equal(pyav_d[idx], torchcodec_d[idx], atol=_DECODE_ATOL)


def test_pyav_video_backend_decodes_blob_without_torchcodec(video_dataset_roots, monkeypatch):
    src_root, lance_root = video_dataset_roots
    monkeypatch.setattr(
        lance_backend,
        "is_torchcodec_available",
        lambda: pytest.fail("an explicit pyav backend must not probe TorchCodec"),
    )

    rgb_pyav_calls = []
    real_decode = lance_backend.decode_video_frames_pyav

    def decode(source, timestamps, tolerance_s, **kwargs):
        if not kwargs.get("is_depth", False):
            rgb_pyav_calls.append(timestamps)
        return real_decode(source, timestamps, tolerance_s, **kwargs)

    monkeypatch.setattr(lance_backend, "decode_video_frames_pyav", decode)

    expected = LeRobotDataset(DUMMY_REPO_ID, root=src_root, video_backend="pyav")[0]
    dataset = LeRobotDataset(DUMMY_REPO_ID, root=lance_root, video_backend="pyav")
    assert_items_equal(dataset[0], expected)
    assert rgb_pyav_calls, "RGB frames must decode from the Lance blob through PyAV"


@pytest.mark.parametrize("torchcodec_state", ["not_installed", "ffmpeg_missing"])
def test_default_video_backend_falls_back_to_pyav(video_dataset_roots, monkeypatch, torchcodec_state):
    _, lance_root = video_dataset_roots
    real_import_module = importlib.import_module

    def find_spec(name, *args, **kwargs):
        if name == "torchcodec":
            return object() if torchcodec_state == "ffmpeg_missing" else None
        return importlib.util.find_spec(name, *args, **kwargs)

    def import_module(name, *args, **kwargs):
        # A TorchCodec that imports but cannot dlopen the FFmpeg shared libraries.
        if name == "torchcodec._core":
            raise OSError("libavcodec.so.61: cannot open shared object file")
        return real_import_module(name, *args, **kwargs)

    monkeypatch.setattr(
        import_utils,
        "importlib",
        _ImportlibProxy(util=SimpleNamespace(find_spec=find_spec), import_module=import_module),
    )

    dataset = LeRobotDataset(DUMMY_REPO_ID, root=lance_root)
    assert dataset.reader._video_backend == "pyav"


def test_pyav_reader_decodes_blob_ranges_without_prefetch(video_dataset_roots, monkeypatch):
    src_root, lance_root = video_dataset_roots
    expected = LeRobotDataset(DUMMY_REPO_ID, root=src_root, video_backend="pyav")[0]
    # A remote root may miss the byte-window prefetch entirely: PyAV must fetch the
    # moov box, keyframe and packets through the blob's ranged reads.
    monkeypatch.setattr(LanceDatasetReader, "_fetch_spans", lambda self, spans_by_key, sources: None)

    dataset = LeRobotDataset(DUMMY_REPO_ID, root=lance_root, video_backend="pyav")
    assert_items_equal(dataset[0], expected)


def test_explicit_torchcodec_that_cannot_load_fails_at_open(video_dataset_roots, monkeypatch):
    _, lance_root = video_dataset_roots
    monkeypatch.setattr(lance_backend, "is_torchcodec_available", lambda: False)
    with pytest.raises(ImportError, match="video_backend='pyav'"):
        LeRobotDataset(DUMMY_REPO_ID, root=lance_root, video_backend="torchcodec")


@pytest.mark.parametrize(
    ("shape", "bytes_per_value", "expected_frames"),
    [
        pytest.param((1024, 1024, 3), 1, 21, id="rgb-uint8"),
        pytest.param((1024, 1024, 3), 5, 4, id="rgb-float32"),
        pytest.param((720, 1280, 1), 8, 9, id="depth"),
        pytest.param((2, 2, 1), 8, 64, id="frame-cap"),
        pytest.param((4096, 4096, 3), 5, 1, id="oversized-frame"),
        pytest.param(None, 8, 64, id="unknown-shape"),
    ],
)
def test_decode_frame_limit(
    shape: tuple[int, ...] | None, bytes_per_value: int, expected_frames: int
) -> None:
    assert (
        lance_backend._decode_frame_limit(
            shape, max_frames=64, max_bytes=64 << 20, bytes_per_value=bytes_per_value
        )
        == expected_frames
    )


def test_rgb_batch_decode_deduplicates_overlapping_frames():
    file_key = ("observation.images.camera", 0, 0)
    file_requests = [
        (0, [0.1, 0.2, 0.2]),
        (1, [0.2, 0.3]),
        (2, [0.3]),
    ]

    decoder = _FakeRGBDecoder()
    reader = LanceDatasetReader.__new__(LanceDatasetReader)
    reader.meta = SimpleNamespace(depth_keys=[], features={file_key[0]: {"shape": (2, 2, 3)}})
    reader.return_uint8 = True
    reader.tolerance_s = 1e-4
    reader._video_backend = "torchcodec"
    reader._build_video_requests = lambda *args: {file_key: file_requests}

    with ThreadPoolExecutor(max_workers=1) as reader._decode_pool:
        decoded = reader._decode_videos([{}, {}, {}], {"timestamp": []}, {}, {file_key: (decoder, None)})

    assert decoder.calls == [[1, 2, 3]]
    assert decoded[0][file_key[0]][:, 0, 0, 0].tolist() == [1, 2, 2]
    assert decoded[1][file_key[0]][:, 0, 0, 0].tolist() == [2, 3]
    assert decoded[2][file_key[0]][0, 0, 0].item() == 3


def test_rgb_batch_decode_limits_and_releases_chunks():
    file_key = ("observation.images.camera", 0, 0)
    max_frames = lance_backend._RGB_DECODE_MAX_FRAMES
    file_requests = [
        (0, [index / 10 for index in range(max_frames)]),
        (1, [index / 10 for index in range(max_frames, 2 * max_frames + 5)]),
    ]

    class Decoder(_FakeRGBDecoder):
        def __init__(self):
            super().__init__()
            self.previous_data = None

        def get_frames_at(self, indices):
            if self.previous_data is not None:
                assert self.previous_data() is None
            batch = super().get_frames_at(indices)
            self.previous_data = weakref.ref(batch.data)
            return batch

    decoder = Decoder()
    reader = LanceDatasetReader.__new__(LanceDatasetReader)
    reader.meta = SimpleNamespace(depth_keys=[], features={file_key[0]: {"shape": (2, 2, 3)}})
    reader.return_uint8 = True
    reader.tolerance_s = 1e-4
    reader._video_backend = "torchcodec"
    reader._build_video_requests = lambda *args: {file_key: file_requests}

    with ThreadPoolExecutor(max_workers=1) as reader._decode_pool:
        decoded = reader._decode_videos([{}, {}], {"timestamp": []}, {}, {file_key: (decoder, None)})

    assert decoder.calls == [
        list(range(max_frames)),
        list(range(max_frames, 2 * max_frames)),
        list(range(2 * max_frames, 2 * max_frames + 5)),
    ]
    assert decoded[0][file_key[0]][:, 0, 0, 0].tolist() == list(range(max_frames))
    assert decoded[1][file_key[0]][:, 0, 0, 0].tolist() == list(range(max_frames, 2 * max_frames + 5))


def test_rgb_batch_decode_rejects_bad_pts_after_chunk_scatter():
    file_key = ("observation.images.camera", 0, 0)
    max_frames = lance_backend._RGB_DECODE_MAX_FRAMES
    file_requests = [
        (0, [index / 10 for index in range(max_frames)]),
        (1, [index / 10 for index in range(max_frames, max_frames + 5)]),
    ]

    class Decoder(_FakeRGBDecoder):
        def get_frames_at(self, indices):
            batch = super().get_frames_at(indices)
            if indices[0] >= max_frames:
                batch.pts_seconds[-1] += 2e-4
            return batch

    decoder = Decoder()
    reader = LanceDatasetReader.__new__(LanceDatasetReader)
    reader.meta = SimpleNamespace(depth_keys=[], features={file_key[0]: {"shape": (2, 2, 3)}})
    reader.return_uint8 = True
    reader.tolerance_s = 1e-4
    reader._video_backend = "torchcodec"
    reader._build_video_requests = lambda *args: {file_key: file_requests}

    with (
        ThreadPoolExecutor(max_workers=1) as reader._decode_pool,
        pytest.raises(FrameTimestampError, match="chunk 0, file 0"),
    ):
        reader._decode_videos([{}, {}], {"timestamp": []}, {}, {file_key: (decoder, None)})

    assert decoder.calls == [list(range(max_frames)), list(range(max_frames, max_frames + 5))]


def test_rgb_batch_decode_respects_byte_limit_for_float_output():
    file_key = ("observation.images.camera", 0, 0)
    file_requests = [
        (0, [index / 10 for index in range(4)]),
        (1, [index / 10 for index in range(3, 7)]),
    ]

    decoder = _FakeRGBDecoder()
    reader = LanceDatasetReader.__new__(LanceDatasetReader)
    reader.meta = SimpleNamespace(depth_keys=[], features={file_key[0]: {"shape": (1024, 1024, 3)}})
    reader.return_uint8 = False
    reader.tolerance_s = 1e-4
    reader._video_backend = "torchcodec"
    reader._build_video_requests = lambda *args: {file_key: file_requests}

    with ThreadPoolExecutor(max_workers=1) as reader._decode_pool:
        decoded = reader._decode_videos([{}, {}], {"timestamp": []}, {}, {file_key: (decoder, None)})

    # At 1024x1024, each normalized frame temporarily occupies 3 MiB of decoder
    # uint8 storage plus 12 MiB of float32 output, so the 64 MiB budget permits four.
    assert decoder.calls == [list(range(4)), list(range(4, 7))]
    torch.testing.assert_close(
        decoded[0][file_key[0]][:, 0, 0, 0], torch.arange(4, dtype=torch.float32) / 255
    )
    torch.testing.assert_close(
        decoded[1][file_key[0]][:, 0, 0, 0], torch.arange(3, 7, dtype=torch.float32) / 255
    )


def test_rgb_single_request_keeps_direct_decode_result():
    file_key = ("observation.images.camera", 0, 0)
    batch_data = torch.arange(24, dtype=torch.uint8).reshape(2, 3, 2, 2)

    class Decoder:
        metadata = SimpleNamespace(average_fps=10.0)

        def get_frames_at(self, indices):
            assert indices == [1, 2]
            return SimpleNamespace(data=batch_data, pts_seconds=torch.tensor([0.1, 0.2]))

    reader = LanceDatasetReader.__new__(LanceDatasetReader)
    reader.meta = SimpleNamespace(depth_keys=[], features={file_key[0]: {"shape": (2, 2, 3)}})
    reader.return_uint8 = True
    reader.tolerance_s = 1e-4
    reader._video_backend = "torchcodec"
    reader._build_video_requests = lambda *args: {file_key: [(0, [0.1, 0.2])]}

    with ThreadPoolExecutor(max_workers=1) as reader._decode_pool:
        decoded = reader._decode_videos([{}], {"timestamp": []}, {}, {file_key: (Decoder(), None)})

    assert decoded[0][file_key[0]].data_ptr() == batch_data.data_ptr()


def test_depth_batch_decode_merges_nearby_windows() -> None:
    file_key = ("observation.images.depth", 0, 0)
    file_requests = [
        (0, [0.2, 0.1, 0.2, 0.0]),
        (1, [0.1, 0.2, 0.3]),
        (2, [5.0]),
    ]
    reader, calls = _depth_decode_reader(file_key)
    decoded = dict(reader._decode_depth_file_requests(None, file_requests, file_key))

    assert calls == [[0.0, 0.1, 0.2, 0.3], [5.0]]
    # The shared decode must preserve each window's original order and duplicates.
    torch.testing.assert_close(decoded[0][:, 0, 0, 0], torch.tensor([0.2, 0.1, 0.2, 0.0]))
    torch.testing.assert_close(decoded[1][:, 0, 0, 0], torch.tensor([0.1, 0.2, 0.3]))
    torch.testing.assert_close(decoded[2], torch.full((1, 1, 1), 5.0))


@pytest.mark.parametrize(
    ("shape", "max_frames"),
    [
        pytest.param((720, 1280, 1), 9, id="byte-cap"),
        pytest.param((2, 2, 1), 64, id="frame-cap"),
    ],
)
def test_depth_batch_decode_limits_merged_span(shape: tuple[int, int, int], max_frames: int) -> None:
    file_key = ("observation.images.depth", 0, 0)
    file_requests = [(index, [index / 10]) for index in range(max_frames + 6)]
    reader, calls = _depth_decode_reader(file_key, shape)
    decoded = dict(reader._decode_depth_file_requests(None, file_requests, file_key))

    assert len(calls) == 2  # Nearby requests still merge while respecting the limit.
    # Requests lie on the 10 FPS grid, so rounding measures span without testing
    # the implementation's floating-point ceiling or exact partition boundary.
    assert all(round((max(timestamps) - min(timestamps)) * 10) + 1 <= max_frames for timestamps in calls)
    assert set(decoded) == set(range(max_frames + 6))
    for sample_idx, timestamps in file_requests:
        torch.testing.assert_close(decoded[sample_idx], torch.tensor(timestamps).reshape(1, 1, 1))


def test_remote_metadata_rate_limit_surfaces_lerobot_error(tmp_path, monkeypatch):
    remote_root = f"hf://datasets/{DUMMY_REPO_ID}"
    original = OSError("failed to open 'meta': RateLimited (persistent) at open")

    class _RateLimitedDB:
        def open_table(self, table_name):
            raise original

    monkeypatch.setattr(lance_utils, "HF_LEROBOT_HOME", tmp_path / "cache")
    monkeypatch.setattr(lancedb, "connect", lambda *args, **kwargs: _RateLimitedDB())

    with pytest.raises(HubRateLimitError) as excinfo:
        LeRobotDataset(DUMMY_REPO_ID, root=remote_root)

    error = excinfo.value
    assert error.__cause__ is original
    assert error.repo_id == DUMMY_REPO_ID
    assert DUMMY_REPO_ID in str(error)
    assert "HF_TOKEN" in str(error)
    assert "hf auth login" in str(error)

    restored = pickle.loads(pickle.dumps(error))
    assert isinstance(restored, HubRateLimitError)
    assert restored.repo_id == error.repo_id
    assert restored.uri == error.uri
    assert str(restored) == str(error)

    # The same Lance marker under a non-Hub root keeps its original error.
    with pytest.raises(OSError) as excinfo:
        LeRobotDataset(DUMMY_REPO_ID, root="s3://test-bucket/dataset")
    assert excinfo.value is original


def test_hub_bucket_rate_limit_during_meta_version_probe(monkeypatch):
    root = f"hf://buckets/{DUMMY_REPO_ID}"
    cause = OSError("RateLimited (temporary) at version lookup")

    class RateLimitedTable:
        @property
        def version(self) -> int:
            raise cause

    db = SimpleNamespace(open_table=lambda name: RateLimitedTable())
    monkeypatch.setattr(lancedb, "connect", lambda *args, **kwargs: db)

    with pytest.raises(HubRateLimitError) as excinfo:
        localize_remote_root(None, root, token=False)
    assert excinfo.value.__cause__ is cause
    assert excinfo.value.repo_id == DUMMY_REPO_ID
    assert excinfo.value.uri == root


def test_remote_reader_rate_limit_surfaces_lerobot_error(remote_lance_dataset, monkeypatch):
    dataset, remote_root, connect_local = remote_lance_dataset
    assert dataset.reader._db_uri == remote_root

    original = OSError("failed to open 'frames.lance': RateLimited (persistent) at open")

    def connect_rate_limited(uri, **kwargs):
        raise original

    monkeypatch.setattr(lancedb, "connect", connect_rate_limited)
    with pytest.raises(HubRateLimitError) as excinfo:
        dataset[0]
    assert excinfo.value.__cause__ is original
    assert dataset.reader._frames_perm is None

    # The failed open published nothing, so the reader retries cleanly once the Hub recovers.
    monkeypatch.setattr(lancedb, "connect", connect_local)
    original_fetch = LanceDatasetReader._fetch_rows

    # A bare 429 is not Lance's OpenDAL rate-limit kind and must keep its type.
    unrelated = OSError("HTTP 429 Too Many Requests")

    def fetch_unrelated(self, rows):
        raise unrelated

    monkeypatch.setattr(LanceDatasetReader, "_fetch_rows", fetch_unrelated)
    with pytest.raises(OSError) as excinfo:
        dataset[0]
    assert excinfo.value is unrelated

    rate_limited = OSError("failed to read rows: RateLimited (persistent) at read")

    def fetch_rate_limited(self, rows):
        raise rate_limited

    monkeypatch.setattr(LanceDatasetReader, "_fetch_rows", fetch_rate_limited)
    with pytest.raises(HubRateLimitError) as excinfo:
        dataset[0]
    assert excinfo.value.__cause__ is rate_limited
    assert dataset.reader._frames_perm is not None

    monkeypatch.setattr(LanceDatasetReader, "_fetch_rows", original_fetch)
    dataset[0]


def test_reader_reopens_after_failed_open(video_dataset_roots, monkeypatch):
    _, lance_root = video_dataset_roots
    lance_ds = LeRobotDataset(DUMMY_REPO_ID, root=lance_root)
    reader = lance_ds.reader
    # the video row-id map is built at construction and survives pickling
    assert reader._video_row_ids
    assert pickle.loads(pickle.dumps(reader))._video_row_ids == reader._video_row_ids

    def fail_open(*args, **kwargs):
        raise OSError("simulated 429")

    monkeypatch.setattr(lance_backend.Permutation, "identity", fail_open)
    with pytest.raises(OSError):
        lance_ds[0]
    # nothing was published, so the next read starts over
    assert reader._frames_perm is None
    assert reader._prefetch_pool is None
    monkeypatch.undo()
    lance_ds[0]


def test_video_decoder_cache_size_reaches_reader(video_dataset_roots):
    src_root, lance_root = video_dataset_roots
    assert LeRobotDataset(DUMMY_REPO_ID, root=lance_root).reader._decoder_cache.capacity == 256
    small = LeRobotDataset(DUMMY_REPO_ID, root=lance_root, video_decoder_cache_size=4)
    assert small.reader._decoder_cache.capacity == 4
    assert small[0][small.meta.camera_keys[0]].ndim == 3
    with pytest.raises(ValueError, match="non-default storage formats"):
        LeRobotDataset(DUMMY_REPO_ID, root=src_root, video_decoder_cache_size=4)


@pytest.mark.parametrize("cached_decoder", [False, True])
def test_batch_metadata_survives_cache_eviction(video_dataset_roots, cached_decoder):
    _, lance_root = video_dataset_roots
    lance_ds = LeRobotDataset(DUMMY_REPO_ID, root=lance_root)
    expected = lance_ds[0]
    reader = lance_ds.reader

    # Keep one required file as the oldest entry in a full cache. Loading the
    # other cameras' metadata will evict it before this batch uses it.
    file_key, meta = next(iter(reader._file_meta.items()))
    reader._file_meta = OrderedDict([(file_key, meta)])
    for i in range(2047):
        reader._file_meta[("unused", 0, i)] = meta
    if not cached_decoder:
        reader._decoder_cache = lance_utils._VideoDecoderLRU(
            reader._decoder_cache.capacity, byte_budget=reader._decoder_cache.byte_budget
        )

    assert_items_equal(lance_ds[0], expected)
    assert len(reader._file_meta) <= 2048


def test_batch_metadata_larger_than_cache(tmp_path):
    num_files = 2049
    table = lancedb.connect(tmp_path).create_table(
        "videos",
        data=[
            {
                "video_key": "camera",
                "chunk_index": 0,
                "file_index": i,
                "file_size": 1024 + i,
                "moov_offset": 0,
                "moov_size": 100,
                "kf_indices": [0],
                "kf_positions": [100],
            }
            for i in range(num_files)
        ],
    )
    reader = LanceDatasetReader.__new__(LanceDatasetReader)
    reader._videos_table = table
    reader._file_meta = OrderedDict()
    reader._video_row_ids = {
        ("camera", 0, row["file_index"]): row["_rowid"]
        for row in table.search().select(["file_index"]).with_row_id(True).to_arrow().to_pylist()
    }

    file_meta = reader._load_file_meta(list(reader._video_row_ids))

    assert set(file_meta) == set(reader._video_row_ids)
    assert len(reader._file_meta) <= 2048
    for i in range(num_files):
        assert file_meta[("camera", 0, i)]["file_size"] == 1024 + i


def test_sparse_source_fetches_handle_once():
    class Handle:
        opened = 0

        def read_range(self, pos, n):
            return b"x" * n

    def open_handle():
        Handle.opened += 1
        return Handle()

    source = lance_utils._SparseBlobSource(8, open_handle)
    source.add(0, b"abcd")
    assert source.read(4) == b"abcd"
    assert Handle.opened == 0  # buffered reads never touch the handle
    assert source.read(2) == b"xx"
    assert source.read(2) == b"xx"
    assert Handle.opened == 1  # one handle for every miss


@pytest.mark.parametrize("selected", [[0, 2], [1], [0, 1, 2], []])
def test_episode_subset_index_matches_dense_mapping(selected: list[int]) -> None:
    episode_starts = np.array([0, 5, 10])
    episode_ends = np.array([5, 10, 14])
    mapping = _EpisodeSubsetIndexMapping(episode_starts[selected], episode_ends[selected])
    absolute_indices = [
        absolute_idx
        for episode in selected
        for absolute_idx in range(episode_starts[episode], episode_ends[episode])
    ]
    dense = dict(zip(absolute_indices, range(len(absolute_indices)), strict=True))

    assert len(mapping) == len(dense)
    assert [mapping.rel_to_abs(relative_idx) for relative_idx in range(len(mapping))] == absolute_indices
    assert {absolute_idx: mapping[absolute_idx] for absolute_idx in mapping} == dense
    assert mapping == dense and dense == mapping
    assert mapping != {0: -1}
    for absolute_idx in range(-1, 16):
        assert (absolute_idx in mapping) == (absolute_idx in dense)
        if absolute_idx not in dense:
            with pytest.raises(KeyError):
                mapping[absolute_idx]
    with pytest.raises(TypeError):
        hash(mapping)


def test_episode_subset_index_survives_pickle() -> None:
    mapping = _EpisodeSubsetIndexMapping(np.array([0, 10]), np.array([5, 14]))
    restored = pickle.loads(pickle.dumps(mapping))
    assert len(restored) == len(mapping)
    assert dict(restored) == dict(mapping)
    assert [restored.rel_to_abs(relative_idx) for relative_idx in range(len(restored))] == [
        mapping.rel_to_abs(relative_idx) for relative_idx in range(len(mapping))
    ]


def test_storage_format_routing(video_dataset_roots):
    src_root, lance_root = video_dataset_roots

    def make(root):
        cfg = TrainPipelineConfig(
            dataset=DatasetConfig(repo_id=DUMMY_REPO_ID, root=str(root)),
            policy=make_policy_config("act"),
        )
        return make_dataset(cfg)

    # storage_format in meta/info.json routes to the backend; both are the same public class
    lance_ds = make(lance_root)
    assert isinstance(lance_ds, LeRobotDataset)
    assert lance_ds.meta.storage_format == "lance"
    assert isinstance(lance_ds.reader, LanceDatasetReader)
    # parquet-only surface reports absent instead of raising, so probes like
    # lerobot_train's hasattr(ds, "hf_dataset") skip it gracefully
    assert not hasattr(lance_ds, "hf_dataset")
    with pytest.raises(NotImplementedError, match="push_to_hub"):
        lance_ds.push_to_hub()

    parquet_ds = make(src_root)
    assert isinstance(parquet_ds, LeRobotDataset)
    assert parquet_ds.meta.storage_format == "lerobot"
    assert isinstance(parquet_ds.reader, DatasetReader)

    # A file:// URI root must route to the same local lance dataset
    uri_ds = make(f"file://{lance_root}")
    assert isinstance(uri_ds.reader, LanceDatasetReader)

    # An unknown format fails with a clear error instead of the parquet path
    info_path = src_root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["storage_format"] = "warehouse13"
    info_path.write_text(json.dumps(info, indent=4))
    with pytest.raises(ValueError, match="storage_format 'warehouse13'"):
        LeRobotDataset(DUMMY_REPO_ID, root=src_root)


def test_repo_type_bucket_matrix(dataset_roots, monkeypatch):
    src_root, _ = dataset_roots

    # repo_type="bucket" without a root derives hf://buckets/{repo_id}
    import lerobot.datasets.lerobot_dataset as lerobot_dataset_module

    seen = {}

    def capture_root(repo_id, root, *args, **kwargs):
        seen["root"] = str(root)
        raise FileNotFoundError("stop before network")

    monkeypatch.setattr(lerobot_dataset_module, "localize_remote_root", capture_root)
    with pytest.raises(FileNotFoundError):
        LeRobotDataset(DUMMY_REPO_ID, repo_type="bucket")
    assert seen["root"] == f"hf://buckets/{DUMMY_REPO_ID}"
    monkeypatch.undo()

    # a default-format dataset at an object-store root points at streaming
    with pytest.raises(FileNotFoundError, match="streaming"):
        localize_remote_root(DUMMY_REPO_ID, f"file://{src_root}")

    # factory: bucket + default format without streaming keeps the old error
    import lerobot.datasets.factory as factory_module

    monkeypatch.setattr(
        factory_module,
        "load_dataset_metadata",
        lambda *args, **kwargs: LeRobotDatasetMetadata(DUMMY_REPO_ID, root=src_root),
    )
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=DUMMY_REPO_ID, root=str(src_root), repo_type="bucket"),
        policy=make_policy_config("act"),
    )
    with pytest.raises(ValueError, match="streaming-only"):
        make_dataset(cfg)


def test_force_cache_sync_refreshes_remote_meta(video_dataset_roots):
    _, lance_root = video_dataset_roots
    uri = f"file://{lance_root}"
    ds = LeRobotDataset(DUMMY_REPO_ID, root=uri)

    # simulate a stale materialized cache from an earlier version of the dataset
    cached_info = Path(ds.root) / "meta" / "info.json"
    stale = json.loads(cached_info.read_text())
    stale["fps"] = 999
    cached_info.write_text(json.dumps(stale, indent=4))

    assert LeRobotDataset(DUMMY_REPO_ID, root=uri).meta.fps == 999  # cache reused as-is
    refreshed = LeRobotDataset(DUMMY_REPO_ID, root=uri, force_cache_sync=True)
    assert refreshed.meta.fps != 999  # re-materialized from the meta table


def test_remote_metadata_cache_separates_endpoints(
    tmp_path, monkeypatch, lerobot_dataset_factory, tasks_factory
) -> None:
    remote_root = "s3://shared-bucket/dataset"
    roots = {}
    for label in ("endpoint-a", "endpoint-b"):
        tasks = tasks_factory(total_tasks=1)
        tasks.index = [label]
        src_root = tmp_path / label / "src"
        lerobot_dataset_factory(
            root=src_root,
            total_episodes=3,
            total_frames=90,
            use_videos=False,
            camera_features={},
            tasks=tasks,
        )
        lance_root = tmp_path / label / "lance"
        convert(lance_root, root=src_root)
        roots[f"https://{label}.example.com"] = lance_root

    connect = lancedb.connect

    def connect_endpoint(uri, *, storage_options):
        if uri != remote_root:
            assert Path(uri) in roots.values()
            return connect(uri, storage_options=storage_options)
        assert uri == remote_root
        return connect(str(roots[storage_options["aws_endpoint"]]))

    monkeypatch.setattr(lancedb, "connect", connect_endpoint)
    monkeypatch.setattr(lance_utils, "HF_LEROBOT_HOME", tmp_path / "cache")
    options_a = {"aws_endpoint": "https://endpoint-a.example.com", "aws_region": "us-east-1"}
    rotated_options_a = {
        **dict(reversed(options_a.items())),
        "aws_secret_access_key": "rotated-secret",
        "timeout": "60s",
    }
    datasets = []
    try:
        for label, options in (
            ("endpoint-a", options_a),
            ("endpoint-b", {**options_a, "aws_endpoint": "https://endpoint-b.example.com"}),
            ("endpoint-a", rotated_options_a),
        ):
            dataset = LeRobotDataset(
                DUMMY_REPO_ID,
                root=remote_root,
                storage_options=options,
            )
            datasets.append(dataset)
            assert dataset[0]["task"] == label
        assert datasets[0].root != datasets[1].root
        assert datasets[0].root == datasets[2].root
    finally:
        for dataset in datasets:
            dataset.reader.close()


@pytest.mark.parametrize("revision_key", ["revision", "REVISION"])
def test_storage_options_rejects_revision(revision_key):
    with pytest.raises(ValueError, match="storage_options.*revision"):
        lance_utils._storage_options(
            "hf://datasets/user/repo", {revision_key: "branch-in-options"}, revision="main"
        )

    assert lance_utils._storage_options("hf://datasets/user/repo", {}, revision="main")["revision"] == "main"


@pytest.mark.parametrize("entry_point", ["dataset", "train_eval"])
def test_storage_options_remote_reads(dataset_roots, tmp_path, monkeypatch, entry_point: str) -> None:
    src_root, lance_root = dataset_roots
    remote_root = "s3://test-bucket/dataset"
    storage_options = {"aws_endpoint": "https://s3.example.com", "aws_region": "us-east-1"}
    expected_options = storage_options.copy()
    connect = lancedb.connect

    def connect_with_options(uri, **kwargs):
        # Emulate a store that requires these options, while reading real local
        # Lance tables. Missing options must fail even on the first metadata read.
        assert uri in (remote_root, str(lance_root))
        assert kwargs.get("storage_options") == expected_options
        return connect(str(lance_root), **kwargs)

    monkeypatch.setattr(lance_utils, "HF_LEROBOT_HOME", tmp_path / "cache")
    monkeypatch.setattr(lancedb, "connect", connect_with_options)
    if entry_point == "dataset":
        datasets = [LeRobotDataset(DUMMY_REPO_ID, root=remote_root, storage_options=storage_options)]
    else:
        cfg = TrainPipelineConfig(
            dataset=DatasetConfig(
                repo_id=DUMMY_REPO_ID,
                root=remote_root,
                storage_options=storage_options,
                eval_split=0.34,
            ),
            policy=make_policy_config("act"),
        )
        # This also exercises make_dataset before rebuilding the train and eval readers.
        datasets = list(make_train_eval_datasets(cfg))

    storage_options["aws_region"] = "changed-after-construction"
    reference = LeRobotDataset(DUMMY_REPO_ID, root=src_root, delta_timestamps=datasets[0].delta_timestamps)
    for dataset in datasets:
        sample = dataset[0]
        assert_items_equal(sample, reference[int(sample["index"])])

        if entry_point == "dataset":
            restored = pickle.loads(pickle.dumps(dataset))
            assert_items_equal(restored[0], sample)
            restored.reader.close()
        dataset.reader.close()


def test_default_storage_rejects_storage_options(dataset_roots):
    src_root, _ = dataset_roots
    with pytest.raises(ValueError, match="storage_options.*default"):
        LeRobotDataset(DUMMY_REPO_ID, root=src_root, storage_options={"aws_region": "us-east-1"})

    assert len(LeRobotDataset(DUMMY_REPO_ID, root=src_root, storage_options={})) == 90


def test_pickle_and_dataloader(dataset_roots):
    _, lance_root = dataset_roots
    lance_ds = LeRobotDataset(DUMMY_REPO_ID, root=lance_root, episodes=[2, 0, 2])
    restored = pickle.loads(pickle.dumps(lance_ds))
    assert_items_equal(restored[7], lance_ds[7])

    loader = torch.utils.data.DataLoader(
        lance_ds,
        batch_size=8,
        num_workers=2,
        multiprocessing_context=lance_mp_context(),  # forkserver: lance's worker context
        shuffle=True,
    )
    batch = next(iter(loader))
    assert batch["state"].shape[0] == 8
    assert len(batch["task"]) == 8


def test_video_locations_stay_external_to_worker_pickle(video_dataset_roots):
    _, lance_root = video_dataset_roots
    dataset = LeRobotDataset(DUMMY_REPO_ID, root=lance_root)
    reader = dataset.reader

    # Worker serialization keeps locations in Arrow-backed episode metadata
    # instead of copying three numpy arrays per camera into the reader payload.
    assert not hasattr(reader, "_video_locator")
    restored = pickle.loads(pickle.dumps(dataset))
    assert_items_equal(restored[3], dataset[3])

    restored.reader.close()
    reader.close()


def _language_msg(role, content, style, tool_calls=None):
    return {
        "role": role,
        "content": content,
        "style": style,
        "timestamp": 0.0,
        "camera": None,
        "tool_calls": tool_calls,
    }


def add_language_columns(src_root: Path) -> None:
    """Add persistent + event language columns, hitting every shape the loader must
    round-trip: populated, tool_calls (JSON), empty list, and null."""
    for f in sorted((src_root / "data").rglob("*.parquet")):
        table = pq.read_table(f)
        persistent, events = [], []
        for idx in table.column("index").to_pylist():
            if idx % 7 == 5:
                persistent.append(None)
            elif idx % 3 == 0:
                persistent.append([_language_msg("user", f"subtask {idx}", "subtask")])
            else:
                persistent.append([])
            events.append(
                [_language_msg("assistant", "on it", "interjection", tool_calls=['{"text": "on it"}'])]
                if idx % 4 == 0
                else []
            )
        # pa.array can't build the nested JSON extension values; use storage types.
        table = table.append_column(
            LANGUAGE_PERSISTENT, pa.array(persistent, type=_storage_type(language_persistent_arrow_type()))
        )
        table = table.append_column(
            LANGUAGE_EVENTS, pa.array(events, type=_storage_type(language_events_arrow_type()))
        )
        pq.write_table(table, f)

    info_path = src_root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["features"].update(language_feature_info())
    info_path.write_text(json.dumps(info, indent=4))


def test_language_columns_parity(tmp_path, lerobot_dataset_factory):
    src_root = tmp_path / "src"
    lerobot_dataset_factory(
        root=src_root, total_episodes=3, total_frames=90, use_videos=False, camera_features={}
    )
    add_language_columns(src_root)
    lance_root = tmp_path / "lance"
    convert(lance_root, root=src_root)

    upstream = LeRobotDataset(DUMMY_REPO_ID, root=src_root)
    lance_ds = LeRobotDataset(DUMMY_REPO_ID, root=lance_root)
    assert lance_ds.meta.has_language_columns

    # indices hit every shape: both populated (0,12), persistent-only (33),
    # events-only (4), persistent-null (5), neither (1)
    for idx in [0, 1, 4, 5, 12, 33, len(upstream) - 1]:
        up_item, lance_item = upstream[idx], lance_ds[idx]
        for col in LANGUAGE_COLUMNS:
            assert lance_item[col] == up_item[col], (idx, col)
        assert_items_equal(
            {k: v for k, v in lance_item.items() if k not in LANGUAGE_COLUMNS},
            {k: v for k, v in up_item.items() if k not in LANGUAGE_COLUMNS},
        )


def test_materialize_meta_rejects_escaping_paths(tmp_path):
    """A meta table entry with an absolute or traversing path must not escape the cache."""
    for i, bad in enumerate(["/etc/passwd", "../../etc/passwd"]):
        db = lancedb.connect(str(tmp_path / f"db_{i}"))
        db.create_table(
            lance_utils.META_TABLE,
            pa.table(
                {"path": [bad], "data": [b"x"]},
                schema=pa.schema([("path", pa.string()), ("data", pa.large_binary())]),
            ),
        )
        with pytest.raises(ValueError, match="escapes the cache directory"):
            lance_utils._materialize_meta(db, tmp_path / f"root_{i}")


def _assert_stats_close(actual: dict, expected: dict) -> None:
    assert set(actual) == set(expected)
    for feature_key, expected_feature in expected.items():
        assert set(actual[feature_key]) == set(expected_feature), feature_key
        for stat_key, expected_val in expected_feature.items():
            actual_arr = np.asarray(actual[feature_key][stat_key])
            expected_arr = np.asarray(expected_val)
            assert actual_arr.shape == expected_arr.shape, (feature_key, stat_key)
            np.testing.assert_allclose(actual_arr, expected_arr, rtol=1e-5, atol=1e-6)


def _create_action_state_roots(tmp_path: Path, *, with_video: bool = False) -> tuple[Path, Path]:
    """Create deterministic parquet + converted Lance datasets with action, observation.state, and reward."""
    rng = np.random.default_rng(42)
    features: dict[str, dict] = {
        "action": {
            "dtype": "float32",
            "shape": (4,),
            "names": ["joint_0", "joint_1", "joint_2", "gripper"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (4,),
            "names": ["joint_0", "joint_1", "joint_2", "gripper"],
        },
        "next.reward": {"dtype": "float32", "shape": (1,), "names": None},
    }
    if with_video:
        features["observation.images.cam"] = {
            "dtype": "video",
            "shape": (32, 32, 3),
            "names": ["height", "width", "channels"],
        }

    src_root = tmp_path / "src_stats"
    ds = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID,
        fps=DEFAULT_FPS,
        root=src_root,
        features=features,
        use_videos=with_video,
    )
    for ep_idx in range(3):
        for step in range(12):
            frame: dict = {
                "action": rng.normal(loc=ep_idx * 0.5, scale=1.0, size=(4,)).astype(np.float32),
                "observation.state": rng.normal(loc=-ep_idx * 0.25, scale=0.8, size=(4,)).astype(np.float32),
                "next.reward": np.array([float(ep_idx * 10 + step)], dtype=np.float32),
                "task": f"task_{ep_idx % 2}",
            }
            if with_video:
                frame["observation.images.cam"] = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
            ds.add_frame(frame)
        ds.save_episode()
    ds.finalize()

    lance_root = tmp_path / "lance_stats"
    convert(lance_root, root=src_root)
    return src_root, lance_root


def test_remote_meta_cache_invalidates_on_meta_table_update(dataset_roots, tmp_path, monkeypatch) -> None:
    _, lance_root = dataset_roots
    monkeypatch.setattr(lance_utils, "HF_LEROBOT_HOME", tmp_path / "cache")

    remote_uri = f"file://{lance_root}"
    connect = lancedb.connect
    connect_calls: list[str] = []

    def tracking_connect(uri, **kwargs):
        connect_calls.append(uri)
        return connect(uri, **kwargs)

    monkeypatch.setattr(lancedb, "connect", tracking_connect)

    ds_v1 = LeRobotDataset(DUMMY_REPO_ID, root=remote_uri)
    try:
        # Version probe + materialization share one connect; LanceDatasetReader.__init__ does not reconnect.
        assert connect_calls == [remote_uri]
        assert "meta-v1" in ds_v1.root.name
        original_fps = ds_v1.meta.fps

        # Mutate remote meta.lance in-place (v1 -> v2) without touching ds_v1's cache.
        db = connect(str(lance_root))
        meta_table = db.open_table(lance_utils.META_TABLE)
        info = json.loads((lance_root / "meta" / "info.json").read_text())
        info["fps"] = original_fps + 5
        new_version = lance_utils._upsert_meta_file(
            meta_table, "info.json", json.dumps(info, indent=4).encode("utf-8")
        )
        assert new_version == 2

        connect_calls.clear()
        ds_v2 = LeRobotDataset(DUMMY_REPO_ID, root=remote_uri)
        try:
            assert connect_calls == [remote_uri]
            assert ds_v2.meta.fps == original_fps + 5
            assert ds_v2.root != ds_v1.root
            assert "meta-v2" in ds_v2.root.name
            # Concurrent reader isolation: v1's materialized metadata stays untouched.
            assert json.loads((ds_v1.root / "meta" / "info.json").read_text())["fps"] == original_fps
        finally:
            ds_v2.reader.close()
    finally:
        ds_v1.reader.close()


def test_hub_git_meta_cache_keeps_revision_strategy(dataset_roots, tmp_path, monkeypatch) -> None:
    _, lance_root = dataset_roots
    monkeypatch.setattr(lance_utils, "HF_LEROBOT_HOME", tmp_path / "cache")

    hub_uri = "hf://datasets/user/repo"
    connect = lancedb.connect
    connect_calls: list[tuple[str, str | None]] = []

    def tracking_connect(uri, **kwargs):
        storage_opts = kwargs.get("storage_options") or {}
        connect_calls.append((uri, storage_opts.get("revision")))
        assert uri == hub_uri
        return connect(str(lance_root))

    monkeypatch.setattr(lancedb, "connect", tracking_connect)

    _, local_v30 = lance_utils.resolve_lance_root("user/repo", hub_uri, revision="v3.0", token=False)
    assert connect_calls == [(hub_uri, "v3.0")]
    assert "meta-v" not in local_v30.name
    initial_fps = json.loads((local_v30 / "meta" / "info.json").read_text())["fps"]

    # Advance meta.lance version underneath; Hub Git cache stays keyed by revision without reconnecting.
    db = connect(str(lance_root))
    info = json.loads((lance_root / "meta" / "info.json").read_text())
    info["fps"] = initial_fps + 7
    lance_utils._upsert_meta_file(
        db.open_table(lance_utils.META_TABLE), "info.json", json.dumps(info, indent=4).encode("utf-8")
    )

    connect_calls.clear()
    _, cached_v30 = lance_utils.resolve_lance_root("user/repo", hub_uri, revision="v3.0", token=False)
    assert connect_calls == []
    assert cached_v30 == local_v30
    assert json.loads((cached_v30 / "meta" / "info.json").read_text())["fps"] == initial_fps

    # Different revision gets its own cache directory and fetches once.
    _, local_v31 = lance_utils.resolve_lance_root("user/repo", hub_uri, revision="v3.1", token=False)
    assert connect_calls == [(hub_uri, "v3.1")]
    assert local_v31 != local_v30
    assert json.loads((local_v31 / "meta" / "info.json").read_text())["fps"] == initial_fps + 7

    # force_cache_sync=True refreshes the existing revision cache.
    connect_calls.clear()
    _, refreshed_v30 = lance_utils.resolve_lance_root(
        "user/repo", hub_uri, revision="v3.0", token=False, force_cache_sync=True
    )
    assert connect_calls == [(hub_uri, "v3.0")]
    assert refreshed_v30 == local_v30
    assert json.loads((refreshed_v30 / "meta" / "info.json").read_text())["fps"] == initial_fps + 7


def test_recompute_stats_lance_local_parity_and_row_level_update(tmp_path, monkeypatch) -> None:
    src_root, lance_root = _create_action_state_roots(tmp_path, with_video=True)

    # Corrupt numeric stats in both datasets while leaving video stats intact.
    stale_stats = json.loads((lance_root / "meta" / "stats.json").read_text())
    expected_video_stats = stale_stats["observation.images.cam"]
    stale_stats["action"]["mean"] = [999.0] * 4
    stale_stats["observation.state"]["mean"] = [-999.0] * 4
    stale_stats["next.reward"]["mean"] = [999.0]
    stale_bytes = json.dumps(stale_stats, indent=4).encode("utf-8")
    (src_root / "meta" / "stats.json").write_bytes(stale_bytes)
    (lance_root / "meta" / "stats.json").write_bytes(stale_bytes)

    db = lancedb.connect(str(lance_root))
    meta_table = db.open_table(lance_utils.META_TABLE)
    lance_utils._upsert_meta_file(meta_table, "stats.json", stale_bytes)
    version_before = meta_table.version
    rows_before = meta_table.count_rows()
    meta_data_dir = lance_root / f"{lance_utils.META_TABLE}.lance" / "data"
    data_files_before = {
        p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in meta_data_dir.glob("*.lance")
    }

    # Force episodes (length 12) to straddle batch boundaries during streaming recomputation.
    monkeypatch.setattr(lance_backend, "_STATS_BATCH_SIZE", 7)

    parquet_ds = LeRobotDataset(DUMMY_REPO_ID, root=src_root)
    lance_ds = LeRobotDataset(DUMMY_REPO_ID, root=lance_root)
    try:
        recompute_stats(parquet_ds)
        recompute_stats(lance_ds)

        _assert_stats_close(lance_ds.meta.stats, parquet_ds.meta.stats)
        _assert_stats_close(load_stats(lance_root), parquet_ds.meta.stats)
        assert (
            json.loads((lance_root / "meta" / "stats.json").read_text())["observation.images.cam"]
            == expected_video_stats
        )

        # Row-level update: existing meta.lance fragments must stay untouched and only one version is added.
        meta_after = db.open_table(lance_utils.META_TABLE)
        assert meta_after.version == version_before + 1
        assert meta_after.count_rows() == rows_before
        data_files_after = {
            p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in meta_data_dir.glob("*.lance")
        }
        for name, stat in data_files_before.items():
            assert data_files_after[name] == stat

        meta_rows = {
            row["path"]: row["data"] for row in meta_after.search().select(["path", "data"]).to_list()
        }
        assert meta_rows["stats.json"] == (lance_root / "meta" / "stats.json").read_bytes()

        reopened = LeRobotDataset(DUMMY_REPO_ID, root=lance_root)
        try:
            _assert_stats_close(reopened.meta.stats, parquet_ds.meta.stats)
        finally:
            reopened.reader.close()
    finally:
        lance_ds.reader.close()

    # Local Lance root without meta.lance: writes meta/stats.json without creating meta.lance.
    shutil.rmtree(lance_root / f"{lance_utils.META_TABLE}.lance")
    (lance_root / "meta" / "stats.json").write_bytes(stale_bytes)
    lance_no_meta_table = LeRobotDataset(DUMMY_REPO_ID, root=lance_root)
    try:
        recompute_stats(lance_no_meta_table)
        _assert_stats_close(lance_no_meta_table.meta.stats, parquet_ds.meta.stats)
        _assert_stats_close(load_stats(lance_root), parquet_ds.meta.stats)
        assert not (lance_root / f"{lance_utils.META_TABLE}.lance").exists()
    finally:
        lance_no_meta_table.reader.close()


def test_recompute_stats_lance_relative_action_parity(tmp_path, monkeypatch) -> None:
    src_root, lance_root = _create_action_state_roots(tmp_path, with_video=False)
    monkeypatch.setattr(lance_backend, "_STATS_BATCH_SIZE", 7)

    parquet_ds = LeRobotDataset(DUMMY_REPO_ID, root=src_root)
    lance_ds = LeRobotDataset(DUMMY_REPO_ID, root=lance_root)
    try:
        recompute_stats(
            parquet_ds,
            relative_action=True,
            relative_exclude_joints=["gripper"],
            chunk_size=5,
            num_workers=2,
        )
        recompute_stats(
            lance_ds,
            relative_action=True,
            relative_exclude_joints=["gripper"],
            chunk_size=5,
            num_workers=2,
        )
        _assert_stats_close(lance_ds.meta.stats, parquet_ds.meta.stats)
        _assert_stats_close(load_stats(lance_root), parquet_ds.meta.stats)
    finally:
        lance_ds.reader.close()


def test_recompute_stats_lance_remote_updates_meta_table_and_cache(tmp_path, monkeypatch) -> None:
    src_root, lance_root = _create_action_state_roots(tmp_path, with_video=False)
    monkeypatch.setattr(lance_utils, "HF_LEROBOT_HOME", tmp_path / "cache")

    parquet_ds = LeRobotDataset(DUMMY_REPO_ID, root=src_root)
    recompute_stats(parquet_ds)

    # Seed remote meta.lance with stale stats.json.
    db = lancedb.connect(str(lance_root))
    stale_stats = json.loads((lance_root / "meta" / "stats.json").read_text())
    stale_stats["action"]["mean"] = [777.0] * 4
    stale_bytes = json.dumps(stale_stats, indent=4).encode("utf-8")
    v_stale = lance_utils._upsert_meta_file(db.open_table(lance_utils.META_TABLE), "stats.json", stale_bytes)

    remote_uri = "s3://test-bucket/stats-dataset"
    storage_options = {"aws_endpoint": "https://s3.example.com", "aws_region": "us-east-1"}
    connect = lancedb.connect

    def connect_remote(uri, **kwargs):
        assert uri in (remote_uri, str(lance_root))
        assert kwargs.get("storage_options") == storage_options
        return connect(str(lance_root), **kwargs)

    monkeypatch.setattr(lancedb, "connect", connect_remote)

    ds_reader_before = LeRobotDataset(DUMMY_REPO_ID, root=remote_uri, storage_options=storage_options)
    ds = LeRobotDataset(DUMMY_REPO_ID, root=remote_uri, storage_options=storage_options)
    try:
        assert ds.meta.stats["action"]["mean"].tolist() == [777.0] * 4
        recompute_stats(ds)

        meta_after = connect(str(lance_root)).open_table(lance_utils.META_TABLE)
        assert meta_after.version == v_stale + 1

        _assert_stats_close(ds.meta.stats, parquet_ds.meta.stats)
        _assert_stats_close(load_stats(ds.root), parquet_ds.meta.stats)
        assert ds.root != ds_reader_before.root
        # Previous reader's versioned cache remains untouched.
        assert load_stats(ds_reader_before.root)["action"]["mean"].tolist() == [777.0] * 4

        # A fresh reader on the remote URI sees the updated stats automatically (no force_cache_sync).
        ds_fresh = LeRobotDataset(DUMMY_REPO_ID, root=remote_uri, storage_options=storage_options)
        try:
            assert ds_fresh.root == ds.root
            _assert_stats_close(ds_fresh.meta.stats, parquet_ds.meta.stats)
        finally:
            ds_fresh.reader.close()
    finally:
        ds.reader.close()
        ds_reader_before.reader.close()


def test_recompute_stats_lance_columnar_projection_skips_unprojected_columns(
    tmp_path, lerobot_dataset_factory, monkeypatch
) -> None:
    src_root = tmp_path / "src_lang"
    lerobot_dataset_factory(
        root=src_root, total_episodes=2, total_frames=40, use_videos=False, camera_features={}
    )
    add_language_columns(src_root)
    lance_root = tmp_path / "lance_lang"
    convert(lance_root, root=src_root)

    selected_columns: list[list[str]] = []
    orig_select = lance_backend.Permutation.select_columns

    def spy_select_columns(self, columns):
        selected_columns.append(list(columns))
        return orig_select(self, columns)

    monkeypatch.setattr(lance_backend.Permutation, "select_columns", spy_select_columns)

    parquet_ds = LeRobotDataset(DUMMY_REPO_ID, root=src_root)
    lance_ds = LeRobotDataset(DUMMY_REPO_ID, root=lance_root)
    try:
        recompute_stats(parquet_ds)
        recompute_stats(lance_ds)

        assert len(selected_columns) == 1
        projected = set(selected_columns[0])
        assert "episode_index" in projected
        assert "action" in projected
        assert "state" in projected
        # Metadata and language columns must NOT be projected during numeric stats recomputation.
        for excluded in ("index", "frame_index", "timestamp", "task_index", *LANGUAGE_COLUMNS):
            assert excluded not in projected
        _assert_stats_close(lance_ds.meta.stats, parquet_ds.meta.stats)
    finally:
        lance_ds.reader.close()


def test_recompute_stats_lance_rejects_readonly_sources(dataset_roots, tmp_path, monkeypatch) -> None:
    _, lance_root = dataset_roots
    cache_home = tmp_path / "cache"
    monkeypatch.setattr(lance_utils, "HF_LEROBOT_HOME", cache_home)
    monkeypatch.setattr(lance_utils, "HF_LEROBOT_HUB_CACHE", cache_home / "hub")

    # 1. Explicit Hub Git URI hf://datasets/... must fail fast before opening frames.lance.
    hub_uri = "hf://datasets/user/repo"
    connect = lancedb.connect
    connect_after_load: list[str] = []
    loading = True

    def connect_hub(uri, **kwargs):
        if not loading:
            connect_after_load.append(uri)
        return connect(str(lance_root))

    monkeypatch.setattr(lancedb, "connect", connect_hub)
    hub_ds = LeRobotDataset("user/repo", root=hub_uri, token=False)
    try:
        loading = False
        with pytest.raises(ValueError, match="read-only Hub dataset"):
            recompute_stats(hub_ds)
        assert connect_after_load == []
    finally:
        hub_ds.reader.close()
    monkeypatch.undo()

    # 2. Local Lance dataset residing inside the revision-safe Hub snapshot cache ($HF_LEROBOT_HOME/hub/...).
    monkeypatch.setattr(lance_utils, "HF_LEROBOT_HOME", cache_home)
    monkeypatch.setattr(lance_utils, "HF_LEROBOT_HUB_CACHE", cache_home / "hub")
    snapshot_dir = cache_home / "hub" / "datasets--user--repo" / "snapshots" / "deadbeef"
    shutil.copytree(lance_root, snapshot_dir)
    stats_before = (snapshot_dir / "meta" / "stats.json").read_bytes()

    snapshot_ds = LeRobotDataset("user/repo", root=snapshot_dir)
    try:
        with pytest.raises(ValueError, match="Hub snapshot cache"):
            recompute_stats(snapshot_ds)
        assert (snapshot_dir / "meta" / "stats.json").read_bytes() == stats_before
    finally:
        snapshot_ds.reader.close()


def test_handle_recompute_stats_lance_cli_boundaries(tmp_path, monkeypatch) -> None:
    src_root, lance_root = _create_action_state_roots(tmp_path, with_video=False)
    monkeypatch.setattr(lance_utils, "HF_LEROBOT_HOME", tmp_path / "cache")

    parquet_ds = LeRobotDataset(DUMMY_REPO_ID, root=src_root)
    recompute_stats(parquet_ds)

    stale_stats = json.loads((lance_root / "meta" / "stats.json").read_text())
    stale_stats["action"]["mean"] = [555.0] * 4
    stale_bytes = json.dumps(stale_stats, indent=4).encode("utf-8")
    (lance_root / "meta" / "stats.json").write_bytes(stale_bytes)
    db = lancedb.connect(str(lance_root))
    lance_utils._upsert_meta_file(db.open_table(lance_utils.META_TABLE), "stats.json", stale_bytes)

    # 1. Local non-in-place copy works and leaves source untouched.
    copy_root = tmp_path / "lance_copy"
    handle_recompute_stats(
        EditDatasetConfig(
            repo_id=DUMMY_REPO_ID,
            root=str(lance_root),
            new_repo_id=f"{DUMMY_REPO_ID}_copy",
            new_root=str(copy_root),
            operation=RecomputeStatsConfig(),
        )
    )
    _assert_stats_close(load_stats(copy_root), parquet_ds.meta.stats)
    assert load_stats(lance_root)["action"]["mean"].tolist() == [555.0] * 4

    # 2. Remote URI without --operation.overwrite true is rejected.
    remote_uri = f"file://{lance_root}"
    with pytest.raises(ValueError, match="overwrite true"):
        handle_recompute_stats(
            EditDatasetConfig(
                repo_id=DUMMY_REPO_ID,
                root=remote_uri,
                operation=RecomputeStatsConfig(overwrite=False),
            )
        )

    # 3. Remote URI with a different --new_root is rejected (no shutil.copytree on URIs).
    with pytest.raises(ValueError, match="cannot copy a remote dataset"):
        handle_recompute_stats(
            EditDatasetConfig(
                repo_id=DUMMY_REPO_ID,
                root=remote_uri,
                new_root=str(tmp_path / "other"),
                operation=RecomputeStatsConfig(overwrite=True),
            )
        )

    # 4. Read-only Hub Git URI is rejected even with --operation.overwrite true.
    with pytest.raises(ValueError, match="read-only Hub dataset"):
        handle_recompute_stats(
            EditDatasetConfig(
                repo_id="user/repo",
                root="hf://datasets/user/repo",
                operation=RecomputeStatsConfig(overwrite=True),
            )
        )

    # 5. Remote writable URI with --operation.overwrite true updates remote meta.lance in-place.
    handle_recompute_stats(
        EditDatasetConfig(
            repo_id=DUMMY_REPO_ID,
            root=remote_uri,
            operation=RecomputeStatsConfig(overwrite=True),
        )
    )
    reopened_remote = LeRobotDataset(DUMMY_REPO_ID, root=remote_uri)
    try:
        _assert_stats_close(reopened_remote.meta.stats, parquet_ds.meta.stats)
    finally:
        reopened_remote.reader.close()


def test_nested_fixed_size_list_2d_and_3d_roundtrip_and_delta_windows(tmp_path) -> None:
    """2D/3D nested FixedSizeList, 1D variable list, and string features round-trip cleanly."""
    lance_root = tmp_path / "nested_lance"
    (lance_root / "meta").mkdir(parents=True)

    ep_len = 4
    fps = 10

    rng = np.random.default_rng(7)
    keypoints_2d = rng.normal(size=(ep_len, 4, 3)).astype(np.float32)
    voxels_3d = rng.integers(0, 100, size=(ep_len, 2, 3, 2), dtype=np.int64)
    var_vec = rng.normal(size=(ep_len, 5)).astype(np.float32)
    notes = [None if i == 0 else f"frame-{i}" for i in range(ep_len)]

    info = {
        "codebase_version": "v3.0",
        "robot_type": "dummy",
        "total_episodes": 1,
        "total_frames": ep_len,
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "fps": fps,
        "splits": {"train": "0:1"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": None,
        "storage_format": "lance",
        "features": {
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "observation.keypoints": {"dtype": "float32", "shape": [4, 3], "names": None},
            "observation.voxel": {"dtype": "int64", "shape": [2, 3, 2], "names": None},
            "observation.var_vec": {"dtype": "float32", "shape": [5], "names": None},
            "note": {"dtype": "string", "shape": [1], "names": None},
        },
    }
    (lance_root / "meta" / "info.json").write_text(json.dumps(info, indent=4))

    tasks_df = pd.DataFrame({"task_index": [0]}, index=pd.Index(["nested_task"], name="task"))
    tasks_df.to_parquet(lance_root / "meta" / "tasks.parquet")

    ep_dir = lance_root / "meta" / "episodes" / "chunk-000"
    ep_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "episode_index": pa.array([0], type=pa.int64()),
                "tasks": pa.array([["nested_task"]]),
                "length": pa.array([ep_len], type=pa.int64()),
                "dataset_from_index": pa.array([0], type=pa.int64()),
                "dataset_to_index": pa.array([ep_len], type=pa.int64()),
            }
        ),
        ep_dir / "file-000.parquet",
    )

    frames_table = pa.table(
        {
            "timestamp": pa.array([float(i / fps) for i in range(ep_len)], type=pa.float32()),
            "frame_index": pa.array(list(range(ep_len)), type=pa.int64()),
            "episode_index": pa.array([0] * ep_len, type=pa.int64()),
            "index": pa.array(list(range(ep_len)), type=pa.int64()),
            "task_index": pa.array([0] * ep_len, type=pa.int64()),
            "observation_keypoints": pa.array(
                keypoints_2d.tolist(), type=pa.list_(pa.list_(pa.float32(), 3), 4)
            ),
            "observation_voxel": pa.array(
                voxels_3d.tolist(), type=pa.list_(pa.list_(pa.list_(pa.int64(), 2), 3), 2)
            ),
            "observation_var_vec": pa.array(var_vec.tolist(), type=pa.list_(pa.float32())),
            "note": pa.array(notes, type=pa.string()),
        }
    )
    db = lancedb.connect(str(lance_root))
    db.create_table(lance_utils.FRAMES_TABLE, frames_table)
    meta_files = sorted(f for f in (lance_root / "meta").rglob("*") if f.is_file())
    db.create_table(
        lance_utils.META_TABLE,
        pa.Table.from_pylist(
            [{"path": str(f.relative_to(lance_root / "meta")), "data": f.read_bytes()} for f in meta_files],
            schema=pa.schema([("path", pa.string()), ("data", pa.large_binary())]),
        ),
    )

    ds = LeRobotDataset(DUMMY_REPO_ID, root=lance_root)
    try:
        for idx, item in zip([0, 1], ds.__getitems__([0, 1]), strict=True):
            assert item["observation.keypoints"].shape == (4, 3)
            assert item["observation.keypoints"].dtype == torch.float32
            torch.testing.assert_close(
                item["observation.keypoints"], torch.from_numpy(keypoints_2d[idx]), rtol=0, atol=0
            )
            assert item["observation.voxel"].shape == (2, 3, 2)
            assert item["observation.voxel"].dtype == torch.int64
            torch.testing.assert_close(
                item["observation.voxel"], torch.from_numpy(voxels_3d[idx]), rtol=0, atol=0
            )
            assert item["observation.var_vec"].shape == (5,)
            torch.testing.assert_close(
                item["observation.var_vec"], torch.from_numpy(var_vec[idx]), rtol=0, atol=0
            )
            assert item["note"] == notes[idx]
        # recompute_stats also handles nested 2D/3D FixedSizeList columns cleanly and
        # inserts a new stats.json row into meta.lance when none existed before.
        recompute_stats(ds)
        assert "observation.keypoints" in ds.meta.stats
        assert "observation.voxel" in ds.meta.stats
        assert "note" not in ds.meta.stats
        meta_rows = {
            row["path"]: row["data"]
            for row in db.open_table(lance_utils.META_TABLE).search().select(["path", "data"]).to_list()
        }
        assert meta_rows["stats.json"] == (lance_root / "meta" / "stats.json").read_bytes()
    finally:
        ds.reader.close()

    delta_timestamps = {"observation.keypoints": [-1 / fps, 0.0, 1 / fps]}
    ds_delta = LeRobotDataset(DUMMY_REPO_ID, root=lance_root, delta_timestamps=delta_timestamps)
    try:
        item0 = ds_delta[0]
        assert item0["observation.keypoints"].shape == (3, 4, 3)
        assert item0["pad.time.observation.keypoints"].tolist() == [True, False, False]
        torch.testing.assert_close(
            item0["observation.keypoints"],
            torch.from_numpy(keypoints_2d[[0, 0, 1]]),
            rtol=0,
            atol=0,
        )
    finally:
        ds_delta.reader.close()


@pytest.mark.parametrize(
    ("array", "expected_shape", "error_match"),
    [
        pytest.param(
            pa.array(
                [[[1.0, 2.0, 3.0], None], [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]],
                type=pa.list_(pa.list_(pa.float32(), 3), 2),
            ),
            (2, 3),
            "null list value.*depth 1",
            id="null-inner-2d-fsl",
        ),
        pytest.param(
            pa.array(
                [[[1, None, 3], [4, 5, 6]]],
                type=pa.list_(pa.list_(pa.int64(), 3), 2),
            ),
            (2, 3),
            "null leaf value",
            id="null-leaf-2d-fsl",
        ),
        pytest.param(
            pa.array([[1.0, 2.0, 3.0], [4.0]], type=pa.list_(pa.float32())),
            (2,),
            "ragged list lengths",
            id="ragged-var-list-divisible-total",
        ),
        pytest.param(
            pa.array(
                [[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]],
                type=pa.list_(pa.list_(pa.float32(), 4), 3),
            ),
            (4, 3),
            "nested list dims",
            id="transposed-nested-shape",
        ),
        pytest.param(
            pa.array([[1.0, 2.0, 3.0, 4.0, 5.0]], type=pa.list_(pa.float32(), 5)),
            (4,),
            "does not match feature shape",
            id="width-mismatch",
        ),
    ],
)
def test_unpack_list_column_rejects_malformed_structures(
    array: pa.Array, expected_shape: tuple[int, ...], error_match: str
) -> None:
    with pytest.raises(ValueError, match=error_match):
        _unpack_list_column(array, key="observation.bad", expected_shape=expected_shape)
