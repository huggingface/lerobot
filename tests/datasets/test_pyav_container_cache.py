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

"""Unit tests for ``lerobot.datasets.video_utils.PyAVContainerCache``."""

import io
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

from lerobot.datasets import video_utils
from lerobot.datasets.video_utils import PyAVContainerCache, decode_video_frames_pyav

pytestmark = pytest.mark.dataset

TEST_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "encoded_videos"
SRC_CLIP = TEST_ARTIFACTS_DIR / "clip_6frames.mp4"
FPS = 30.0
TOL = 1e-4


def _make_distinct_clips(tmp_path: Path, n: int) -> list[str]:
    """Copy the reference clip to ``n`` paths so each one is a distinct cache key."""
    assert SRC_CLIP.exists(), f"missing test artifact {SRC_CLIP}"
    paths = []
    for i in range(n):
        dst = tmp_path / f"clip_{i:03d}.mp4"
        shutil.copyfile(SRC_CLIP, dst)
        paths.append(str(dst))
    return paths


def _uncached(path, timestamps):
    return decode_video_frames_pyav(
        path, timestamps, TOL, return_uint8=True, container_cache=PyAVContainerCache(0)
    )


class _CloseRecorder:
    """Records which entries the cache closes."""

    def __init__(self, monkeypatch):
        self.closed: list = []
        original = PyAVContainerCache._close

        def record(entries):
            self.closed.extend(entries)
            original(entries)

        monkeypatch.setattr(PyAVContainerCache, "_close", staticmethod(record))


class TestConfiguration:
    def test_default_is_bounded_and_enabled(self, monkeypatch):
        monkeypatch.delenv(video_utils.PYAV_CONTAINER_CACHE_SIZE_ENV, raising=False)
        cache = PyAVContainerCache()
        assert cache.enabled
        assert cache.max_size == video_utils.DEFAULT_DECODER_CACHE_SIZE

    @pytest.mark.parametrize(("raw", "expected"), [("0", 0), ("7", 7), ("none", None), ("-1", None)])
    def test_env_var(self, monkeypatch, raw, expected):
        monkeypatch.setenv(video_utils.PYAV_CONTAINER_CACHE_SIZE_ENV, raw)
        assert PyAVContainerCache().max_size == expected

    @pytest.mark.parametrize("raw", ["-2", "abc"])
    def test_env_var_rejects_invalid(self, monkeypatch, raw):
        monkeypatch.setenv(video_utils.PYAV_CONTAINER_CACHE_SIZE_ENV, raw)
        with pytest.raises(ValueError):
            PyAVContainerCache()

    def test_disabled_cache_still_decodes_and_stays_empty(self):
        cache = PyAVContainerCache(0)
        assert not cache.enabled
        frames = decode_video_frames_pyav(str(SRC_CLIP), [0.0], TOL, container_cache=cache)
        assert frames.shape[0] == 1
        assert cache.size() == 0
        with pytest.raises(RuntimeError), cache.acquire(str(SRC_CLIP)):
            pass


class TestDecoding:
    @pytest.mark.parametrize(
        "timestamps", [[0.0], [2 / FPS], [1 / FPS, 3 / FPS], [5 / FPS], [0.0, 5 / FPS], [4 / FPS, 1 / FPS]]
    )
    def test_reused_container_matches_fresh_open(self, timestamps):
        cache = PyAVContainerCache(4)
        path = str(SRC_CLIP)
        # Decode something else first so the reused container starts from an arbitrary position.
        decode_video_frames_pyav(path, [5 / FPS], TOL, return_uint8=True, container_cache=cache)
        cached = decode_video_frames_pyav(path, timestamps, TOL, return_uint8=True, container_cache=cache)
        assert torch.equal(cached, _uncached(path, timestamps))
        assert cache.size() == 1

    def test_cached_decoder_is_single_threaded(self):
        cache = PyAVContainerCache(1)
        decode_video_frames_pyav(str(SRC_CLIP), [0.0], TOL, container_cache=cache)
        with cache.acquire(str(SRC_CLIP)) as entry:
            assert entry.stream.codec_context.thread_count == 1

    def test_file_like_input_bypasses_cache(self):
        cache = PyAVContainerCache(4)
        source = io.BytesIO(SRC_CLIP.read_bytes())
        frames = decode_video_frames_pyav(source, [0.0], TOL, return_uint8=True, container_cache=cache)
        assert torch.equal(frames, _uncached(str(SRC_CLIP), [0.0]))
        assert cache.size() == 0


@pytest.fixture(scope="module")
def long_clip(tmp_path_factory) -> str:
    """A 90-frame clip with a keyframe every 3 frames, so far-apart requests form clusters."""
    av = pytest.importorskip("av")
    import numpy as np

    path = tmp_path_factory.mktemp("clips") / "long_clip.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=int(FPS), options={"g": "3", "bf": "0"})
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(90):
            arr = np.full((48, 64, 3), (i * 7) % 256, dtype=np.uint8)
            arr[: i % 48, :, 1] = 255 - (i * 3) % 256
            for packet in stream.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return str(path)


class TestClusteredDecoding:
    """One call with a whole batch's timestamps seeks per keyframe-local cluster."""

    BATCH = [80 / FPS, 2 / FPS, 41 / FPS, 2 / FPS, 43 / FPS, 89 / FPS, 15 / FPS]

    @pytest.mark.parametrize("cache_size", [0, 4])
    def test_batch_call_matches_individual_calls(self, long_clip, cache_size):
        cache = PyAVContainerCache(cache_size)
        batch = decode_video_frames_pyav(long_clip, self.BATCH, TOL, return_uint8=True, container_cache=cache)
        singles = torch.cat([_uncached(long_clip, [ts]) for ts in self.BATCH])
        assert torch.equal(batch, singles)

    def test_frames_between_clusters_are_not_decoded(self, long_clip):
        import av

        with av.open(long_clip) as container:
            loaded, _ = video_utils._pyav_decode_clusters(
                container, container.streams.video[0], self.BATCH, is_depth=False, log_loaded_timestamps=False
            )
        # One decode from frame 2 to 89 would load ~88 frames; per-cluster seeks load a handful each.
        assert len(loaded) < 30

    def test_cached_entry_measures_keyframe_gap_once(self, long_clip, monkeypatch):
        calls = []
        original = video_utils._pyav_keyframe_gap_frames

        def counting(*args):
            calls.append(1)
            return original(*args)

        monkeypatch.setattr(video_utils, "_pyav_keyframe_gap_frames", counting)
        cache = PyAVContainerCache(2)
        for _ in range(3):
            decode_video_frames_pyav(long_clip, self.BATCH, TOL, container_cache=cache)
        assert len(calls) == 1


class TestLifecycle:
    def test_lru_eviction_closes_idle_containers(self, tmp_path, monkeypatch):
        recorder = _CloseRecorder(monkeypatch)
        paths = _make_distinct_clips(tmp_path, 3)
        cache = PyAVContainerCache(2)
        for p in paths:
            decode_video_frames_pyav(p, [0.0], TOL, container_cache=cache)
        assert cache.size() == 2
        assert paths[0] not in cache and paths[2] in cache
        assert len(recorder.closed) == 1

    def test_pinned_container_is_closed_only_after_release(self, tmp_path, monkeypatch):
        recorder = _CloseRecorder(monkeypatch)
        paths = _make_distinct_clips(tmp_path, 2)
        cache = PyAVContainerCache(1)
        with cache.acquire(paths[0]) as pinned:
            # Another file evicts the pinned entry: it must stay open while in use.
            decode_video_frames_pyav(paths[1], [0.0], TOL, container_cache=cache)
            assert paths[0] not in cache
            assert pinned not in recorder.closed
            # The pinned container is still usable after its eviction.
            pinned.container.seek(0, stream=pinned.stream)
        assert pinned in recorder.closed

    def test_failed_decode_discards_container(self, monkeypatch):
        recorder = _CloseRecorder(monkeypatch)
        cache = PyAVContainerCache(2)
        path = str(SRC_CLIP)
        with pytest.raises(RuntimeError), cache.acquire(path):
            raise RuntimeError("decode failed")
        assert path not in cache
        assert len(recorder.closed) == 1

    def test_clear_closes_idle_and_defers_pinned(self, tmp_path, monkeypatch):
        recorder = _CloseRecorder(monkeypatch)
        paths = _make_distinct_clips(tmp_path, 2)
        cache = PyAVContainerCache(4)
        decode_video_frames_pyav(paths[0], [0.0], TOL, container_cache=cache)
        with cache.acquire(paths[1]) as pinned:
            cache.clear()
            assert cache.size() == 0
            assert len(recorder.closed) == 1 and pinned not in recorder.closed
        assert pinned in recorder.closed

    def test_forked_child_drops_inherited_entries(self, monkeypatch):
        cache = PyAVContainerCache(4)
        path = str(SRC_CLIP)
        decode_video_frames_pyav(path, [0.0], TOL, container_cache=cache)
        with cache.acquire(path) as parent_entry:
            pass
        monkeypatch.setattr(video_utils.os, "getpid", lambda: -1)
        with cache.acquire(path) as child_entry:
            assert child_entry is not parent_entry


class TestConcurrency:
    def test_threads_over_more_files_than_capacity_do_not_deadlock(self, tmp_path):
        """Heavy eviction while other threads decode: no deadlock, no closed-container errors."""
        paths = _make_distinct_clips(tmp_path, 6)
        expected = {ts: _uncached(paths[0], [ts]) for ts in (0.0, 2 / FPS, 5 / FPS)}
        cache = PyAVContainerCache(2)
        errors: list[BaseException] = []

        def work(i: int) -> None:
            try:
                for j in range(30):
                    ts = list(expected)[(i + j) % len(expected)]
                    frames = decode_video_frames_pyav(
                        paths[(i + j) % len(paths)], [ts], TOL, return_uint8=True, container_cache=cache
                    )
                    assert torch.equal(frames, expected[ts])
            except BaseException as e:  # noqa: BLE001 - surfaced below
                errors.append(e)

        threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        assert not any(t.is_alive() for t in threads), "decode threads hung (deadlock?)"
        assert not errors, errors[0]
        assert cache.size() <= 2

    def test_same_file_from_many_threads_is_serialized(self):
        cache = PyAVContainerCache(1)
        path = str(SRC_CLIP)
        expected = _uncached(path, [3 / FPS])
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(
                pool.map(
                    lambda _: decode_video_frames_pyav(
                        path, [3 / FPS], TOL, return_uint8=True, container_cache=cache
                    ),
                    range(32),
                )
            )
        assert all(torch.equal(r, expected) for r in results)
        assert cache.size() == 1
