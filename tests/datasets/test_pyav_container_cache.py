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
from pathlib import Path

import pytest
import torch

from lerobot.datasets.video_utils import PyAVContainerCache, decode_video_frames_pyav

pytestmark = pytest.mark.dataset

TEST_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "encoded_videos"
SRC_CLIP = TEST_ARTIFACTS_DIR / "clip_6frames.mp4"
FPS = 30.0
TOL = 1e-4


def _make_distinct_clips(tmp_path: Path, n: int) -> list[str]:
    """Copy the reference clip to ``n`` paths so each one is a distinct cache key."""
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


@pytest.fixture
def closed(monkeypatch) -> list:
    """Records the entries the cache closes."""
    closed: list = []
    original = PyAVContainerCache._close

    def record(entries):
        closed.extend(entries)
        original(entries)

    monkeypatch.setattr(PyAVContainerCache, "_close", staticmethod(record))
    return closed


def test_env_var_zero_disables_cache(monkeypatch):
    monkeypatch.setenv("LEROBOT_PYAV_CONTAINER_CACHE_SIZE", "0")
    assert not PyAVContainerCache().enabled


def test_reused_container_matches_fresh_open():
    cache = PyAVContainerCache(2)
    path = str(SRC_CLIP)
    # The second call seeks backwards on the container left at the end of the first one.
    for timestamps in ([5 / FPS], [0.0, 2 / FPS]):
        cached = decode_video_frames_pyav(path, timestamps, TOL, return_uint8=True, container_cache=cache)
        assert torch.equal(cached, _uncached(path, timestamps))
    assert cache.size() == 1


def test_file_like_input_bypasses_cache():
    cache = PyAVContainerCache(2)
    source = io.BytesIO(SRC_CLIP.read_bytes())
    frames = decode_video_frames_pyav(source, [0.0], TOL, return_uint8=True, container_cache=cache)
    assert torch.equal(frames, _uncached(str(SRC_CLIP), [0.0]))
    assert cache.size() == 0


def test_lru_eviction_closes_idle_containers(tmp_path, closed):
    paths = _make_distinct_clips(tmp_path, 3)
    cache = PyAVContainerCache(2)
    for p in paths:
        decode_video_frames_pyav(p, [0.0], TOL, container_cache=cache)
    assert paths[0] not in cache and paths[2] in cache
    assert len(closed) == 1


def test_pinned_container_is_closed_only_after_release(tmp_path, closed):
    paths = _make_distinct_clips(tmp_path, 2)
    cache = PyAVContainerCache(1)
    with cache.acquire(paths[0]) as pinned:
        # Another file evicts the pinned entry: it must stay open while in use.
        decode_video_frames_pyav(paths[1], [0.0], TOL, container_cache=cache)
        assert paths[0] not in cache and pinned not in closed
        pinned.container.seek(0, stream=pinned.stream)
    assert pinned in closed


def test_failed_decode_discards_container(closed):
    cache = PyAVContainerCache(2)
    path = str(SRC_CLIP)
    with pytest.raises(RuntimeError), cache.acquire(path):
        raise RuntimeError("decode failed")
    assert path not in cache
    assert len(closed) == 1


def test_forked_child_drops_inherited_entries(monkeypatch):
    cache = PyAVContainerCache(2)
    path = str(SRC_CLIP)
    with cache.acquire(path) as parent_entry:
        pass
    monkeypatch.setattr("lerobot.datasets.video_utils.os.getpid", lambda: -1)
    with cache.acquire(path) as child_entry:
        assert child_entry is not parent_entry


def test_concurrent_decodes_under_eviction_do_not_deadlock(tmp_path):
    """8 threads share 6 files through a 2-entry cache: constant eviction, same-file contention."""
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
