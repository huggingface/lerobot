# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

import sys
from collections.abc import Iterator
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets import decode_video_frames  # noqa: E402
from lerobot.datasets.video_utils import (  # noqa: E402
    FrameTimestampError,
    VideoDecoderCache,
    apply_rgb_transforms,
    convert_image_depth_units,
    decode_video_frames_torchcodec,
    normalize_rgb_frames,
    resolve_video_backend,
)

pytestmark = pytest.mark.dataset


def test_resolve_video_backend(monkeypatch):
    monkeypatch.setattr("lerobot.datasets.video_utils.get_safe_default_video_backend", lambda: "torchcodec")
    assert resolve_video_backend(None) == "torchcodec"
    assert resolve_video_backend("torchcodec") == "torchcodec"
    assert resolve_video_backend("pyav") == "pyav"
    assert resolve_video_backend("video_reader") == "pyav"
    with pytest.raises(ValueError, match="Unsupported video backend: ffmpeg"):
        resolve_video_backend("ffmpeg")


@pytest.fixture
def decoder_handles(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[BinaryIO]]:
    """Use real file handles and cache entries without requiring a working codec."""
    handles: list[BinaryIO] = []

    def make_decoder(file_handle: BinaryIO, *, seek_mode: str) -> Mock:
        handles.append(file_handle)
        decoder = Mock()
        decoder.metadata.average_fps = 1.0
        decoder.get_frames_at.return_value = SimpleNamespace(
            data=torch.tensor(list(file_handle.read()), dtype=torch.uint8),
            pts_seconds=torch.tensor([0.0]),
        )
        return decoder

    monkeypatch.setitem(sys.modules, "torchcodec", SimpleNamespace(__spec__=ModuleSpec("torchcodec", None)))
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", SimpleNamespace(VideoDecoder=make_decoder))
    cache = VideoDecoderCache()
    monkeypatch.setattr("lerobot.datasets.video_utils._default_decoder_cache", cache)
    try:
        yield handles
    finally:
        cache.clear()


def test_uncached_decode_releases_file_for_replacement(
    tmp_path: Path, decoder_handles: list[BinaryIO]
) -> None:
    path = tmp_path / "clip.mp4"
    for value in (11, 42):
        path.write_bytes(bytes([value]))
        frames = decode_video_frames(path, [0.0], 0.05, "torchcodec", return_uint8=True, cache_decoder=False)
        assert frames.item() == value
        assert decoder_handles[-1].closed
        path.unlink()


def test_uncached_decode_releases_file_on_error(tmp_path: Path, decoder_handles: list[BinaryIO]) -> None:
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x")
    with pytest.raises(FrameTimestampError):
        decode_video_frames(path, [0.1], 0.05, "torchcodec", cache_decoder=False)
    assert decoder_handles[0].closed
    path.unlink()


def test_uncached_decode_preserves_cached_readers(tmp_path: Path, decoder_handles: list[BinaryIO]) -> None:
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x")
    cache = VideoDecoderCache()
    try:
        decode_video_frames(path, [0.0], 0.05, "torchcodec")
        decode_video_frames_torchcodec(path, [0.0], 0.05, decoder_cache=cache)
        decode_video_frames(path, [0.0], 0.05, "torchcodec", cache_decoder=False)
        decode_video_frames(path, [0.0], 0.05, "torchcodec")
        assert [handle.closed for handle in decoder_handles] == [False, False, True]
    finally:
        cache.clear()


def test_cache_decoder_does_not_change_pyav_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    pyav = Mock()
    monkeypatch.setattr("lerobot.datasets.video_utils.decode_video_frames_pyav", pyav)
    decode_video_frames("clip.mp4", [0.0], 0.05, "pyav", return_uint8=True, cache_decoder=False)
    pyav.assert_called_once_with("clip.mp4", [0.0], 0.05, return_uint8=True, is_depth=False)


def test_normalize_rgb_frames():
    frames = torch.tensor([[0, 255]], dtype=torch.uint8)
    assert normalize_rgb_frames(frames, return_uint8=True) is frames
    normalized = normalize_rgb_frames(frames, return_uint8=False)
    assert normalized.dtype == torch.float32
    assert normalized.tolist() == [[0.0, 1.0]]


def test_apply_rgb_transforms_skips_depth_and_missing_transforms():
    item = {"rgb": torch.ones(1), "depth": torch.ones(1)}
    apply_rgb_transforms(item, None, ["rgb", "depth"], ["depth"])
    assert item["rgb"].item() == 1
    apply_rgb_transforms(item, lambda image: image * 2, ["rgb", "depth"], ["depth"])
    assert item["rgb"].item() == 2
    assert item["depth"].item() == 1


def test_convert_image_depth_units():
    item = {
        "metres": torch.tensor([1.5]),
        "millimetres": torch.tensor([1500.0]),
        "unknown": torch.tensor([7.0]),
    }
    convert_image_depth_units(item, {"metres": "m", "millimetres": "mm", "unknown": None}, output_unit="mm")
    assert item["metres"].item() == 1500.0
    assert item["millimetres"].item() == 1500.0
    assert item["unknown"].item() == 7.0
