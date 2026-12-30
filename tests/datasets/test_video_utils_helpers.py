# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

from contextlib import nullcontext
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets.video_utils import (  # noqa: E402
    FrameTimestampError,
    apply_rgb_transforms,
    convert_image_depth_units,
    decode_video_frames_pyav,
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


@pytest.mark.parametrize("is_depth", [False, True])
def test_pyav_skips_pixel_conversion_outside_tolerance(monkeypatch, is_depth):
    calls = []

    class Frame:
        def __init__(self, pts):
            self.pts = pts

        def to_ndarray(self, format):
            calls.append((self.pts, format))
            if is_depth:
                return np.full((2, 3), self.pts, dtype=np.uint16)
            return np.full((2, 3, 3), self.pts, dtype=np.uint8)

    stream = SimpleNamespace(time_base=Fraction(1, 8))
    container = SimpleNamespace(
        streams=SimpleNamespace(video=[stream]),
        seek=lambda *args, **kwargs: None,
        decode=lambda stream: (Frame(i) for i in range(9)),
    )
    monkeypatch.setattr("lerobot.datasets.video_utils.av.open", lambda path: nullcontext(container))

    # Unsorted requests, a repeated frame and a tie exactly at the tolerance boundary.
    result = decode_video_frames_pyav(
        "video.mp4", [1.0, 0.3125, 1.0], tolerance_s=0.0625, return_uint8=True, is_depth=is_depth
    )
    assert result[:, 0, 0, 0].tolist() == [8, 2, 8]
    assert calls == [(i, "gray12le" if is_depth else "rgb24") for i in [2, 3, 8]]

    calls.clear()
    with pytest.raises(FrameTimestampError, match="violate the tolerance"):
        decode_video_frames_pyav("video.mp4", [0.3125], tolerance_s=0.01, is_depth=is_depth)
    assert calls == []
