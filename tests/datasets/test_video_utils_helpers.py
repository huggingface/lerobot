# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

import logging
import types

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")
pytest.importorskip("av", reason="av is required (install lerobot[dataset])")

from lerobot.configs import RGBEncoderConfig  # noqa: E402
from lerobot.datasets import video_utils  # noqa: E402
from lerobot.datasets.pyav_utils import get_codec  # noqa: E402
from lerobot.datasets.video_utils import (  # noqa: E402
    _get_bundled_svt_av1_version,
    _is_affected_macos_svt_av1,
    _warn_if_macos_svt_av1_sigtrap_risk,
    apply_rgb_transforms,
    convert_image_depth_units,
    encode_video_frames,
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


class TestMacOSSvtAv1SigtrapGuard:
    """Unit tests for the macOS Apple Silicon bundled SVT-AV1 < 4.3.0 SIGTRAP warning guard."""

    @pytest.mark.parametrize(
        ("filenames", "expected"),
        [
            (["libSvtAv1Enc.3.0.0.dylib"], (3, 0, 0)),
            (["libSvtAv1Enc.4.2.0.dylib"], (4, 2, 0)),
            (["libSvtAv1Enc.4.3.0.dylib"], (4, 3, 0)),
            (["libSvtAv1Enc.3.dylib"], (3, 0, 0)),
            (["libSvtAv1Enc.4.3.dylib"], (4, 3, 0)),
            (["libSvtAv1Enc.4.dylib", "libSvtAv1Enc.4.3.0.dylib"], (4, 3, 0)),
            (["libavcodec.61.19.101.dylib"], None),
            ([], None),
        ],
    )
    def test_get_bundled_svt_av1_version(self, tmp_path, monkeypatch, filenames, expected):
        av_pkg = tmp_path / "av"
        dylibs = av_pkg / ".dylibs"
        dylibs.mkdir(parents=True)
        for name in filenames:
            (dylibs / name).touch()

        fake_av = types.SimpleNamespace(__file__=str(av_pkg / "__init__.py"))
        monkeypatch.setattr(video_utils, "av", fake_av)

        assert _get_bundled_svt_av1_version() == expected

    def test_get_bundled_svt_av1_version_handles_missing_dylibs_or_file(self, tmp_path, monkeypatch):
        fake_av_no_file = types.SimpleNamespace(__file__=None)
        monkeypatch.setattr(video_utils, "av", fake_av_no_file)
        assert _get_bundled_svt_av1_version() is None

        fake_av_no_dylibs = types.SimpleNamespace(__file__=str(tmp_path / "av" / "__init__.py"))
        monkeypatch.setattr(video_utils, "av", fake_av_no_dylibs)
        assert _get_bundled_svt_av1_version() is None

    @pytest.mark.parametrize(
        ("platform_name", "machine", "version", "expected"),
        [
            ("darwin", "arm64", (3, 0, 0), (True, (3, 0, 0))),
            ("darwin", "aarch64", (4, 2, 0), (True, (4, 2, 0))),
            ("darwin", "arm64", (4, 3, 0), (False, (4, 3, 0))),
            ("darwin", "arm64", (5, 0, 0), (False, (5, 0, 0))),
            ("darwin", "arm64", None, (False, None)),
            ("darwin", "x86_64", (3, 0, 0), (False, None)),
            ("linux", "aarch64", (3, 0, 0), (False, None)),
            ("win32", "AMD64", (3, 0, 0), (False, None)),
        ],
    )
    def test_is_affected_macos_svt_av1(self, monkeypatch, platform_name, machine, version, expected):
        monkeypatch.setattr(video_utils.sys, "platform", platform_name)
        monkeypatch.setattr(video_utils.platform, "machine", lambda: machine)
        monkeypatch.setattr(video_utils, "_get_bundled_svt_av1_version", lambda: version)

        assert _is_affected_macos_svt_av1() == expected

    def test_warn_emits_once_for_libsvtav1_on_affected_macos(self, monkeypatch, caplog):
        monkeypatch.setattr(video_utils, "_macos_svt_av1_warning_emitted", False)
        monkeypatch.setattr(video_utils.sys, "platform", "darwin")
        monkeypatch.setattr(video_utils.platform, "machine", lambda: "arm64")
        monkeypatch.setattr(video_utils, "_get_bundled_svt_av1_version", lambda: (3, 0, 0))

        with caplog.at_level(logging.WARNING, logger=video_utils.__name__):
            assert _warn_if_macos_svt_av1_sigtrap_risk("libsvtav1") is True
            assert _warn_if_macos_svt_av1_sigtrap_risk("libsvtav1") is False

        warnings_logged = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings_logged) == 1
        assert "SIGTRAP" in warnings_logged[0]
        assert "3.0.0" in warnings_logged[0]
        assert "4.3.0" in warnings_logged[0]
        assert "h264_videotoolbox" in warnings_logged[0]
        assert "#5308" in warnings_logged[0]

    def test_warn_skipped_for_non_svt_codecs(self, monkeypatch, caplog):
        monkeypatch.setattr(video_utils, "_macos_svt_av1_warning_emitted", False)
        monkeypatch.setattr(video_utils.sys, "platform", "darwin")
        monkeypatch.setattr(video_utils.platform, "machine", lambda: "arm64")
        monkeypatch.setattr(video_utils, "_get_bundled_svt_av1_version", lambda: (3, 0, 0))

        with caplog.at_level(logging.WARNING, logger=video_utils.__name__):
            assert _warn_if_macos_svt_av1_sigtrap_risk("h264") is False
            assert _warn_if_macos_svt_av1_sigtrap_risk("h264_videotoolbox") is False
            assert _warn_if_macos_svt_av1_sigtrap_risk("hevc") is False
            assert len(caplog.records) == 0
            # Non-SVT calls must not suppress the warning when libsvtav1 is later used.
            assert _warn_if_macos_svt_av1_sigtrap_risk("libsvtav1") is True
            assert len(caplog.records) == 1

    def test_warn_skipped_when_fixed_or_non_macos(self, monkeypatch, caplog):
        monkeypatch.setattr(video_utils, "_macos_svt_av1_warning_emitted", False)
        monkeypatch.setattr(video_utils.sys, "platform", "darwin")
        monkeypatch.setattr(video_utils.platform, "machine", lambda: "arm64")
        monkeypatch.setattr(video_utils, "_get_bundled_svt_av1_version", lambda: (4, 3, 0))

        with caplog.at_level(logging.WARNING, logger=video_utils.__name__):
            assert _warn_if_macos_svt_av1_sigtrap_risk("libsvtav1") is False

        monkeypatch.setattr(video_utils.sys, "platform", "linux")
        monkeypatch.setattr(video_utils, "_get_bundled_svt_av1_version", lambda: (3, 0, 0))

        with caplog.at_level(logging.WARNING, logger=video_utils.__name__):
            assert _warn_if_macos_svt_av1_sigtrap_risk("libsvtav1") is False

        assert len(caplog.records) == 0

    @pytest.mark.skipif(get_codec("libsvtav1") is None, reason="'libsvtav1' not in local FFmpeg build")
    def test_encode_video_frames_emits_warning_once(self, tmp_path, monkeypatch, caplog):
        imgs_dir = tmp_path / "imgs"
        imgs_dir.mkdir()
        for i in range(2):
            img = Image.fromarray(np.zeros((48, 64, 3), dtype=np.uint8))
            img.save(imgs_dir / f"frame-{i:06d}.png")

        monkeypatch.setattr(video_utils, "_macos_svt_av1_warning_emitted", False)
        monkeypatch.setattr(video_utils.sys, "platform", "darwin")
        monkeypatch.setattr(video_utils.platform, "machine", lambda: "arm64")
        monkeypatch.setattr(video_utils, "_get_bundled_svt_av1_version", lambda: (3, 0, 0))

        cfg = RGBEncoderConfig(vcodec="libsvtav1", preset=12)
        with caplog.at_level(logging.WARNING, logger=video_utils.__name__):
            encode_video_frames(imgs_dir, tmp_path / "out1.mp4", fps=30, video_encoder=cfg)
            encode_video_frames(imgs_dir, tmp_path / "out2.mp4", fps=30, video_encoder=cfg)

        assert (tmp_path / "out1.mp4").exists()
        assert (tmp_path / "out2.mp4").exists()
        sigtrap_warnings = [r.getMessage() for r in caplog.records if "SIGTRAP" in r.getMessage()]
        assert len(sigtrap_warnings) == 1
