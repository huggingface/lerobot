#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

from types import SimpleNamespace
from unittest.mock import patch

import pytest

import lerobot
from lerobot.utils import import_utils
from lerobot.utils.import_utils import _require_package_cache, is_torchcodec_available, require_package


def test_version():
    """Verify the package exposes a version string."""
    assert isinstance(lerobot.__version__, str)
    assert len(lerobot.__version__) > 0


def test_require_package_raises_when_missing():
    """require_package raises ImportError with install instructions when a package is missing."""
    with patch("lerobot.utils.import_utils.is_package_available", return_value=False):
        # Clear the cache so the mock takes effect
        _require_package_cache.clear()
        try:
            with pytest.raises(ImportError, match=r"pip install 'lerobot\[dataset\]'"):
                require_package("datasets", extra="dataset")
        finally:
            _require_package_cache.clear()


def test_require_package_passes_when_available():
    """require_package does not raise when the package is installed."""
    with patch("lerobot.utils.import_utils.is_package_available", return_value=True):
        _require_package_cache.clear()
        try:
            # Should not raise
            require_package("datasets", extra="dataset")
        finally:
            _require_package_cache.clear()


def test_require_package_error_message_includes_uv():
    """Error message includes both pip and uv install commands."""
    with patch("lerobot.utils.import_utils.is_package_available", return_value=False):
        _require_package_cache.clear()
        try:
            with pytest.raises(ImportError, match=r"uv pip install"):
                require_package("grpcio", extra="grpcio-dep", import_name="grpc")
        finally:
            _require_package_cache.clear()


@pytest.mark.parametrize(
    ("installed", "import_error", "ffmpeg_major_version", "expected"),
    [
        pytest.param(False, None, None, False, id="not-installed"),
        pytest.param(
            True, OSError("libavcodec.so.61: cannot open shared object file"), None, False, id="import-fails"
        ),
        pytest.param(True, None, None, False, id="ffmpeg-missing"),
        pytest.param(True, None, 7, True, id="available"),
    ],
)
def test_is_torchcodec_available(monkeypatch, installed, import_error, ffmpeg_major_version, expected):
    """Availability requires an installed torchcodec that also loaded its FFmpeg libraries."""

    def find_spec(name, *args, **kwargs):
        assert name == "torchcodec"
        return object() if installed else None

    def import_module(name, *args, **kwargs):
        assert name == "torchcodec._core"
        if import_error is not None:
            raise import_error
        return SimpleNamespace(ffmpeg_major_version=ffmpeg_major_version)

    monkeypatch.setattr(
        import_utils,
        "importlib",
        SimpleNamespace(util=SimpleNamespace(find_spec=find_spec), import_module=import_module),
    )
    assert is_torchcodec_available() is expected
