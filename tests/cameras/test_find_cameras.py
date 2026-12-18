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

import sys
from unittest.mock import Mock, call

import cv2
import pytest

from lerobot.cameras import Cv2Backends
from lerobot.cameras.opencv import camera_opencv
from lerobot.scripts import lerobot_find_cameras as finder


@pytest.mark.parametrize(
    ("backend_args", "expected_backend"),
    [([], Cv2Backends.ANY), (["--opencv-backend", "DSHOW"], Cv2Backends.DSHOW)],
)
def test_cli_uses_same_backend_for_discovery_and_capture(
    monkeypatch, tmp_path, backend_args, expected_backend
):
    opened = Mock()
    released = Mock()

    class FakeVideoCapture:
        def __init__(self, index, backend=Cv2Backends.ANY):
            self.index = index
            self.backend = backend
            opened(index, backend)

        def isOpened(self):  # noqa: N802
            return True

        def get(self, _property):
            return 0

        def getBackendName(self):  # noqa: N802
            return "DSHOW"

        def release(self):
            released(self.index, self.backend)

    monkeypatch.setattr(camera_opencv.platform, "system", lambda: "Windows")
    monkeypatch.setattr(camera_opencv, "MAX_OPENCV_INDEX", 1)
    monkeypatch.setattr(cv2, "VideoCapture", FakeVideoCapture)
    monkeypatch.setattr(finder.OpenCVCamera, "_start_read_thread", Mock())
    monkeypatch.setattr(finder, "init_logging", Mock())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lerobot-find-cameras",
            "opencv",
            "--output-dir",
            str(tmp_path),
            "--record-time-s",
            "0",
            "--warmup-s",
            "0",
        ]
        + backend_args,
    )

    finder.main()

    assert opened.call_args_list == [call(0, expected_backend)] * 2
    assert released.call_args_list == opened.call_args_list


def test_cli_rejects_opencv_backend_for_realsense(monkeypatch, capsys):
    monkeypatch.setattr(finder, "init_logging", Mock())
    monkeypatch.setattr(finder, "save_images_from_all_cameras", save := Mock())
    monkeypatch.setattr(sys, "argv", ["lerobot-find-cameras", "realsense", "--opencv-backend", "DSHOW"])

    with pytest.raises(SystemExit, match="2"):
        finder.main()

    assert "only applies to OpenCV" in capsys.readouterr().err
    save.assert_not_called()
