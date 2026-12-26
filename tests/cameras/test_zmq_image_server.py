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

from unittest.mock import Mock, patch

import pytest

pytest.importorskip("zmq", reason="pyzmq is required (install lerobot[pyzmq-dep])")

from lerobot.cameras.zmq import image_server


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(image_server, "OpenCVCamera", lambda config: Mock())
    monkeypatch.setattr(image_server.zmq, "Context", Mock())
    server = image_server.ImageServer({"cameras": {"head": {}, "wrist": {}}})
    head = Mock(spec=image_server.CameraCaptureThread)
    head.get_latest.return_value = ("frame", 1.0)
    server.capture_threads["head"] = head
    return server


def assert_server_released(server):
    server.capture_threads["head"].start.assert_called_once_with()
    server.capture_threads["head"].stop.assert_called_once_with()
    for camera in server.cameras.values():
        camera.disconnect.assert_called_once_with()
    server.socket.send_string.assert_not_called()
    server.socket.close.assert_called_once_with()
    server.context.term.assert_called_once_with()


def test_interrupt_while_waiting_for_first_frame_releases_resources(server):
    capture = Mock(spec=image_server.CameraCaptureThread)
    server.capture_threads["wrist"] = capture
    capture.get_latest.side_effect = KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        server.run()

    capture.stop.assert_called_once_with()
    assert_server_released(server)


def test_second_thread_start_failure_preserves_error_and_releases_resources(server):
    error = RuntimeError("cannot start thread")
    with (
        patch.object(image_server.threading.Thread, "start", side_effect=error),
        pytest.raises(RuntimeError) as exc_info,
    ):
        server.run()

    assert exc_info.value is error
    assert not server.capture_threads["wrist"].running
    assert_server_released(server)
