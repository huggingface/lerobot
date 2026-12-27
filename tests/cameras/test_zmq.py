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

import base64
from threading import Event
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from lerobot.cameras.zmq import ZMQCamera, ZMQCameraConfig
from lerobot.utils.errors import DeviceNotConnectedError


@pytest.fixture
def stream():
    zmq = pytest.importorskip("zmq")
    camera = ZMQCamera(ZMQCameraConfig(server_address="localhost", camera_name="wrist", timeout_ms=100))
    with zmq.Context() as context, context.socket(zmq.PAIR) as sender, context.socket(zmq.PAIR) as receiver:
        sender.bind("inproc://cameras")
        receiver.connect("inproc://cameras")
        receiver.setsockopt(zmq.RCVTIMEO, camera.timeout_ms)
        camera.context = context
        camera.socket = receiver
        camera._connected = True
        try:
            yield camera, sender
        finally:
            camera._connected = False


def jpeg(value):
    ok, data = cv2.imencode(".jpg", np.full((8, 8, 3), value, dtype=np.uint8))
    assert ok
    return base64.b64encode(data).decode("ascii")


def test_named_camera_waits_for_its_frame(stream):
    camera, sender = stream
    sender.send_json({"images": {"head": jpeg(20)}})
    sender.send_json({"images": {}})
    sender.send_json({"images": {"head": jpeg(30), "wrist": jpeg(180)}})
    assert np.all(camera._read_from_hardware() == 180)


def test_other_camera_does_not_satisfy_timeout(stream):
    camera, sender = stream
    sender.send_json({"images": {"head": jpeg(20)}})
    with pytest.raises(TimeoutError, match=r"only sent \['head'\]"):
        camera._read_from_hardware()


@pytest.mark.parametrize("head_streaming", [True, False])
def test_disconnect_interrupts_pending_read(stream, head_streaming: bool) -> None:
    camera, sender = stream
    camera.timeout_ms = 5000
    camera.stop_event = Event()
    if head_streaming:
        sender.send_json({"images": {"head": jpeg(20)}})

    def stop_during_poll(timeout: int, flags: int) -> int:
        assert 0 < timeout <= 100
        camera.stop_event.set()
        return flags if head_streaming else 0

    with (
        patch.object(camera.socket, "poll", side_effect=stop_during_poll),
        pytest.raises(DeviceNotConnectedError),
    ):
        camera._read_from_hardware()


def test_silent_camera_uses_full_read_timeout(stream) -> None:
    camera, _ = stream
    camera.timeout_ms = 250
    with (
        patch("lerobot.cameras.zmq.camera_zmq.time") as clock,
        patch.object(camera.socket, "poll", return_value=0) as poll,
    ):
        clock.monotonic.side_effect = [0, 0, 0.1, 0.2, 0.25]
        with pytest.raises(TimeoutError, match="timeout after 250ms"):
            camera._read_from_hardware()
    assert [call.args[0] for call in poll.call_args_list] == [100, 100, 50]


def test_default_camera_accepts_single_stream(stream):
    camera, sender = stream
    camera.camera_name = ZMQCameraConfig(server_address="localhost").camera_name
    sender.send_json({"images": {"head": jpeg(20)}})
    assert np.all(camera._read_from_hardware() == 20)
