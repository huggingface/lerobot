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

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("zmq", reason="pyzmq is required (install lerobot[pyzmq-dep])")

from lerobot.cameras.zmq import image_server


def test_image_server_keeps_sending_pictures_when_the_wall_clock_is_set_back(monkeypatch):
    """The clock is set back a minute while the fifth message goes out, and the camera goes on."""
    now, set_back, messages, sleeps = 1000.0, 0.0, [], []
    head = SimpleNamespace(
        start=lambda: None, stop=lambda: None, get_latest=lambda: (f"picture at {now}", now - set_back)
    )

    def send_string(message, flags):
        nonlocal now, set_back
        messages.append(json.loads(message))
        now += 0.001
        if len(messages) == 5:
            set_back = 60.0

    def sleep(seconds):
        nonlocal now
        sleeps.append(seconds)
        now += seconds
        if len(messages) == 10:
            raise KeyboardInterrupt

    clock = SimpleNamespace(perf_counter=lambda: now, time=lambda: now - set_back, sleep=sleep)
    monkeypatch.setattr(image_server, "time", clock)
    monkeypatch.setattr(image_server.zmq, "Context", MagicMock())
    server = image_server.ImageServer({"fps": 30})
    server.capture_threads["head"] = head
    server.socket.send_string = send_string

    server.run()

    assert all("head" in message["images"] for message in messages)
    assert max(sleeps) <= 1 / 30
