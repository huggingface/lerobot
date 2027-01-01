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

from unittest.mock import MagicMock

import pytest

from lerobot.utils.errors import DeviceAlreadyConnectedError
from lerobot.utils.lifecycle import DeviceContext


class FakeDevice(DeviceContext):
    is_connected = False

    def __init__(self, connect_error=None, disconnect_error=None):
        self.open = MagicMock(side_effect=connect_error)
        self.close = MagicMock(side_effect=disconnect_error)

    def connect(self) -> None:
        self.open()

    def disconnect(self) -> None:
        self.close()


def test_context_connects_on_entry_and_disconnects_on_exit():
    device = FakeDevice()

    with device as entered:
        assert entered is device
        device.open.assert_called_once_with()
        device.close.assert_not_called()

    device.close.assert_called_once_with()


def test_context_entry_propagates_a_connect_failure_without_extra_cleanup():
    # `connect()` is responsible for releasing what it acquired (see `idempotent_connect`),
    # so the context manager does not disconnect on top of it.
    connect_error = RuntimeError("connect failed")
    device = FakeDevice(connect_error=connect_error)

    with pytest.raises(RuntimeError, match="connect failed") as exc_info, device:
        pass

    assert exc_info.value is connect_error
    device.close.assert_not_called()


def test_context_exit_reports_a_cleanup_failure():
    disconnect_error = OSError("cleanup failed")
    device = FakeDevice(disconnect_error=disconnect_error)

    with pytest.raises(OSError, match="cleanup failed") as exc_info, device:
        pass

    assert exc_info.value is disconnect_error
    assert any("while exiting the context" in note for note in exc_info.value.__notes__)


def test_context_exit_reports_body_and_cleanup_failures():
    body_error = RuntimeError("body failed")
    disconnect_error = OSError("cleanup failed")
    device = FakeDevice(disconnect_error=disconnect_error)

    with pytest.raises(BaseExceptionGroup) as exc_info, device:
        raise body_error

    assert exc_info.value.exceptions == (body_error, disconnect_error)


def test_context_does_not_take_ownership_of_an_open_connection():
    device = FakeDevice()
    device.is_connected = True

    with pytest.raises(DeviceAlreadyConnectedError), device:
        pytest.fail("entered a context on an open device")

    device.open.assert_not_called()
    device.close.assert_not_called()
