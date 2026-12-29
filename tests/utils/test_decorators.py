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

import inspect

import pytest

from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError


class FakeDevice:
    def __init__(self, is_connected: bool) -> None:
        self.is_connected = is_connected
        self.calls: list[tuple[object, bool]] = []
        self.error: Exception | None = None

    def operation(self, value: object, *, enabled: bool = False) -> object:
        """Perform a pretend device operation."""
        self.calls.append((value, enabled))
        if self.error is not None:
            raise self.error
        return value


@pytest.fixture(
    params=[check_if_not_connected, check_if_already_connected],
    ids=["requires-connection", "requires-disconnection"],
)
def device(request: pytest.FixtureRequest) -> FakeDevice:
    connection_check = request.param

    class GuardedDevice(FakeDevice):
        operation = connection_check(FakeDevice.operation)

    return GuardedDevice(is_connected=connection_check is check_if_not_connected)


def test_connection_check_forwards_arguments_and_return_value(device: FakeDevice) -> None:
    value = object()

    assert device.operation(value, enabled=True) is value
    assert device.calls == [(value, True)]


def test_connection_check_blocks_invalid_state_without_calling_operation(device: FakeDevice) -> None:
    device.is_connected = not device.is_connected
    expected_error = DeviceAlreadyConnectedError if device.is_connected else DeviceNotConnectedError

    with pytest.raises(expected_error) as exc_info:
        device.operation("blocked", enabled=True)

    assert type(device).__name__ in str(exc_info.value)
    if not device.is_connected:
        assert ".connect()" in str(exc_info.value)
    assert device.calls == []


def test_connection_check_rechecks_state_after_success(device: FakeDevice) -> None:
    operation = device.operation
    operation("first")
    device.is_connected = not device.is_connected

    with pytest.raises(ConnectionError):
        operation("blocked")

    assert device.calls == [("first", False)]


def test_connection_check_allows_retry_after_state_is_corrected(device: FakeDevice) -> None:
    operation = device.operation
    device.is_connected = not device.is_connected

    with pytest.raises(ConnectionError):
        operation("blocked")

    device.is_connected = not device.is_connected
    value = object()
    assert operation(value) is value
    assert device.calls == [(value, False)]


def test_connection_check_preserves_operation_exception(device: FakeDevice) -> None:
    error = RuntimeError("Device operation failed")
    device.error = error

    with pytest.raises(RuntimeError) as exc_info:
        device.operation("attempt")

    assert exc_info.value is error
    assert device.calls == [("attempt", False)]


def test_connection_check_preserves_method_metadata(device: FakeDevice) -> None:
    method = type(device).operation

    assert method.__name__ == FakeDevice.operation.__name__
    assert method.__doc__ == FakeDevice.operation.__doc__
    assert method.__wrapped__ is FakeDevice.operation
    assert inspect.signature(method) == inspect.signature(FakeDevice.operation)
