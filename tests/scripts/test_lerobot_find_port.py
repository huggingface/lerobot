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

from unittest.mock import Mock

import pytest

import lerobot.scripts.lerobot_find_port as port_module


@pytest.fixture
def port_scan(monkeypatch: pytest.MonkeyPatch) -> Mock:
    scan = Mock()
    monkeypatch.setattr(port_module, "find_available_ports", scan)
    monkeypatch.setattr("builtins.input", lambda: "")
    monkeypatch.setattr(port_module.time, "sleep", lambda _: None)
    return scan


@pytest.mark.parametrize(
    ("ports_before", "ports_after", "expected_port"),
    [
        (["COM3", "COM4"], ["COM4"], "COM3"),
        (["/dev/tty.usbmodem1", "/dev/tty.usbmodem2"], ["/dev/tty.usbmodem1"], "/dev/tty.usbmodem2"),
        (["COM3", "COM4", "COM5"], ["COM5", "COM4"], "COM3"),
        (["COM3", "COM4"], ["COM4", "COM5"], "COM3"),
    ],
    ids=["windows", "macos", "reordered-ports", "another-port-appears"],
)
def test_find_port_identifies_disconnected_device(
    port_scan: Mock,
    capsys: pytest.CaptureFixture[str],
    ports_before: list[str],
    ports_after: list[str],
    expected_port: str,
) -> None:
    port_scan.side_effect = [ports_before, ports_after]

    port_module.find_port()

    output = capsys.readouterr().out
    assert f"The port of this MotorsBus is '{expected_port}'" in output
    assert "Reconnect the USB cable." in output


@pytest.mark.parametrize(
    ("ports_before", "ports_after"),
    [
        (["COM3", "COM4"], ["COM3", "COM4"]),
        (["COM3", "COM4"], ["COM4", "COM3"]),
        ([], []),
        (["COM3"], ["COM3", "COM4"]),
    ],
    ids=["unchanged", "reordered-ports", "no-devices", "only-a-new-port"],
)
def test_find_port_rejects_no_disconnected_device(
    port_scan: Mock, ports_before: list[str], ports_after: list[str]
) -> None:
    port_scan.side_effect = [ports_before, ports_after]

    with pytest.raises(OSError, match="No difference was found"):
        port_module.find_port()


def test_find_port_rejects_multiple_disconnected_devices(port_scan: Mock) -> None:
    port_scan.side_effect = [["COM3", "COM4", "COM5"], ["COM5"]]

    with pytest.raises(OSError, match="More than one port was found") as exc_info:
        port_module.find_port()

    assert "COM3" in str(exc_info.value)
    assert "COM4" in str(exc_info.value)
