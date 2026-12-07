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

import os
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lerobot.processor.gamepad_base_processor import GamepadToBaseActionProcessorStep
from lerobot.teleoperators.gamepad import GamepadTeleop, GamepadTeleopConfig, gamepad_utils
from lerobot.teleoperators.utils import TeleopEvents
from lerobot.utils.errors import DeviceNotConnectedError


@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
def test_sdl_platform_defaults_before_initialization(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    hints = {"SDL_JOYSTICK_HIDAPI": "0", "SDL_JOYSTICK_MFI": "0", "SDL_JOYSTICK_IOKIT": "1"}
    monkeypatch.setattr(gamepad_utils.os, "environ", {})
    monkeypatch.setattr(gamepad_utils.sys, "platform", platform)
    monkeypatch.setattr(gamepad_utils, "require_package", lambda *args, **kwargs: None)
    pygame = MagicMock()
    sdl = MagicMock()
    sdl.get_count.return_value = 0
    pygame.init.side_effect = lambda: (
        all(os.environ.get(key) == (value if platform == "darwin" else None) for key, value in hints.items())
        or pytest.fail("Backend defaults must be applied before SDL initializes")
    )
    monkeypatch.setattr(gamepad_utils, "pygame", pygame)
    monkeypatch.setattr(gamepad_utils, "sdl_controller", sdl)
    backend = gamepad_utils.GamepadController()
    backend.start()
    assert not backend.running
    backend.stop()


def test_sdl_macos_preserves_explicit_backends(
    monkeypatch: pytest.MonkeyPatch, sdl_gamepad: SimpleNamespace
) -> None:
    monkeypatch.setattr(gamepad_utils.sys, "platform", "darwin")
    for key, value in (("SDL_JOYSTICK_HIDAPI", "1"), ("SDL_JOYSTICK_MFI", "1"), ("SDL_JOYSTICK_IOKIT", "0")):
        monkeypatch.setenv(key, value)
    sdl_gamepad.backend.start()
    assert os.environ["SDL_JOYSTICK_HIDAPI"] == "1"
    assert os.environ["SDL_JOYSTICK_MFI"] == "1"
    assert os.environ["SDL_JOYSTICK_IOKIT"] == "0"


@pytest.fixture
def sdl_gamepad(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """Use distinct symbolic constants so hardcoded joystick indices cannot pass."""
    pygame = MagicMock(error=RuntimeError)
    for index, name in enumerate(
        (
            "CONTROLLER_AXIS_LEFTX",
            "CONTROLLER_AXIS_LEFTY",
            "CONTROLLER_AXIS_RIGHTX",
            "CONTROLLER_AXIS_RIGHTY",
            "CONTROLLER_AXIS_TRIGGERLEFT",
            "CONTROLLER_AXIS_TRIGGERRIGHT",
            "CONTROLLER_BUTTON_A",
            "CONTROLLER_BUTTON_X",
            "CONTROLLER_BUTTON_Y",
            "CONTROLLER_BUTTON_RIGHTSHOULDER",
            "CONTROLLERBUTTONDOWN",
            "CONTROLLERBUTTONUP",
            "CONTROLLERDEVICEREMOVED",
        ),
        start=10,
    ):
        setattr(pygame, name, index)
    pygame.event.get.return_value = []
    sdl = MagicMock()
    sdl.get_count.return_value = 2
    sdl.is_controller.side_effect = lambda index: index == 1
    device = sdl.Controller.return_value
    device.as_joystick.return_value.get_instance_id.return_value = 42
    device.attached.return_value = True
    device.get_button.return_value = False
    axes: dict[int, int] = {}
    device.get_axis.side_effect = lambda axis: axes.get(axis, 0)
    monkeypatch.setattr(gamepad_utils, "pygame", pygame)
    monkeypatch.setattr(gamepad_utils, "sdl_controller", sdl)
    monkeypatch.setattr(gamepad_utils, "require_package", lambda *args, **kwargs: None)
    backend = gamepad_utils.GamepadController()
    backend.start()
    try:
        yield SimpleNamespace(backend=backend, pygame=pygame, sdl=sdl, device=device, axes=axes)
    finally:
        backend.stop()


@pytest.mark.parametrize("axis,expected_z", [("x", -1.0), ("y", 1.0)])
def test_sdl_selects_mapped_device_and_normalizes_sticks(
    sdl_gamepad: SimpleNamespace, axis: str, expected_z: float
) -> None:
    g = sdl_gamepad
    g.sdl.Controller.assert_called_once_with(1)
    g.backend.right_stick_axis = axis
    g.axes.update(
        {
            g.pygame.CONTROLLER_AXIS_LEFTX: 16384,
            g.pygame.CONTROLLER_AXIS_LEFTY: -32768,
            g.pygame.CONTROLLER_AXIS_RIGHTX: 32767,
            g.pygame.CONTROLLER_AXIS_RIGHTY: -32768,
        }
    )
    assert g.backend.get_deltas() == pytest.approx((1.0, -16384 / 32767, expected_z))
    g.axes.update(dict.fromkeys(g.axes, 1000))
    assert g.backend.get_deltas() == (0.0, 0.0, 0.0)
    g.pygame.joystick.Joystick.assert_not_called()


@pytest.mark.parametrize("count", [0, 2])
def test_sdl_rejects_missing_or_unmapped_devices(
    sdl_gamepad: SimpleNamespace, tmp_path: Path, count: int
) -> None:
    g = sdl_gamepad
    g.backend.stop()
    g.sdl.Controller.reset_mock()
    g.sdl.get_count.return_value = count
    g.sdl.is_controller.side_effect = lambda _: False
    pad = GamepadTeleop(GamepadTeleopConfig(calibration_dir=tmp_path))
    with pytest.raises(DeviceNotConnectedError):
        pad.connect()
    assert not pad.is_connected
    g.sdl.Controller.assert_not_called()
    g.sdl.quit.assert_called()


@pytest.mark.parametrize(
    "button,event",
    [("A", TeleopEvents.FAILURE), ("X", TeleopEvents.RERECORD_EPISODE), ("Y", TeleopEvents.SUCCESS)],
)
def test_sdl_episode_buttons_survive_release_and_are_consumed_once(
    sdl_gamepad: SimpleNamespace, button: str, event: TeleopEvents
) -> None:
    g = sdl_gamepad
    button_id = getattr(g.pygame, f"CONTROLLER_BUTTON_{button}")
    g.pygame.event.get.return_value = [
        SimpleNamespace(type=g.pygame.CONTROLLERBUTTONDOWN, instance_id=42, button=button_id),
        SimpleNamespace(type=g.pygame.CONTROLLERBUTTONUP, instance_id=42, button=button_id),
        SimpleNamespace(
            type=g.pygame.CONTROLLERBUTTONDOWN, instance_id=99, button=g.pygame.CONTROLLER_BUTTON_A
        ),
        SimpleNamespace(type=g.pygame.CONTROLLERDEVICEREMOVED, instance_id=99),
    ]
    g.backend.update()
    g.pygame.event.get.return_value = []
    g.backend.update()  # get_action() and get_teleop_events() both update the backend.
    assert g.backend.get_episode_end_status() == event
    assert g.backend.get_episode_end_status() is None
    assert g.backend.running


def test_sdl_polls_intervention_and_triggers_without_events(sdl_gamepad: SimpleNamespace) -> None:
    g = sdl_gamepad
    g.device.get_button.side_effect = lambda button: button == g.pygame.CONTROLLER_BUTTON_RIGHTSHOULDER
    g.axes[g.pygame.CONTROLLER_AXIS_TRIGGERRIGHT] = 32768
    g.backend.update()
    assert g.backend.should_intervene()
    assert g.backend.gripper_command() == "open"
    g.axes[g.pygame.CONTROLLER_AXIS_TRIGGERRIGHT] = 0
    g.axes[g.pygame.CONTROLLER_AXIS_TRIGGERLEFT] = 32768
    g.backend.update()
    assert g.backend.gripper_command() == "close"
    g.axes.clear()
    g.device.get_button.side_effect = lambda _: False
    g.backend.update()
    assert not g.backend.should_intervene()
    assert g.backend.gripper_command() == "stay"


@pytest.mark.parametrize("failure", ["removed", "detached", "button_read", "axis_read"])
def test_sdl_disconnects_clear_commands(sdl_gamepad: SimpleNamespace, failure: str) -> None:
    g = sdl_gamepad
    g.backend.intervention_flag = g.backend.open_gripper_command = g.backend.close_gripper_command = True
    g.backend.episode_end_status = TeleopEvents.SUCCESS
    g.axes[g.pygame.CONTROLLER_AXIS_LEFTY] = -32768
    assert g.backend.get_deltas()[0] == 1.0
    if failure == "removed":
        g.pygame.event.get.return_value = [
            SimpleNamespace(type=g.pygame.CONTROLLERDEVICEREMOVED, instance_id=42)
        ]
    elif failure == "detached":
        g.device.attached.return_value = False
    elif failure == "button_read":
        g.device.get_button.side_effect = RuntimeError("disconnected")
    else:
        g.device.get_axis.side_effect = RuntimeError("disconnected")
        assert g.backend.get_deltas() == (0.0, 0.0, 0.0)
    g.backend.update()
    assert g.backend.get_deltas() == (0.0, 0.0, 0.0)
    assert not g.backend.running
    assert not g.backend.should_intervene()
    assert not g.backend.open_gripper_command and not g.backend.close_gripper_command
    assert g.backend.get_episode_end_status() is None


@pytest.mark.parametrize("axis,expected_z,failure", [("x", -0.5, "read_error"), ("y", 0.25, "short_report")])
def test_hid_clears_stale_motion_and_buttons_but_preserves_empty_reads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, axis: str, expected_z: float, failure: str
) -> None:
    monkeypatch.setattr(gamepad_utils, "require_package", lambda *args, **kwargs: None)
    hid = MagicMock()
    hid.enumerate.return_value = [{"product_string": "Logitech RumblePad 2", "path": b"test"}]
    device = hid.device.return_value
    monkeypatch.setattr(gamepad_utils, "hid", hid)
    pad = GamepadTeleop(
        GamepadTeleopConfig(hidapi_fallback=True, right_stick_axis=axis, calibration_dir=tmp_path)
    )
    mapping = GamepadToBaseActionProcessorStep()
    try:
        pad.connect()
        backend = pad.gamepad
        # A valid report followed by empty nonblocking reads must retain the held sticks.
        device.read.side_effect = [[0, 128, 0, 192, 96, 128, 14, 0], *([[]] * 9)]
        moving = pad.get_action()
        assert (moving["delta_x"], moving["delta_y"], moving["delta_z"]) == (1.0, 0.0, expected_z)
        assert backend.should_intervene()
        device.read.side_effect = None
        device.read.return_value = []
        assert pad.get_action() == moving
        backend.open_gripper_command = backend.close_gripper_command = True
        backend.episode_end_status = TeleopEvents.SUCCESS
        if failure == "read_error":
            device.read.side_effect = OSError("disconnected")
        else:
            device.read.return_value = [0, 128]
        stopped = pad.get_action()
        assert mapping.action(stopped) == {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0, "gripper": 1}
        assert not backend.running
        assert (backend.left_x, backend.left_y, backend.right_x, backend.right_y) == (0.0, 0.0, 0.0, 0.0)
        assert not backend.open_gripper_command and not backend.close_gripper_command
        assert not any(pad.get_teleop_events().values())
        reads = device.read.call_count
        assert pad.get_action() == stopped
        assert device.read.call_count == reads
    finally:
        pad.disconnect()
    device.close.assert_called_once()
    assert not pad.is_connected
