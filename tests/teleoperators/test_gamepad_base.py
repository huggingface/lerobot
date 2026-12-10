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

"""Base controls and joint jogging without a physical controller."""

import subprocess
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

import draccus
import pytest

from lerobot.teleoperators import TeleoperatorConfig
from lerobot.teleoperators.gamepad import (
    GamepadBaseTeleop,
    GamepadBaseTeleopConfig,
    teleop_gamepad_base as module,
)
from lerobot.teleoperators.joint_jog import JointJogConfig, JointJogger
from lerobot.teleoperators.keyboard import KeyboardBaseTeleop, KeyboardBaseTeleopConfig, KeyboardTeleop
from lerobot.teleoperators.utils import make_teleoperator_from_config
from lerobot.utils.errors import DeviceNotConnectedError


def test_registration_does_not_load_sdl():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import lerobot.teleoperators.gamepad; assert 'pygame' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def gamepad(tmp_path, monkeypatch):
    backend = MagicMock()
    backend.joystick.get_count.return_value = 1
    joystick = backend.joystick.Joystick.return_value
    joystick.get_numaxes.return_value = 4
    joystick.get_numbuttons.return_value = 8
    joystick.get_numhats.return_value = 1
    joystick.get_button.return_value = 1
    joystick.get_axis.side_effect = lambda index: {0: -0.5, 1: -1, 2: 1, 3: 0}[index]
    joystick.get_hat.return_value = (0, 0)
    backend.event.get.return_value = []
    monkeypatch.setattr(module, "_load_pygame", lambda: backend)
    teleop = GamepadBaseTeleop(GamepadBaseTeleopConfig(calibration_dir=tmp_path, deadzone=0.2))
    yield teleop, backend, joystick
    teleop.disconnect()


def test_mapping_deadzone_and_enable_release(gamepad):
    teleop, _, joystick = gamepad
    teleop.connect()
    assert teleop.get_action() == pytest.approx({"x.vel": 0.1, "y.vel": 0.0375, "theta.vel": -30})
    joystick.get_axis.return_value = 0.1
    joystick.get_axis.side_effect = None
    assert teleop.get_action() == dict.fromkeys(("x.vel", "y.vel", "theta.vel"), 0)
    joystick.get_axis.return_value = -1
    joystick.get_button.return_value = 0
    assert teleop.get_action() == dict.fromkeys(("x.vel", "y.vel", "theta.vel"), 0)


def test_no_device_and_invalid_axes_fail_before_connected(gamepad):
    teleop, backend, joystick = gamepad
    backend.joystick.get_count.return_value = 0
    with pytest.raises(DeviceNotConnectedError):
        teleop.connect()
    assert not teleop.is_connected
    backend.joystick.get_count.return_value = 1
    joystick.get_numaxes.return_value = 2
    with pytest.raises(ValueError, match="axis"):
        teleop.connect()
    assert not teleop.is_connected
    joystick.quit.assert_called_once()


def test_removed_device_and_nonfinite_input_fail(gamepad):
    teleop, backend, joystick = gamepad
    teleop.connect()
    joystick.get_axis.side_effect = lambda index: float("nan")
    with pytest.raises(ValueError, match="finite"):
        teleop.get_action()
    backend.event.get.return_value = [
        SimpleNamespace(type=backend.JOYDEVICEREMOVED, instance_id=joystick.get_instance_id())
    ]
    with pytest.raises(DeviceNotConnectedError, match="disconnected"):
        teleop.get_action()
    assert not teleop.is_connected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"deadzone": 1},
        {"deadzone": float("nan")},
        {"forward_axis": -1},
        {"enable_button": -1},
        {"linear_speed": float("inf")},
        {"angular_speed": -1},
        {"yaw_axis": 0},
        {"joint_jog": JointJogConfig(names=("joint.pos",)), "jog_axis": 2},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        GamepadBaseTeleopConfig(**kwargs)


def test_cli_factory(tmp_path):
    @dataclass
    class Config:
        teleop: TeleoperatorConfig

    config = draccus.parse(
        Config,
        args=["--teleop.type=gamepad_base", "--teleop.yaw_axis=3", f"--teleop.calibration_dir={tmp_path}"],
    )
    assert isinstance(make_teleoperator_from_config(config.teleop), GamepadBaseTeleop)


def test_joint_jog_starts_from_measurement_holds_and_bounds(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("lerobot.teleoperators.joint_jog.time.monotonic", lambda: clock[0])
    jogger = JointJogger(JointJogConfig(names=("arm.pos", "z.pos"), speed=10, limits={"arm.pos": (-1, 1)}))
    observation = {"arm.pos": 0.5, "z.pos": 23}
    with pytest.raises(RuntimeError, match="observation="):
        jogger.action(1)
    jogger.observe(observation)
    assert jogger.action(1) == observation
    clock[0] = 10  # A stalled loop never becomes a ten-second position jump.
    jogger.observe(observation)
    assert jogger.action(1) == {"arm.pos": 1, "z.pos": 23}
    jogger.observe(observation)
    assert jogger.action(0) == {"arm.pos": 1, "z.pos": 23}
    clock[0] += 0.1
    jogger.observe(observation)
    assert jogger.action(1, 1)["z.pos"] == pytest.approx(24)
    jogger.observe(observation)
    assert jogger.action(0, 1)["arm.pos"] == 1  # Held selection does not cycle.
    jogger.reset()
    jogger.observe(observation)
    assert jogger.action(0) == observation


def test_keyboard_joint_jog_and_base_can_coexist(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("lerobot.teleoperators.joint_jog.time.monotonic", lambda: clock[0])
    config = KeyboardBaseTeleopConfig(calibration_dir=tmp_path, joint_jog=JointJogConfig(names=("arm.pos",)))
    with patch("lerobot.teleoperators.keyboard.teleop_keyboard.require_package"):
        teleop = KeyboardBaseTeleop(config)
    with patch.object(KeyboardTeleop, "is_connected", new_callable=PropertyMock, return_value=True):
        teleop.get_action(observation={"arm.pos": 10})
        clock[0] = 0.1
        teleop.event_queue.put(("w", True))
        teleop.event_queue.put(("i", True))
        assert teleop.get_action(observation={"arm.pos": 10}) == {
            "x.vel": 0.1,
            "y.vel": 0,
            "theta.vel": 0,
            "arm.pos": 10.5,
        }


def test_gamepad_joint_jog_uses_spare_axis_and_hat(gamepad, monkeypatch):
    teleop, _, joystick = gamepad
    config = JointJogConfig(names=("arm.pos", "z.pos"))
    teleop.config.joint_jog = config
    teleop._jogger = JointJogger(config)
    clock = [0.0]
    monkeypatch.setattr("lerobot.teleoperators.joint_jog.time.monotonic", lambda: clock[0])
    teleop.connect()
    teleop.get_action(observation={"arm.pos": 2, "z.pos": 20})
    clock[0] = 0.1
    joystick.get_hat.return_value = (1, 0)
    joystick.get_axis.side_effect = lambda index: -1 if index == 3 else 0
    assert teleop.get_action(observation={"arm.pos": 2, "z.pos": 20})["z.pos"] == 20.5
    joystick.get_button.return_value = 0
    assert teleop.get_action(observation={"arm.pos": 2, "z.pos": 20})["z.pos"] == 20.5
