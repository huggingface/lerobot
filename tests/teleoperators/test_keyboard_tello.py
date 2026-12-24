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

import enum
from unittest.mock import PropertyMock, patch

import pytest

from lerobot.robots.tello import TELLO_ACTION_KEYS
from lerobot.teleoperators.keyboard import KeyboardTelloTeleop, KeyboardTelloTeleopConfig
from lerobot.teleoperators.keyboard.teleop_keyboard import TELLO_KEY_BINDINGS

# Keys `lerobot-record` uses to end, re-record and stop episodes (see `utils/keyboard_input.py`).
RECORDING_KEYS = {"n", "r", "q", "left", "right", "esc"}


class Key(enum.Enum):
    """Stands in for pynput's `Key`, whose members are named after the key."""

    up = "up"
    down = "down"


@pytest.fixture
def teleop(tmp_path):
    with (
        patch("lerobot.teleoperators.keyboard.teleop_keyboard.require_package"),
        patch.object(KeyboardTelloTeleop, "is_connected", new_callable=PropertyMock, return_value=True),
    ):
        yield KeyboardTelloTeleop(KeyboardTelloTeleopConfig(calibration_dir=tmp_path))


def expected(forward=0.0, right=0.0, up=0.0, yaw=0.0) -> dict[str, float]:
    return dict(zip(TELLO_ACTION_KEYS, (forward, right, up, yaw), strict=True))


@pytest.mark.parametrize(
    "keys, action",
    [
        (["w"], expected(forward=1.0)),
        (["s"], expected(forward=-1.0)),
        (["d"], expected(right=1.0)),
        (["a"], expected(right=-1.0)),
        ([Key.up], expected(up=1.0)),
        ([Key.down], expected(up=-1.0)),
        (["x"], expected(yaw=1.0)),
        (["z"], expected(yaw=-1.0)),
        (["W", "D"], expected(forward=1.0, right=1.0)),
        (["w", "s"], expected()),
        ([], expected()),
    ],
)
def test_held_keys_map_to_axes(teleop, keys, action):
    for key in keys:
        teleop.event_queue.put((key, True))
    assert teleop.get_action() == action


def test_released_key_stops_its_axis(teleop):
    teleop.event_queue.put(("w", True))
    assert teleop.get_action() == expected(forward=1.0)
    teleop.event_queue.put(("w", False))
    assert teleop.get_action() == expected()


def test_disconnected_keyboard_commands_a_hover(teleop):
    with patch.object(KeyboardTelloTeleop, "is_connected", new_callable=PropertyMock, return_value=False):
        assert teleop.get_action() == expected()


def test_no_flight_key_is_a_recording_control():
    bound = {key for pair in TELLO_KEY_BINDINGS.values() for key in pair}
    assert not bound & RECORDING_KEYS
    assert TELLO_KEY_BINDINGS.keys() == set(TELLO_ACTION_KEYS)
