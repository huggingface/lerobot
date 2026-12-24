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
"""Tests for the Tello drone against a fake DJITelloPy, so they need neither the SDK nor a drone."""

import math
import time
from unittest.mock import patch

import numpy as np
import pytest

from lerobot.robots.tello import TELLO_ACTION_KEYS, Tello, TelloConfig

NEUTRAL = (0, 0, 0, 0)


class FakeFrameReader:
    """Serves DJITelloPy's black placeholder on the first read, then a decoded 960x720 frame."""

    def __init__(self) -> None:
        self._frames = [np.zeros((300, 400, 3), dtype=np.uint8), np.full((720, 960, 3), 7, dtype=np.uint8)]

    @property
    def frame(self) -> np.ndarray:
        return self._frames.pop(0) if len(self._frames) > 1 else self._frames[0]


class FakeTelloSDK:
    """Records what the robot asks of the drone."""

    def __init__(self) -> None:
        self.battery = 80
        self.calls: list[str] = []
        self.rc: list[tuple[int, ...]] = []
        self.fail_on: str | None = None

    def _call(self, name: str) -> None:
        self.calls.append(name)
        if name == self.fail_on:
            raise RuntimeError(f"{name} failed")

    def connect(self) -> None:
        self._call("connect")

    def get_battery(self) -> int:
        return self.battery

    def streamon(self) -> None:
        self._call("streamon")

    def get_frame_read(self) -> FakeFrameReader:
        return FakeFrameReader()

    def takeoff(self) -> None:
        self._call("takeoff")

    def land(self) -> None:
        self._call("land")

    def end(self) -> None:
        self._call("end")

    def send_rc_control(self, *sticks: int) -> None:
        self.rc.append(sticks)

    def get_distance_tof(self) -> int:
        return 87


@pytest.fixture
def sdk():
    fake = FakeTelloSDK()
    with (
        patch("lerobot.robots.tello.tello.require_package"),
        patch("lerobot.robots.tello.tello.TelloSDK", create=True) as sdk_class,
    ):
        sdk_class.return_value = fake
        yield fake


@pytest.fixture
def tello(sdk):
    robot = Tello(TelloConfig())
    robot.connect()
    yield robot
    if robot.is_connected:
        robot.disconnect()


def action(forward=0.0, right=0.0, up=0.0, yaw=0.0) -> dict[str, float]:
    return dict(zip(TELLO_ACTION_KEYS, (forward, right, up, yaw), strict=True))


def test_actions_are_scaled_and_sent_in_sdk_order(tello, sdk):
    sent = tello.send_action(action(forward=1.0, right=-0.4, up=0.5, yaw=0.2))

    # The SDK takes left/right first; `max_speed` defaults to 25.
    assert sdk.rc[-1] == (-10, 25, 12, 5)
    # Returns what was applied after rounding to integer sticks: 0.5 * 25 = 12.5 rounds to 12.
    assert sent == action(forward=1.0, right=-0.4, up=0.48, yaw=0.2)


def test_out_of_range_actions_are_clipped(tello, sdk):
    sent = tello.send_action(action(forward=3.0, yaw=-2.0))

    assert sdk.rc[-1] == (0, 25, 0, -25)
    assert sent == action(forward=1.0, yaw=-1.0)


@pytest.mark.parametrize(
    "bad_action, error",
    [(action(forward=math.nan), ValueError), ({"forward.vel": 1.0}, KeyError)],
)
def test_invalid_actions_send_nothing(tello, sdk, bad_action, error):
    sent_before = len(sdk.rc)
    with pytest.raises(error):
        tello.send_action(bad_action)
    assert len(sdk.rc) == sent_before


def test_hold_sends_neutral_sticks(tello, sdk):
    tello.send_action(action(forward=1.0))
    tello.hold()
    assert sdk.rc[-1] == NEUTRAL


def test_watchdog_sends_neutral_sticks_when_actions_stop(sdk):
    robot = Tello(TelloConfig(command_timeout_s=0.05))
    robot.connect()
    try:
        robot.send_action(action(forward=1.0))
        deadline = time.monotonic() + 2.0
        while sdk.rc[-1] != NEUTRAL and time.monotonic() < deadline:
            time.sleep(0.01)
        assert sdk.rc[-1] == NEUTRAL
    finally:
        robot.disconnect()


def test_observation_is_a_resized_frame_and_the_tof_height(tello):
    observation = tello.get_observation()

    assert observation.keys() == tello.observation_features.keys()
    assert observation["camera_front"].shape == tello.observation_features["camera_front"] == (480, 640, 3)
    assert observation["height"] == 87.0


def test_disconnect_lands_after_takeoff(sdk):
    robot = Tello(TelloConfig(takeoff=True))
    robot.connect()
    robot.send_action(action(forward=1.0))
    robot.disconnect()

    assert sdk.calls[-3:] == ["takeoff", "land", "end"]
    assert sdk.rc[-1] == NEUTRAL


def test_low_battery_refuses_takeoff_and_releases_the_drone(sdk):
    sdk.battery = 10
    robot = Tello(TelloConfig(takeoff=True))

    with pytest.raises(RuntimeError, match="battery"):
        robot.connect()
    assert "takeoff" not in sdk.calls
    assert sdk.calls[-1] == "end"
    assert not robot.is_connected


@pytest.mark.parametrize(
    "failing, landed",
    [("streamon", False), ("takeoff", True)],
)
def test_failed_startup_releases_the_drone(sdk, failing, landed):
    """A takeoff that fails may still leave the drone airborne, so it is landed anyway."""
    sdk.fail_on = failing
    robot = Tello(TelloConfig(takeoff=True))

    with pytest.raises(RuntimeError, match=failing):
        robot.connect()
    assert ("land" in sdk.calls) is landed
    assert sdk.calls[-1] == "end"
    assert not robot.is_connected


@pytest.mark.parametrize("kwargs", [{"max_speed": 0}, {"max_speed": 101}, {"command_timeout_s": 0}])
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        TelloConfig(**kwargs)
