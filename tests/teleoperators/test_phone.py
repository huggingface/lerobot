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

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from lerobot.teleoperators.phone import PhoneConfig, teleop_phone
from lerobot.utils.rotation import Rotation


def feedback(*, b1=None, a3=None, position=(0, 0, 0), orientation=(1, 0, 0, 0)):
    """A single HEBI Mobile I/O packet. Omitted pins have no reading in this packet."""
    a = SimpleNamespace(has_float=lambda pin: pin == 3 and a3 is not None, get_float=lambda pin: a3)
    b = SimpleNamespace(has_int=lambda pin: pin == 1 and b1 is not None, get_int=lambda pin: b1)
    return [SimpleNamespace(ar_position=position, ar_orientation=orientation, io=SimpleNamespace(a=a, b=b))]


@pytest.fixture
def phone(monkeypatch, tmp_path):
    monkeypatch.setattr(teleop_phone, "require_package", Mock())
    monkeypatch.setattr(teleop_phone, "time", SimpleNamespace(perf_counter=lambda: 0.0))
    device = teleop_phone.IOSPhone(PhoneConfig(calibration_dir=tmp_path))
    device._group = Mock()
    device._calib_pos = np.zeros(3)
    device._calib_rot_inv = Rotation.from_quat(np.array([0, 0, 0, 1]))
    return device


@pytest.mark.parametrize(
    "bad_pose",
    [
        {"orientation": None},
        {"orientation": (0, 0, 0, 0)},
        {"position": (np.nan, 0, 0)},
    ],
)
def test_invalid_pose_cannot_replay_released_controls(phone, bad_pose):
    phone._group.get_next_feedback.side_effect = [
        feedback(b1=1, a3=0.75),
        feedback(),
        feedback(b1=0, a3=0.0, **bad_pose),
        feedback(),
        feedback(b1=1, a3=-0.5, position=(1, 0, 0)),
    ]

    # Ordinary sparse packets still carry the held controls forward.
    for _ in range(2):
        held = phone.get_action()
        assert held["phone.enabled"]
        assert held["phone.gripper_vel"] == 0.75

    assert phone.get_action() == {}
    recovered = phone.get_action()
    assert not recovered["phone.enabled"]
    assert recovered["phone.gripper_vel"] == 0.0

    pressed = phone.get_action()
    assert pressed["phone.enabled"]
    assert pressed["phone.gripper_vel"] == -0.5
    np.testing.assert_allclose(pressed["phone.pos"], 0.0)
