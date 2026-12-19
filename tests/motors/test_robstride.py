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

import pytest

from lerobot.motors.motors_bus import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.robstride import robstride as robstride_mod
from lerobot.motors.robstride.robstride import RobstrideMotorsBus


@pytest.fixture(autouse=True)
def _allow_without_python_can(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(robstride_mod, "require_package", lambda *args, **kwargs: None)


class _FakeCANBus:
    def __init__(self, responses: list[SimpleNamespace]):
        self._responses = list(responses)
        self.sent: list[object] = []

    def send(self, msg: object) -> None:
        self.sent.append(msg)

    def recv(self, timeout: float = 0.0) -> SimpleNamespace | None:
        if self._responses:
            return self._responses.pop(0)
        return None


def _make_feedback_frame(
    recv_id: int, q_uint: int = 40000, dq_uint: int = 2048, tau_uint: int = 2048
) -> bytes:
    return bytes(
        [
            recv_id,
            (q_uint >> 8) & 0xFF,
            q_uint & 0xFF,
            (dq_uint >> 4) & 0xFF,
            ((dq_uint & 0x0F) << 4) | ((tau_uint >> 8) & 0x0F),
            tau_uint & 0xFF,
            0x00,
            0x1E,
        ]
    )


def test_robstride_feedback_falls_back_to_motor_id_when_recv_id_is_none():
    """Feedback frames must map to motor.id when motor.recv_id is omitted (default None)."""
    motor = Motor(id=1, model="robstride", norm_mode=MotorNormMode.DEGREES, motor_type_str="o0")
    bus = RobstrideMotorsBus(port="can0", motors={"joint_1": motor})

    frame = SimpleNamespace(arbitration_id=0x01, data=_make_feedback_frame(recv_id=1, q_uint=40000))
    processed = bus._process_feedback_messages([frame])

    assert processed == {1}
    assert bus.last_feedback_time["joint_1"] is not None
    assert bus._last_known_states["joint_1"]["position"] == pytest.approx(158.966, abs=0.01)


def test_robstride_feedback_respects_explicit_recv_id():
    """When motor.recv_id is explicitly configured, feedback demux uses recv_id rather than motor.id."""
    motor = Motor(id=1, recv_id=0x11, model="robstride", norm_mode=MotorNormMode.DEGREES, motor_type_str="o0")
    bus = RobstrideMotorsBus(port="can0", motors={"joint_1": motor})

    frame = SimpleNamespace(arbitration_id=0x11, data=_make_feedback_frame(recv_id=0x11, q_uint=40000))
    processed = bus._process_feedback_messages([frame])

    assert processed == {0x11}
    assert bus._last_known_states["joint_1"]["position"] == pytest.approx(158.966, abs=0.01)


def test_robstride_is_calibrated_updates_after_write_calibration():
    """Accessing is_calibrated before write_calibration must not cache False permanently."""
    motor = Motor(id=1, model="robstride", norm_mode=MotorNormMode.DEGREES, motor_type_str="o0")
    bus = RobstrideMotorsBus(port="can0", motors={"joint_1": motor})
    bus._is_connected = True
    bus.canbus = _FakeCANBus([])

    assert bus.is_calibrated is False
    bus.write_calibration(
        {"joint_1": MotorCalibration(id=1, drive_mode=0, homing_offset=0, range_min=0, range_max=100)}
    )
    assert bus.is_calibrated is True
