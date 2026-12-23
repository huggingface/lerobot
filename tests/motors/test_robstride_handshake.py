from unittest.mock import MagicMock

import pytest

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.robstride import robstride as robstride_mod
from lerobot.motors.robstride.robstride import RobstrideMotorsBus


def test_handshake_with_a_silent_motor_mentions_mit_mode(monkeypatch):
    # No CAN traffic is involved, so this runs without python-can.
    monkeypatch.setattr(robstride_mod, "require_package", lambda *args, **kwargs: None)
    motor = Motor(1, "o2", MotorNormMode.DEGREES, motor_type_str="o2", recv_id=0xFD)
    bus = RobstrideMotorsBus(port="can0", motors={"joint": motor})
    bus._query_status_via_clear_fault = MagicMock(return_value=(False, None))

    with pytest.raises(ConnectionError, match=r"did not respond: \['joint'\].*MIT mode"):
        bus._handshake()
