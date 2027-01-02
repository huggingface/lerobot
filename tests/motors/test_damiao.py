"""Minimal test script for Damiao motor with ID 3."""

from unittest.mock import Mock

import pytest

from lerobot.utils.import_utils import _can_available

if not _can_available:
    pytest.skip("python-can not available", allow_module_level=True)

import can

from lerobot.motors import Motor
from lerobot.motors.damiao import DamiaoMotorsBus
from lerobot.scripts import lerobot_setup_can

pytestmark = pytest.mark.hardware


@pytest.mark.parametrize("use_fd", [False, True], ids=["classic", "fd"])
def test_damiao_connect_switches_bitrate_only_for_can_fd(use_fd, monkeypatch):
    motor = Motor(id=3, model="damiao", norm_mode="degrees", motor_type_str="dm4310", recv_id=0x13)
    bus = Mock()
    response = can.Message(arbitration_id=0x13, data=[0] * 8, is_extended_id=False)
    bus.recv.side_effect = [None, response]
    monkeypatch.setattr(can.interface, "Bus", Mock(return_value=bus))

    motor_bus = DamiaoMotorsBus(port="can0", motors={"joint_3": motor}, use_can_fd=use_fd)
    motor_bus.connect()

    bus.send.assert_called_once()
    frame = bus.send.call_args.args[0]
    assert frame.arbitration_id == motor.id
    assert frame.data[-1] == 0xFC
    assert frame.is_fd is use_fd
    assert frame.bitrate_switch is use_fd


@pytest.mark.parametrize("use_fd", [False, True], ids=["classic", "fd"])
def test_setup_can_motor_probe_switches_bitrate_only_for_can_fd(use_fd):
    bus = Mock()
    bus.recv.return_value = None

    responses, error = lerobot_setup_can.test_motor(bus, motor_id=3, timeout=0.0, use_fd=use_fd)

    assert error is None
    assert responses == []
    frames = [call.args[0] for call in bus.send.call_args_list]
    assert [frame.data[-1] for frame in frames] == [0xFC, 0xFD]
    for frame in frames:
        assert frame.arbitration_id == 3
        assert frame.is_fd is use_fd
        assert frame.bitrate_switch is use_fd


@pytest.mark.skip(reason="Requires physical Damiao motor and CAN interface")
def test_damiao_motor():
    motors = {
        "joint_3": Motor(
            id=0x03,
            model="damiao",
            norm_mode="degrees",
            motor_type_str="dm4310",
            recv_id=0x13,
        ),
    }

    bus = DamiaoMotorsBus(port="can0", motors=motors)

    try:
        print("Connecting...")
        bus.connect()
        print("✓ Connected")

        print("Enabling torque...")
        bus.enable_torque()
        print("✓ Torque enabled")

        print("Reading all states...")
        states = bus.sync_read_all_states()
        print(f"✓ States: {states}")

        print("Reading position...")
        positions = bus.sync_read("Present_Position")
        print(f"✓ Position: {positions}")

        print("Testing MIT control batch...")
        current_pos = states["joint_3"]["position"]
        commands = {"joint_3": (10.0, 0.5, current_pos, 0.0, 0.0)}
        bus._mit_control_batch(commands)
        print("✓ MIT control batch sent")

        print("Disabling torque...")
        bus.disable_torque()
        print("✓ Torque disabled")

        print("Setting zero position...")
        bus.set_zero_position()
        print("✓ Zero position set")

    finally:
        print("Disconnecting...")
        bus.disconnect(disable_torque=True)
        print("✓ Disconnected")


if __name__ == "__main__":
    test_damiao_motor()
