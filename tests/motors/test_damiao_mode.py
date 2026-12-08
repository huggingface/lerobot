"""Mode switching regressions using python-can's in-process virtual transport."""

import threading
from uuid import uuid4

import pytest

import lerobot.motors.damiao.damiao as damiao_module
from lerobot.motors import Motor
from lerobot.motors.damiao import DamiaoMotorsBus
from lerobot.motors.damiao.tables import (
    CAN_CMD_DISABLE,
    CAN_CMD_ENABLE,
    CAN_CMD_REFRESH,
    CAN_CMD_WRITE_PARAM,
    CAN_PARAM_ID,
    ControlMode,
)

can = pytest.importorskip("can")


def state_frame(motor_id):
    return can.Message(
        arbitration_id=0x10 + motor_id,
        data=[0x10 | motor_id, 0x7F, 0xFF, 0x7F, 0xF7, 0xFF, 30, 30],
        is_extended_id=False,
    )


@pytest.fixture
def virtual_bus():
    channel = str(uuid4())
    peer = can.Bus(interface="virtual", channel=channel)
    bus = DamiaoMotorsBus(
        port=channel,
        can_interface="virtual",
        use_can_fd=False,
        motors={
            f"joint_{i}": Motor(
                id=i, model="damiao", norm_mode="degrees", motor_type_str="dm4310", recv_id=0x10 + i
            )
            for i in (1, 2)
        },
    )
    bus.connect(handshake=False)
    try:
        yield bus, peer
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)
        peer.shutdown()


def install_responder(bus, peer, monkeypatch, on_write):
    """Reply through the real virtual transport, with configurable parameter ACKs."""
    sent = []
    original_send = bus.canbus.send

    def send(msg):
        original_send(msg)
        sent.append(msg)
        if msg.arbitration_id == CAN_PARAM_ID and msg.data[2] == CAN_CMD_WRITE_PARAM:
            on_write(msg)
        elif msg.arbitration_id == CAN_PARAM_ID:
            peer.send(state_frame(msg.data[0]))
        else:
            peer.send(state_frame(msg.arbitration_id))

    monkeypatch.setattr(bus.canbus, "send", send)
    return sent


def ack_frame(msg):
    return can.Message(arbitration_id=0x10 + msg.data[0], data=msg.data, is_extended_id=False)


def test_delayed_ack_does_not_accept_state_or_corrupt_cache(virtual_bus, monkeypatch):
    bus, peer = virtual_bus
    timers = []
    modes_before_ack = []

    def on_write(msg):
        # A late DISABLE state reply arrives before the actual mode ACK.
        peer.send(state_frame(msg.data[0]))

        def send_ack():
            modes_before_ack.append(bus.operation_mode.get(f"joint_{msg.data[0]}"))
            peer.send(ack_frame(msg))

        timer = threading.Timer(0.003, send_ack)
        timers.append(timer)
        timer.start()

    install_responder(bus, peer, monkeypatch, on_write)
    try:
        bus.configure_motors()
        assert modes_before_ack == [None, None]
        assert all(mode == ControlMode.MIT for mode in bus.operation_mode.values())
        assert all(abs(state["position"]) < 0.1 for state in bus._last_known_states.values())
        assert bus.canbus.recv(0) is None
    finally:
        for timer in timers:
            timer.join()


@pytest.mark.parametrize(
    "bad_field",
    [
        "motor",
        "command",
        "register",
        "value",
        "length",
        "dlc",
        "can_id",
        "extended",
        "error",
        "remote",
        "missing",
    ],
)
def test_invalid_or_missing_ack_fails_before_enable(virtual_bus, monkeypatch, bad_field):
    bus, peer = virtual_bus
    monkeypatch.setattr(damiao_module, "LONG_TIMEOUT_SEC", 0.01)
    bus.operation_mode["joint_1"] = ControlMode.MIT

    def on_write(msg):
        # Same-ID state replies are insufficient, even after a prior successful setup.
        peer.send(state_frame(msg.data[0]))
        ack = ack_frame(msg)
        if bad_field == "missing":
            return
        if bad_field == "can_id":
            ack.arbitration_id += 1
        elif bad_field == "dlc":
            ack.dlc -= 1
        elif bad_field == "extended":
            ack.is_extended_id = True
        elif bad_field == "error":
            ack.is_error_frame = True
        elif bad_field == "remote":
            ack.is_remote_frame = True
        elif bad_field == "length":
            ack.data = ack.data[:-1]
        else:
            index = {"motor": 0, "command": 2, "register": 3, "value": 4}[bad_field]
            ack.data[index] += 1
        peer.send(ack)

    sent = install_responder(bus, peer, monkeypatch, on_write)
    with pytest.raises(TimeoutError, match="joint_1.*CTRL_MODE=MIT"):
        bus.configure_motors()
    assert bus.operation_mode["joint_1"] is None
    assert [msg.arbitration_id for msg in sent] == [1, 2, CAN_PARAM_ID]
    assert all(msg.data[-1] == CAN_CMD_DISABLE for msg in sent[:2])


@pytest.mark.parametrize("motor_keys", [("joint_1", "joint_2"), (1, 2)])
def test_batch_checks_all_modes_before_sending(virtual_bus, motor_keys):
    bus, peer = virtual_bus
    bus.operation_mode["joint_1"] = ControlMode.MIT
    commands = dict.fromkeys(motor_keys, (10.0, 0.5, 0.0, 0.0, 0.0))
    with pytest.raises(RuntimeError):
        bus._mit_control_batch(commands)
    assert peer.recv(0) is None


def test_configure_allows_single_and_batch_control(virtual_bus, monkeypatch):
    bus, peer = virtual_bus
    sent = install_responder(bus, peer, monkeypatch, lambda msg: peer.send(ack_frame(msg)))
    bus.sync_write("Kp", {"joint_1": 10, "joint_2": 10})
    with pytest.raises(RuntimeError, match="joint_1"):
        bus.write("Goal_Position", "joint_1", 0)
    assert not sent
    bus.configure_motors()
    assert [(m.arbitration_id, m.data[-1]) for m in sent if m.arbitration_id != CAN_PARAM_ID] == [
        (1, CAN_CMD_DISABLE),
        (2, CAN_CMD_DISABLE),
        (1, CAN_CMD_ENABLE),
        (2, CAN_CMD_ENABLE),
    ]
    assert [m.arbitration_id for m in sent] == [1, 2, CAN_PARAM_ID, CAN_PARAM_ID, 1, 2]
    sent.clear()
    bus.write("Goal_Position", "joint_1", 0)
    bus._mit_control_batch(dict.fromkeys(bus.motors, (10.0, 0.5, 0.0, 0.0, 0.0)))
    bus.sync_write("Goal_Position", {"joint_1": 0, "joint_2": 0})
    assert [msg.arbitration_id for msg in sent] == [1, 1, 2, 1, 2]


def test_missing_second_ack_blocks_enable_and_public_group_write(virtual_bus, monkeypatch):
    bus, peer = virtual_bus
    monkeypatch.setattr(damiao_module, "LONG_TIMEOUT_SEC", 0.01)

    def reply_to_first(msg):
        if msg.data[0] == 1:
            peer.send(ack_frame(msg))

    sent = install_responder(bus, peer, monkeypatch, reply_to_first)
    with pytest.raises(TimeoutError, match="joint_2"):
        bus.configure_motors()
    assert [m.data[0] for m in sent if m.arbitration_id == CAN_PARAM_ID] == [1, 2]
    assert not any(m.data == bytes([0xFF] * 7 + [CAN_CMD_ENABLE]) for m in sent)
    sent.clear()
    with pytest.raises(RuntimeError, match="joint_2"):
        bus.sync_write("Goal_Position", {"joint_1": 10, "joint_2": 20})
    assert not sent


@pytest.mark.parametrize("batch", [False, True])
def test_ack_after_timeout_is_not_read_as_position(virtual_bus, monkeypatch, batch):
    bus, peer = virtual_bus
    monkeypatch.setattr(damiao_module, "LONG_TIMEOUT_SEC", 0.01)
    sent = install_responder(bus, peer, monkeypatch, lambda msg: None)
    with pytest.raises(TimeoutError):
        bus.configure_motors()
    peer.send(ack_frame(sent[-1]))
    if batch:
        position = bus.sync_read("Present_Position", ["joint_1"])["joint_1"]
    else:
        position = bus.read("Present_Position", "joint_1")
    assert abs(position) < 0.1
    assert bus.canbus.recv(0) is None


@pytest.mark.parametrize("missing", [False, True])
def test_connect_handshake_only_reads_feedback(virtual_bus, monkeypatch, missing):
    bus, peer = virtual_bus
    bus.disconnect(disable_torque=False)
    transport = can.Bus(interface="virtual", channel=bus.port)
    original_send = transport.send
    sent = []

    def respond(msg):
        original_send(msg)
        sent.append((msg.arbitration_id, bytes(msg.data)))
        if not missing or msg.data[0] == 1:
            peer.send(state_frame(msg.data[0]))

    monkeypatch.setattr(transport, "send", respond)
    monkeypatch.setattr(can.interface, "Bus", lambda **kwargs: transport)
    monkeypatch.setattr(damiao_module, "LONG_TIMEOUT_SEC", 0.02)
    if missing:
        with pytest.raises(ConnectionError, match="joint_2"):
            bus.connect()
        assert not bus.is_connected
        assert bus.canbus is None
    else:
        bus.connect()
        assert [s["temp_mos"] for s in bus._last_known_states.values()] == [30, 30]
        assert all(m is None for m in bus.operation_mode.values())
    assert sent == [(CAN_PARAM_ID, bytes([i, 0, CAN_CMD_REFRESH, 0, 0, 0, 0, 0])) for i in (1, 2)]


def test_partial_enable_attempts_disable_on_every_motor(virtual_bus, monkeypatch, caplog):
    bus, peer = virtual_bus
    install_responder(bus, peer, monkeypatch, lambda msg: peer.send(ack_frame(msg)))
    send = bus.canbus.send
    error = OSError("second motor enable failed")
    attempts = []

    def fail_on_enable_and_cleanup(msg):
        if msg.arbitration_id != CAN_PARAM_ID:
            command = (msg.arbitration_id, msg.data[-1])
            attempts.append(command)
            if command == (2, CAN_CMD_ENABLE):
                raise error
            if command == (1, CAN_CMD_DISABLE) and (2, CAN_CMD_ENABLE) in attempts:
                raise OSError("first motor disable failed")
        send(msg)

    monkeypatch.setattr(bus.canbus, "send", fail_on_enable_and_cleanup)
    with pytest.raises(OSError) as caught:
        bus.configure_motors()
    assert caught.value is error
    assert attempts[-2:] == [(1, CAN_CMD_DISABLE), (2, CAN_CMD_DISABLE)]
    assert "first motor disable failed" in caplog.text


def test_disconnect_and_reconnect_require_configuration(virtual_bus, monkeypatch):
    bus, peer = virtual_bus
    install_responder(bus, peer, monkeypatch, lambda msg: peer.send(ack_frame(msg)))
    bus.configure_motors()
    bus.disconnect(disable_torque=False)
    assert all(mode is None for mode in bus.operation_mode.values())
    bus.connect(handshake=False)
    with pytest.raises(RuntimeError, match="configure_motors"):
        bus._mit_control_batch({"joint_1": (10.0, 0.5, 0.0, 0.0, 0.0)})
