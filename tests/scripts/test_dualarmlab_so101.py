"""Offline SO-101 tests using LeRobot's conversions and simulated register I/O."""

import json
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("rustypot")
pytest.importorskip("datasets")
pytest.importorskip("deepdiff")

from lerobot.motors import MotorCalibration
from scripts.DualArmLab import joints, motion_log, so101, teleop_guard, torque, torque_view

pytestmark = [pytest.mark.dataset, pytest.mark.hardware]


@pytest.fixture
def pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Set up two six-axis arms without touching a serial port or a user's calibration."""
    cfg = so101.load_config()
    leader = so101.SO101Leader(replace(cfg.teleop, calibration_dir=tmp_path, port="fake-leader"))
    follower = so101.SO101Follower(
        replace(cfg.robot, calibration_dir=tmp_path, port="fake-follower", cameras={})
    )
    for arm in (leader, follower):
        bus = arm.bus
        bus.calibration = {n: MotorCalibration(m.id, 0, 0, 1000, 3000) for n, m in bus.motors.items()}
        registers = {k: dict.fromkeys(bus.motors, 0) for k in ("Status", "Torque_Enable", "Operating_Mode")}
        registers["Present_Position"] = dict.fromkeys(bus.motors, 2000)
        registers["Goal_Position"] = dict.fromkeys(bus.motors, 2100)
        bus.registers = registers
        bus.connect = Mock()
        bus.disconnect = Mock()
        bus.read_calibration = Mock(return_value=bus.calibration.copy())
        bus.sync_read = Mock(side_effect=lambda key, regs=registers, **kw: regs[key].copy())
        bus.sync_write = Mock(
            side_effect=lambda key, data, regs=registers, **kw: regs.update({key: data.copy()})
        )
        bus.enable_torque = Mock(
            side_effect=lambda r=registers: r["Torque_Enable"].update(dict.fromkeys(r["Status"], 1))
        )
        bus.disable_torque = Mock(
            side_effect=lambda r=registers, **kw: r["Torque_Enable"].update(dict.fromkeys(r["Status"], 0))
        )
    monkeypatch.setattr("builtins.input", Mock(side_effect=AssertionError("Unexpected prompt")))
    # Most tests target the control loop. Exercise the actual countdown separately with a fake clock.
    monkeypatch.setattr(teleop_guard, "_wait_for_alignment", lambda *args: None)
    return leader, follower


def test_read_only_pair(pair: tuple) -> None:
    """A successful inspection never changes the goal or torque of either arm."""
    teleop_guard.run_pair(*pair, 15, move=False)
    for arm in pair:
        arm.bus.sync_write.assert_not_called()
        arm.bus.enable_torque.assert_not_called()
        arm.bus.disable_torque.assert_not_called()
        arm.bus.disconnect.assert_called_once_with(disable_torque=False)


@pytest.mark.parametrize(
    ("key", "name", "value", "reason"),
    [
        ("Present_Position", "shoulder_lift", 4435, "实际位置"),
        ("Present_Position", "wrist_flex", 3001, "实际位置"),
        ("Present_Position", "gripper", 3013, "实际位置"),
        ("Present_Position", "gripper", 987, "实际位置"),
        ("Present_Position", "wrist_roll", float("nan"), "类型异常"),
        ("Torque_Enable", "wrist_roll", 1, "Torque_Enable"),
        ("Operating_Mode", "gripper", 2, "Operating_Mode"),
        ("Status", "elbow_flex", 1, "Status"),
    ],
)
def test_refuse_bad_start(pair: tuple, key: str, name: str, value: float, reason: str) -> None:
    """Reject bad input before the first write, including saturated gripper values."""
    bus = pair[1].bus
    bus.registers[key][name] = value
    with pytest.raises(ValueError, match=reason):
        teleop_guard.run_pair(*pair, 15, move=True)
    bus.sync_write.assert_not_called()
    bus.enable_torque.assert_not_called()
    bus.disconnect.assert_called_once_with(disable_torque=False)


_countdown = teleop_guard._wait_for_alignment


@pytest.mark.parametrize(("joint", "value"), [("wrist_flex", 2499), ("gripper", 2101)])
def test_automatic_alignment(pair: tuple, monkeypatch: pytest.MonkeyPatch, joint: str, value: int) -> None:
    """Wait for stable alignment with a fresh countdown after a mismatch, no keyboard prompt."""
    bus = pair[1].bus
    positions = bus.registers["Present_Position"]
    positions[joint] = value
    clock = Mock(return_value=0.0)

    def advance(delay: float) -> None:
        if bus.sync_write.called:
            assert clock.return_value >= 5.0
            raise KeyboardInterrupt
        bus.enable_torque.assert_not_called()
        clock.return_value += delay
        positions[joint] = value if 1.6 <= clock.return_value < 2.0 else 2000

    monkeypatch.setattr(teleop_guard, "time", SimpleNamespace(monotonic=clock, sleep=advance))
    monkeypatch.setattr(teleop_guard, "_wait_for_alignment", _countdown)
    with pytest.raises(KeyboardInterrupt):
        teleop_guard.run_pair(*pair, 15, move=True)
    assert bus.sync_write.call_count == 2
    bus.disable_torque.assert_called_once()


@pytest.mark.parametrize(
    ("feedback", "hold", "handle"),
    [(1738, 1739, 1000), (3207, 3196, 3000), (1727, 1739, 1000), (3208, 3196, 3000)],
)
def test_gripper_feedback_margin(
    pair: tuple, monkeypatch: pytest.MonkeyPatch, feedback: int, hold: int, handle: int
) -> None:
    """Replay measured endpoint readings and check both the initial hold and the first live frame."""
    leader, follower = pair
    bus = follower.bus
    grip = bus.calibration["gripper"]
    grip.range_min, grip.range_max = 1739, 3196
    bus.registers["Present_Position"]["gripper"] = feedback
    leader.bus.registers["Present_Position"]["gripper"] = handle
    teleop_guard.run_pair(*pair, 15, move=False)
    bus.sync_write.assert_not_called()
    monkeypatch.setattr(teleop_guard.time, "sleep", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        teleop_guard.run_pair(*pair, 15, move=True)
    assert [call.args[1]["gripper"] for call in bus.sync_write.call_args_list] == [hold, hold]
    assert (grip.range_min, grip.range_max) == (1739, 3196)
    bus.disable_torque.assert_called_once()


def test_grip_feedback_does_not_mask_mismatch(pair: tuple) -> None:
    """Include the overhang in the start comparison even near 100 percent."""
    pair[0].bus.registers["Present_Position"]["gripper"] = 2900
    pair[1].bus.registers["Present_Position"]["gripper"] = 3010
    with pytest.raises(ValueError, match="待对齐"):
        teleop_guard.run_pair(*pair, 15, move=False)


def test_grip_step_smaller_than_margin(pair: tuple) -> None:
    """Refuse an initial hold change above the actual configured step limit."""
    pair[0].bus.registers["Present_Position"]["gripper"] = 3000
    pair[1].bus.registers["Present_Position"]["gripper"] = 3010
    pair[1].config.max_relative_target["gripper"] = 0.2
    with pytest.raises(RuntimeError, match="单步上限"):
        teleop_guard.run_pair(*pair, 15, move=True)
    pair[1].bus.sync_write.assert_not_called()
    pair[1].bus.enable_torque.assert_not_called()


def test_feedback_margin_never_applies_to_goal(pair: tuple) -> None:
    """Reject even one encoder count past the calibrated endpoint in an outgoing goal."""
    bus = pair[1].bus
    with pytest.raises(ValueError, match="指令"):
        teleop_guard._write_goals(bus, {**bus.registers["Present_Position"], "gripper": 3001})
    bus.sync_write.assert_not_called()


def test_wrong_calibration(pair: tuple) -> None:
    """The hardware and the file must agree before arming."""
    pair[0].bus.read_calibration.return_value = {}
    with pytest.raises(ValueError, match="不一致"):
        teleop_guard.run_pair(*pair, 15, move=True)
    pair[1].bus.sync_write.assert_not_called()


def test_confirm_against_fresh_sample(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """A change just after the countdown invalidates the last snapshot."""

    def drift(*args: object) -> None:
        pair[0].bus.registers["Present_Position"]["wrist_roll"] += 500

    monkeypatch.setattr(teleop_guard, "_wait_for_alignment", drift)
    with pytest.raises(ValueError, match="J5"):
        teleop_guard.run_pair(*pair, 15, move=True)
    pair[1].bus.sync_write.assert_not_called()


def test_cancel(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ctrl+C during alignment must not write or engage torque."""
    monkeypatch.setattr(teleop_guard, "_wait_for_alignment", _countdown)
    monkeypatch.setattr(teleop_guard.time, "sleep", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        teleop_guard.run_pair(*pair, 15, move=True)
    pair[1].bus.sync_write.assert_not_called()
    pair[1].bus.enable_torque.assert_not_called()
    pair[1].bus.disable_torque.assert_not_called()


def test_hold_goal_readback(pair: tuple) -> None:
    """A lost initial goal packet must block torque."""
    bus = pair[1].bus
    bus.sync_write.side_effect = None
    with pytest.raises(RuntimeError, match="回读"):
        teleop_guard.run_pair(*pair, 15, move=True)
    bus.enable_torque.assert_not_called()


def test_step_and_disconnect(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use degree and percentage scales and stop on a mid-loop serial error."""
    leader, follower = pair
    bus = follower.bus
    leader.bus.registers["Present_Position"].update(wrist_roll=1950, gripper=2090)
    monkeypatch.setattr(teleop_guard.time, "sleep", Mock(side_effect=OSError("lost")))
    with pytest.raises(OSError, match="lost"):
        teleop_guard.run_pair(*pair, 15, move=True)
    hold, move = bus.sync_write.call_args_list
    assert hold.args[1] == bus.registers["Present_Position"]
    assert move.kwargs["normalize"] is False
    assert move.args[1]["wrist_roll"] == 1978  # floor(2 * 4095 / 360)
    assert move.args[1]["gripper"] == 2060  # 3% of 2000 counts
    bus.disable_torque.assert_called_once()
    for arm in pair:
        arm.bus.disconnect.assert_called_once_with(disable_torque=False)


def test_out_of_range_during_motion(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a whole frame before clipping if one requested angle exceeds follower travel."""
    leader, follower = pair
    c = follower.bus.calibration
    c["shoulder_lift"] = replace(c["shoulder_lift"], range_min=1050, range_max=2950)
    follower.bus.read_calibration.return_value = c.copy()

    def advance(delay: float) -> None:
        leader.bus.registers["Present_Position"]["shoulder_lift"] = 2980

    monkeypatch.setattr(teleop_guard.time, "sleep", advance)
    with pytest.raises(ValueError, match="J2 目标"):
        teleop_guard.run_pair(*pair, 15, move=True)
    assert follower.bus.sync_write.call_count == 2  # hold and first in-range frame only
    follower.bus.disable_torque.assert_called_once()


def test_partial_torque_failure(pair: tuple) -> None:
    """Even a partial torque enable must run cleanup."""
    pair[1].bus.enable_torque.side_effect = ConnectionError("partial")
    with pytest.raises(ConnectionError, match="partial"):
        teleop_guard.run_pair(*pair, 15, move=True)
    pair[1].bus.disable_torque.assert_called_once()


def test_watch_alignment(pair: tuple, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """Retry only pose mismatches, restarting the streak if alignment is lost."""
    positions = pair[0].bus.registers["Present_Position"]
    positions["gripper"] = 2300
    samples = iter([2000, 2300, 2000, 2000, 2000])
    monkeypatch.setattr(teleop_guard.time, "sleep", lambda delay: positions.update(gripper=next(samples)))
    teleop_guard.run_pair(*pair, 15, move=False, watch=True)
    output = capsys.readouterr().out
    assert output.count("姿态匹配 1/3") == 2
    assert "J6 +15.00" in output and "姿态匹配 3/3" in output
    for arm in pair:
        arm.bus.sync_write.assert_not_called()
        arm.bus.enable_torque.assert_not_called()
        arm.bus.disable_torque.assert_not_called()
        arm.bus.disconnect.assert_called_once_with(disable_torque=False)


def test_watch_stops_on_fault(pair: tuple) -> None:
    """A bad register is never retried by watch mode."""
    pair[1].bus.registers["Present_Position"]["wrist_flex"] = 5525
    with pytest.raises(ValueError, match="实际位置"):
        teleop_guard.run_pair(*pair, 15, move=False, watch=True)
    pair[1].bus.sync_write.assert_not_called()


def test_watch_never_arms(pair: tuple) -> None:
    """Watch cannot be chained into live mode."""
    with pytest.raises(ValueError, match="只读"):
        teleop_guard.run_pair(*pair, 15, move=True, watch=True)
    pair[1].bus.connect.assert_not_called()


def test_watch_timeout(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """A persistent mismatch times out and releases the ports without writing."""
    pair[0].bus.registers["Present_Position"]["gripper"] = 2300
    clock = SimpleNamespace(monotonic=Mock(return_value=0), sleep=Mock())
    clock.sleep.side_effect = lambda delay: setattr(clock.monotonic, "return_value", 46)
    monkeypatch.setattr(teleop_guard, "time", clock)
    with pytest.raises(RuntimeError, match="观察结束"):
        teleop_guard.run_pair(*pair, 15, move=False, watch=True)
    for arm in pair:
        arm.bus.sync_write.assert_not_called()
        arm.bus.disconnect.assert_called_once_with(disable_torque=False)


@pytest.fixture
def cli_dir(pair: tuple, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Dispatch the real CLI with a private home, no cameras and simulated buses."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        so101,
        "load_config",
        lambda: SimpleNamespace(teleop=pair[0].config, robot=pair[1].config, dataset=SimpleNamespace(fps=15)),
    )
    monkeypatch.setattr(Path, "is_char_device", lambda path: True)
    monkeypatch.setattr(so101, "calibration_path", lambda arm: Path(__file__))
    monkeypatch.setattr(so101, "reserve_port", lambda port: nullcontext())
    monkeypatch.setattr(so101, "SO101Leader", lambda config: pair[0])
    monkeypatch.setattr(so101, "SO101Follower", lambda config: pair[1])
    return tmp_path / "dualarmlab-logs" / "teleop"


def test_watch_cli(pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preflight does not create a motion log or prompt the operator."""
    monkeypatch.setattr("sys.argv", ["so101.py", "preflight", "--watch"])
    monkeypatch.setattr(teleop_guard.time, "sleep", Mock())
    operator = Mock(side_effect=AssertionError)
    monkeypatch.setattr("builtins.input", operator)
    so101.main()
    operator.assert_not_called()
    assert pair[1].bus.read_calibration.call_count == 1
    pair[1].bus.sync_write.assert_not_called()
    assert not cli_dir.exists()


@pytest.mark.parametrize("side", ["leader", "follower"])
def test_teleop_log_j4_stop(
    pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch, side: str, capsys: pytest.CaptureFixture
) -> None:
    """Retain both angles on a rejected frame and distinguish a sent, limited command."""
    monkeypatch.setattr("sys.argv", ["so101.py", "teleoperate"])
    for arm in pair:
        cal = arm.bus.calibration["wrist_flex"]
        cal.range_min, cal.range_max = 0, 4095
    pair[0].bus.registers["Present_Position"]["shoulder_pan"] = 2050
    bus = pair[0 if side == "leader" else 1].bus

    def cross_limit(delay: float) -> None:
        bus.registers["Present_Position"]["wrist_flex"] = 3200

    monkeypatch.setattr(teleop_guard.time, "sleep", cross_limit)
    with pytest.raises(SystemExit, match="1"):
        so101.main()
    (path,) = cli_dir.glob("*.jsonl")
    assert str(path) in capsys.readouterr().out
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["event"] for row in events] == ["start", "alignment", "following", "frame", "frame", "stop"]
    first, rejected, last = events[-3:]
    assert first["leader_raw"]["J1"] == 2050
    assert first["follower_raw"]["J1"] == 2000
    assert first["target_raw"]["J1"] == 2050
    assert first["command_raw"]["J1"] == 2022
    assert first["limited"] == ["J1"]
    assert first["write_ok"] and first["read_ms"] >= 0 and first["write_ms"] >= 0
    assert rejected["seq"] == 2 and rejected["dt_ms"] >= 0
    assert rejected[side]["J4"] > 90
    assert rejected["leader"]["J4"] != rejected["follower"]["J4"]
    assert not rejected["write_ok"] and "command_raw" not in rejected
    assert "J4 超过临时上限 +90°" in last["reason"]
    assert "主臂" in last["reason"] and "从臂" in last["reason"]
    assert last["frames"] == 2 and last["dropped"] == 0
    assert pair[1].bus.sync_write.call_count == 2
    pair[1].bus.disable_torque.assert_called_once()


def test_teleop_unique_logs(pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Even if the system clock repeats, two runs cannot overwrite one another."""
    monkeypatch.setattr("sys.argv", ["so101.py", "teleoperate"])
    clock = Mock()
    clock.now.return_value = datetime(2026, 12, 12, 23, 45, 6, 123456).astimezone()
    monkeypatch.setattr(motion_log, "datetime", clock)
    monkeypatch.setattr(teleop_guard.time, "sleep", Mock(side_effect=KeyboardInterrupt))
    so101.main()
    original = cli_dir / "teleop_2026-12-12_23-45-06_123456.jsonl"
    contents = original.read_bytes()
    so101.main()
    assert original.read_bytes() == contents
    paths = list(cli_dir.glob("teleop_*.jsonl"))
    assert len(paths) == 2
    for path in paths:
        stop = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
        assert stop["event"] == "stop" and stop["reason"] == "KeyboardInterrupt"
        assert stop["frames"] == 1
    assert pair[1].bus.disable_torque.call_count == 2


def test_teleop_setup_error_log(pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Connection failures are recorded even if no movement was attempted."""
    monkeypatch.setattr("sys.argv", ["so101.py", "teleoperate"])
    pair[0].bus.connect.side_effect = OSError("offline")
    with pytest.raises(SystemExit):
        so101.main()
    (path,) = cli_dir.glob("*.jsonl")
    start, stop = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert start["event"] == "start" and stop["frames"] == 0
    assert "offline" in stop["reason"]
    pair[1].bus.sync_write.assert_not_called()


def test_motion_log_disk_error(
    pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """A write/flush failure must not mask the original stop or prevent torque cleanup."""
    monkeypatch.setattr("sys.argv", ["so101.py", "teleoperate"])
    stream = Mock()
    stream.write.side_effect = OSError("disk full")
    stream.close.side_effect = OSError("flush failed")
    monkeypatch.setattr(motion_log, "_new_file", lambda: stream)
    monkeypatch.setattr(teleop_guard.time, "sleep", Mock(side_effect=RuntimeError("signal lost")))
    with pytest.raises(SystemExit):
        so101.main()
    errors = capsys.readouterr().err
    assert "disk full" in errors and "signal lost" in errors
    pair[1].bus.disable_torque.assert_called_once()
    for arm in pair:
        arm.bus.disconnect.assert_called_once_with(disable_torque=False)


def test_stale_frame(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """A delayed snapshot does not permit a write."""
    monkeypatch.setattr(teleop_guard, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 0.3])))
    with pytest.raises(RuntimeError, match="过期"):
        teleop_guard.run_pair(*pair, 15, move=True)
    pair[1].bus.sync_write.assert_not_called()


def test_bad_stored_range(pair: tuple) -> None:
    """Reject a multi-turn value even if present on both disk and servo."""
    bus = pair[1].bus
    bus.calibration["shoulder_lift"].range_max = 4435
    with pytest.raises(ValueError, match="校准范围异常"):
        teleop_guard.run_pair(*pair, 15, move=True)
    bus.enable_torque.assert_not_called()


@pytest.mark.parametrize(("joint", "value"), [("wrist_flex", 3200), ("wrist_roll", 4000)])
def test_wrist_bounds(pair: tuple, joint: str, value: int) -> None:
    """Reject the provisional upper range and a roll crossing the single-turn boundary."""
    for arm in pair:
        cal = arm.bus.calibration[joint]
        cal.range_min, cal.range_max = 0, 4095
        arm.bus.registers["Present_Position"][joint] = value
    if joint == "wrist_roll":
        pair[1].bus.registers["Present_Position"][joint] = 15
    with pytest.raises(ValueError, match="临时上限|单圈边界"):
        teleop_guard.run_pair(*pair, 15, move=True)
    pair[1].bus.sync_write.assert_not_called()


@pytest.mark.parametrize("value", [float("nan"), 0, 100])
def test_invalid_step(pair: tuple, value: float) -> None:
    """An invalid configured increment must not weaken the limit."""
    pair[1].config.max_relative_target["elbow_flex"] = value
    with pytest.raises(ValueError, match="单步上限"):
        teleop_guard.run_pair(*pair, 15, move=True)
    pair[1].bus.sync_write.assert_not_called()


def test_tracking_lag() -> None:
    """Both feedback and the last commanded position constrain the next target."""
    assert teleop_guard._limit_step({"x": 300}, {"x": 115}, {"x": 100}, {"x": 20}) == {"x": 120}
    with pytest.raises(ValueError, match="上一帧"):
        teleop_guard._limit_step({"x": 300}, {"x": 150}, {"x": 100}, {"x": 20})


def test_unconfirmed_release(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """A lost torque-off packet cannot be reported as a successful stop."""
    monkeypatch.setattr(teleop_guard.time, "sleep", Mock(side_effect=KeyboardInterrupt))
    bus = pair[1].bus
    bus.disable_torque.side_effect = None
    write = bus.sync_write.side_effect
    bus.sync_write.side_effect = lambda key, data, **kw: write(key, data) if key == "Goal_Position" else None
    with pytest.raises(RuntimeError, match="无法确认"):
        teleop_guard.run_pair(*pair, 15, move=True)
    pair[1].bus.disconnect.assert_called_once_with(disable_torque=False)


def test_goal_auto_activates_servo(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replay the reported torque-on after the first position packet, then interrupt the loop."""
    bus = pair[1].bus

    def auto_on(key: str, goals: dict, **kw: object) -> None:
        bus.registers[key] = goals.copy()
        bus.registers["Torque_Enable"] = dict.fromkeys(bus.motors, 1)

    bus.sync_write.side_effect = auto_on
    monkeypatch.setattr(teleop_guard.time, "sleep", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        teleop_guard.run_pair(*pair, 15, move=True)
    assert bus.sync_write.call_count == 2
    bus.enable_torque.assert_not_called()
    bus.disable_torque.assert_called_once()
    assert not any(bus.registers["Torque_Enable"].values())


@pytest.mark.parametrize("fault", ["write", "goal", "mixed", "interrupt", "movement"])
def test_cleanup_on_first_packet_failure(pair: tuple, fault: str) -> None:
    """A packet can engage torque even if the call fails or the follow-up read is invalid."""
    bus = pair[1].bus

    def on_write(key: str, goals: dict, **kw: object) -> None:
        bus.registers["Torque_Enable"] = dict.fromkeys(bus.motors, 1)
        if fault == "write":
            raise OSError("write interrupted")
        if fault == "interrupt":
            raise KeyboardInterrupt
        if fault == "mixed":
            bus.registers["Torque_Enable"]["gripper"] = 0
        if fault == "movement":
            bus.registers["Present_Position"]["elbow_flex"] += 80
        if fault != "goal":
            bus.registers[key] = goals.copy()

    bus.sync_write.side_effect = on_write
    with pytest.raises((RuntimeError, OSError, KeyboardInterrupt)):
        teleop_guard.run_pair(*pair, 15, move=True)
    assert bus.sync_write.call_count == 1
    bus.enable_torque.assert_not_called()
    bus.disable_torque.assert_called_once()
    assert not any(bus.registers["Torque_Enable"].values())
    bus.disconnect.assert_called_once_with(disable_torque=False)


def test_fallback_on_release_error(pair: tuple) -> None:
    """Retry with a torque-only packet when the regular disable command fails."""
    bus = pair[1].bus
    bus.registers["Torque_Enable"]["shoulder_pan"] = 1
    bus.disable_torque.side_effect = OSError("no ack")
    teleop_guard.release_torque(bus)
    bus.sync_write.assert_called_once_with(
        "Torque_Enable", dict.fromkeys(bus.motors, 0), normalize=False, num_retry=2
    )
    assert not any(bus.registers["Torque_Enable"].values())
    assert bus.sync_read.call_count == 2


def test_torque_panel_snapshot_and_unlock(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """Status is read-only and unlock does not send any position goals."""
    bus = pair[1].bus
    bus.registers["Torque_Enable"]["wrist_flex"] = 1
    monkeypatch.setattr(torque, "_connected", lambda cfg, lock: nullcontext(bus))
    assert torque._snapshot(pair[1].config)["wrist_flex"] == 1
    bus.disable_torque.assert_not_called()
    assert not any(torque._snapshot(pair[1].config, unlock=True).values())
    bus.sync_write.assert_not_called()
    bus.enable_torque.assert_not_called()
    bus.disable_torque.assert_called_once()


def test_close_manual_hold(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """Closing the quick control session releases only the arm it held."""
    bus = pair[1].bus
    monkeypatch.setattr(torque, "_connected", lambda cfg, lock: nullcontext(bus))
    with torque._locked(pair[1].config) as held:
        assert all(torque._verify_hold(held).values())
        assert bus.registers["Goal_Position"] == bus.registers["Present_Position"]
    assert not any(bus.registers["Torque_Enable"].values())
    pair[0].bus.sync_read.assert_not_called()
    pair[0].bus.sync_write.assert_not_called()


def test_no_hold_if_moving(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """Manual hold refuses a moving follower without touching torque."""
    bus = pair[1].bus

    def move(delay: float) -> None:
        bus.registers["Present_Position"]["shoulder_pan"] += 40

    monkeypatch.setattr(teleop_guard.time, "sleep", move)
    with (
        pytest.raises(ValueError, match="还在移动"),
        teleop_guard.hold_current(bus, pair[1].config.max_relative_target),
    ):
        pytest.fail("Unexpected hold")
    bus.sync_write.assert_not_called()
    bus.enable_torque.assert_not_called()


def test_serial_reservation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No two local tools may acquire the same port; release also happens on failure."""
    monkeypatch.setattr(Path, "is_char_device", lambda path: True)
    monkeypatch.setattr(
        teleop_guard,
        "subprocess",
        SimpleNamespace(run=Mock(return_value=SimpleNamespace(returncode=1, stderr=b""))),
    )
    port = tmp_path / "mock_usb_serial"
    with (
        teleop_guard.reserve_port(port),
        pytest.raises(ValueError, match="占用"),
        teleop_guard.reserve_port(port),
    ):
        pytest.fail("A second owner acquired the port")
    with teleop_guard.reserve_port(port):
        pass


def test_auto_timeout_does_not_write(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """Waiting for alignment ends without writes if the arms never match."""
    pair[0].bus.registers["Present_Position"]["wrist_flex"] += 160
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(
        teleop_guard,
        "time",
        SimpleNamespace(monotonic=clock, sleep=lambda delay: setattr(clock, "return_value", 46)),
    )
    monkeypatch.setattr(teleop_guard, "_wait_for_alignment", _countdown)
    with pytest.raises(RuntimeError, match="等待超时"):
        teleop_guard.run_pair(*pair, 15, move=True)
    pair[1].bus.sync_write.assert_not_called()
    pair[1].bus.disable_torque.assert_not_called()


def test_signal_during_hold(pair: tuple) -> None:
    """Catch a normal termination during a hold and restore the previous signal handler."""
    import signal

    bus = pair[1].bus
    old = signal.getsignal(signal.SIGTERM)
    with pytest.raises(KeyboardInterrupt), teleop_guard.hold_current(bus, pair[1].config.max_relative_target):
        assert all(bus.registers["Torque_Enable"].values())
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        handler(signal.SIGTERM, None)
    assert not any(bus.registers["Torque_Enable"].values())
    assert signal.getsignal(signal.SIGTERM) == old


def test_joint_ids_match_both_buses(pair: tuple) -> None:
    """Public axis IDs must match real LeRobot motor IDs regardless of register order."""
    for arm in pair:
        assert {key: motor.id for key, motor in arm.bus.motors.items()} == joints.JOINTS
    samples = dict(reversed(list(joints.JOINTS.items())))
    assert joints.joint_values(samples) == "  |  ".join(f"J{i} {i}" for i in range(1, 7))


def test_alignment_shows_only_offending_axis_numbers(pair: tuple) -> None:
    """Use compact labels and the correct units, with no names or in-tolerance joints."""
    pair[0].bus.registers["Present_Position"].update(shoulder_lift=1874, wrist_flex=1899, gripper=2300)
    with pytest.raises(ValueError) as error:
        teleop_guard.run_pair(*pair, 15, move=False)
    assert str(error.value) == "待对齐（主减从）  J2 -11.08°  |  J4 -8.88°  |  J6 +15.00 个百分点"


@pytest.mark.parametrize("scale", [1.0, 1.25])
def test_torque_dashboard_states(scale: float) -> None:
    """All six tiles render offline, and changing one joint leaves the others intact."""
    states = dict.fromkeys(joints.JOINTS, 0)

    def render(values: dict[str, int] | None) -> bytes:
        board = torque_view.dashboard("test_device", "/test", values, scale)
        assert board.width == round(torque_view.WIDTH * scale)
        return board.tobytes()

    assert len({render(None), render(states), *(render({**states, name: 1}) for name in states)}) == 8
    for cmd, title, width in torque_view.ACTIONS:
        assert torque_view.control(cmd, title, width, "normal", scale).width == round(width * scale)
