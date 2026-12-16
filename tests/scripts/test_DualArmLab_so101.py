# 用途  用模拟串口验证 SO-101 预检、跟随、运动日志和力矩工具，不连接真机。
# 环境  在装有项目测试依赖的 dualarmlab 环境中，从仓库根目录运行。
# 入口  用 pytest 运行，模拟从臂反馈和串口写入。
# 帮助  python -m pytest --help
# 示例  python -m pytest -q tests/scripts/test_DualArmLab_so101.py
# 说明  使用临时校准配置和模拟舵机，不修改本机校准。
"""Offline SO-101 tests using LeRobot's conversions and simulated register I/O."""

import csv
import json
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from threading import Lock
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("rustypot")
pytest.importorskip("datasets")
pytest.importorskip("deepdiff")

from lerobot.motors import MotorCalibration
from scripts.DualArmLab import (
    devices,
    executor,
    interface,
    joints,
    motion_log,
    motion_report,
    so101,
    teleop_guard,
    torque,
    torque_view,
)

pytestmark = [pytest.mark.dataset, pytest.mark.hardware]


@pytest.mark.parametrize(
    ("module", "command"),
    [
        (so101, ""),
        (so101, "check"),
        (so101, "probe"),
        (so101, "calibrate"),
        (so101, "preflight"),
        (so101, "pose"),
        (so101, "calibrate-tcp"),
        (so101, "calibration-check"),
        (so101, "teleoperate"),
        (so101, "video"),
        (so101, "replay"),
        (so101, "train"),
        (so101, "rollout"),
        (torque, ""),
        (torque, "panel"),
        (torque, "status"),
        (torque, "lock"),
        (torque, "unlock"),
    ],
)
def test_cli_help_before_config(
    module: ModuleType, command: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """No help command may reach configuration, hardware or the GUI."""
    config = Mock(side_effect=AssertionError("Unexpected device configuration"))
    monkeypatch.setattr(
        devices if module is so101 else module, "load_config" if module is so101 else "_config", config
    )
    script = Path(module.__file__).name
    monkeypatch.setattr("sys.argv", [script, *command.split(), "--help"])
    with pytest.raises(SystemExit) as stopped:
        module.main()
    assert stopped.value.code == 0
    config.assert_not_called()
    assert f"python scripts/DualArmLab/{script} {command}" in capsys.readouterr().out


def test_torque_cli_default_and_actions() -> None:
    parser = torque.build_parser()
    assert parser.parse_args([]).action == "panel"
    for command in ("panel", "status", "lock", "unlock"):
        assert parser.parse_args([command]).action == command


def test_independent_teleop_settings() -> None:
    """The kit's teleoperation defaults must not change the recording or manual hold settings."""
    assert devices.load_teleop_settings() == (60, None)
    cfg = devices.load_config()
    assert cfg.dataset.fps == 30
    assert {cam.fps for cam in cfg.robot.cameras.values()} == {30}
    assert cfg.robot.max_relative_target["wrist_flex"] == 2.0
    assert torque._config().max_relative_target == cfg.robot.max_relative_target


def test_trial_task_and_camera_contract(capsys: pytest.CaptureFixture[str]) -> None:
    cfg = devices.load_config()
    assert cfg.dataset.repo_id == "local/pick_black_cube_into_white_bin_trial"
    assert cfg.dataset.single_task == interface.configured_task()
    assert "small black cube" in cfg.dataset.single_task
    assert "inside the white bin" in cfg.dataset.single_task
    assert not cfg.dataset.push_to_hub
    assert set(cfg.robot.cameras) == set(interface.VIEWS)
    for camera in cfg.robot.cameras.values():
        assert (camera.height, camera.width, 3) == interface.IMAGE_SHAPE
        assert camera.fps == cfg.dataset.fps == interface.FPS
    devices.check(cfg)
    output = capsys.readouterr().out
    assert cfg.dataset.repo_id in output and cfg.dataset.single_task in output


@pytest.mark.parametrize(
    "settings",
    [
        {"fps": 60},
        {"fps": 0, "max_relative_target": None},
        {"fps": 61, "max_relative_target": None},
        {"fps": True, "max_relative_target": None},
        {"fps": 60, "max_relative_target": False},
    ],
)
def test_bad_teleop_config(tmp_path: Path, settings: dict) -> None:
    path = tmp_path / "test.yaml"
    path.write_text(json.dumps(settings), encoding="utf-8")
    with pytest.raises(ValueError):
        devices.load_teleop_settings(path)


@pytest.fixture
def pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Set up two six-axis arms without touching a serial port or a user's calibration."""
    cfg = devices.load_config()
    leader = devices.SO101Leader(replace(cfg.teleop, calibration_dir=tmp_path, port="fake-leader"))
    follower = devices.SO101Follower(
        replace(cfg.robot, calibration_dir=tmp_path, port="fake-follower", cameras={})
    )
    for arm in (leader, follower):
        bus = arm.bus
        bus.calibration = {n: MotorCalibration(m.id, 0, 0, 1000, 3000) for n, m in bus.motors.items()}
        registers = {k: dict.fromkeys(bus.motors, 0) for k in ("Status", "Torque_Enable", "Operating_Mode")}
        registers["Present_Position"] = dict.fromkeys(bus.motors, 2000)
        registers["Goal_Position"] = dict.fromkeys(bus.motors, 2100)
        registers["Present_Current"] = {n: 6 - m.id for n, m in bus.motors.items()}
        registers["Present_Load"] = {n: -94 - m.id for n, m in bus.motors.items()}
        registers["Model_Number"] = {"gripper": 777}
        registers["Firmware_Major_Version"] = {"gripper": 2}
        registers["Firmware_Minor_Version"] = {"gripper": 43}
        registers["Present_Temperature"] = {"gripper": 30}
        bus.registers = registers
        bus.connect = Mock()
        bus.disconnect = Mock()
        bus.read_calibration = Mock(return_value=bus.calibration.copy())
        bus.read = Mock(side_effect=lambda key, name, regs=registers, **kw: regs[key][name])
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
    # Most tests target the control loop. Exercise the startup stability check with a fake clock.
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


_wait_for_alignment = teleop_guard._wait_for_alignment


@pytest.mark.parametrize(("joint", "value"), [("wrist_flex", 2228), ("gripper", 2401)])
def test_automatic_alignment(pair: tuple, monkeypatch: pytest.MonkeyPatch, joint: str, value: int) -> None:
    """An intermittent mismatch resets the samples. No countdown follows a stable pair."""
    bus = pair[1].bus
    positions = bus.registers["Present_Position"]
    positions[joint] = value
    clock = Mock(return_value=0.0)
    samples = iter([2000, value, 2000, 2000])

    def advance(delay: float) -> None:
        if bus.sync_write.called:
            assert clock.return_value == pytest.approx(0.4)
            raise KeyboardInterrupt
        bus.enable_torque.assert_not_called()
        clock.return_value += delay
        positions[joint] = next(samples)

    monkeypatch.setattr(teleop_guard, "time", SimpleNamespace(monotonic=clock, sleep=advance))
    monkeypatch.setattr(teleop_guard, "_wait_for_alignment", _wait_for_alignment)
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


def test_leader_grip_endpoint_and_release(
    pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep raw handle values, saturate only the request and follow reversal immediately."""
    monkeypatch.setattr("sys.argv", ["so101.py", "teleoperate"])
    leader, follower = (arm.bus for arm in pair)
    leader.calibration["gripper"].range_min, leader.calibration["gripper"].range_max = 547, 1966
    follower.calibration["gripper"].range_min, follower.calibration["gripper"].range_max = 1739, 3196
    follower.registers["Present_Position"]["gripper"] = 1894
    samples = [555, 546, 535, 532, 526, 519, 555, 1967, 1978, 1960]
    remaining = iter(samples)
    leader.registers["Present_Position"]["gripper"] = next(remaining)

    def advance(delay: float) -> None:
        value = next(remaining, None)
        if value is None:
            raise KeyboardInterrupt
        leader.registers["Present_Position"]["gripper"] = value

    monkeypatch.setattr(teleop_guard.time, "sleep", advance)
    so101.main()
    (raw,) = cli_dir.glob("*.jsonl")
    frames = [row for row in map(json.loads, raw.read_text().splitlines()) if row["event"] == "frame"]
    assert [r["leader_raw"]["J6"] for r in frames] == samples
    assert all(r["leader"]["J6"] == 0 for r in frames[1:6])
    assert all(r["leader"]["J6"] == 100 for r in frames[7:9])
    assert [r["command_raw"]["J6"] for r in frames] == [1747] + [1739] * 5 + [1747, 3196, 3196, 3189]
    assert all(r["write_ok"] for r in frames)
    leader.sync_write.assert_not_called()
    follower.disable_torque.assert_called_once()


@pytest.mark.parametrize(
    ("low", "high", "reading", "valid"),
    [
        (547, 1966, 546, True),
        (547, 1966, 519, True),
        (547, 1966, 518, False),
        (547, 1966, 1978, True),
        (547, 1966, 1979, False),
        (1000, 1500, 990, True),
        (1000, 1500, 989, False),
        (1000, 1500, 1505, True),
        (1000, 1500, 1506, False),
        (0, 4095, -1, False),
        (0, 4095, 4096, False),
    ],
)
def test_leader_grip_margin_in_preflight(pair: tuple, low: int, high: int, reading: int, valid: bool) -> None:
    leader, follower = (arm.bus for arm in pair)
    grip = leader.calibration["gripper"]
    grip.range_min, grip.range_max = low, high
    leader.registers["Present_Position"]["gripper"] = reading
    follower.registers["Present_Position"]["gripper"] = 1000 if reading < low else 3000
    with nullcontext() if valid else pytest.raises(ValueError, match="主臂 J6 实际位置"):
        teleop_guard.run_pair(*pair, 60, move=False)
    assert (grip.range_min, grip.range_max) == (low, high)
    follower.sync_write.assert_not_called()
    follower.enable_torque.assert_not_called()


def test_grip_feedback_does_not_mask_mismatch(pair: tuple) -> None:
    """Include the overhang in the start comparison even near 100 percent."""
    pair[0].bus.registers["Present_Position"]["gripper"] = 2600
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
    """A change just after the stability check invalidates the last snapshot."""

    def drift(*args: object) -> None:
        pair[0].bus.registers["Present_Position"]["wrist_roll"] += 500

    monkeypatch.setattr(teleop_guard, "_wait_for_alignment", drift)
    with pytest.raises(ValueError, match="J5"):
        teleop_guard.run_pair(*pair, 15, move=True)
    pair[1].bus.sync_write.assert_not_called()


def test_cancel(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ctrl+C during alignment must not write or engage torque."""
    monkeypatch.setattr(teleop_guard, "_wait_for_alignment", _wait_for_alignment)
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

    def move_after_hold(delay: float) -> None:
        if bus.sync_write.call_count > 2:
            raise OSError("lost")
        leader.bus.registers["Present_Position"].update(wrist_roll=1950, gripper=2090)

    monkeypatch.setattr(teleop_guard.time, "sleep", move_after_hold)
    with pytest.raises(OSError, match="lost"):
        teleop_guard.run_pair(*pair, 15, move=True)
    hold, *_, move = bus.sync_write.call_args_list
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
    positions["gripper"] = 2500
    samples = iter([2000, 2500, 2000, 2000, 2000])
    monkeypatch.setattr(teleop_guard.time, "sleep", lambda delay: positions.update(gripper=next(samples)))
    teleop_guard.run_pair(*pair, 15, move=False, watch=True)
    output = capsys.readouterr().out
    assert output.count("姿态匹配 1/3") == 2
    assert "J6 +25.00" in output and "姿态匹配 3/3" in output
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
    pair[0].bus.registers["Present_Position"]["gripper"] = 2500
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
        devices,
        "load_config",
        lambda: SimpleNamespace(teleop=pair[0].config, robot=pair[1].config, dataset=SimpleNamespace(fps=30)),
    )
    monkeypatch.setattr(Path, "is_char_device", lambda path: True)
    monkeypatch.setattr(devices, "calibration_path", lambda arm: Path(__file__))
    monkeypatch.setattr(devices, "reserve_port", lambda port: nullcontext())
    monkeypatch.setattr(devices, "SO101Leader", lambda config: pair[0])

    def follower(config: devices.SO101FollowerConfig) -> devices.SO101Follower:
        assert config.cameras == {}
        pair[1].config = config
        return pair[1]

    monkeypatch.setattr(devices, "SO101Follower", follower)
    return tmp_path / "dualarmlab-logs" / "teleop"


@pytest.mark.parametrize("mode", ["once", "watch", "fault", "manual"])
def test_pose_read_only(
    pair: tuple, cli_dir: Path, mode: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Even a fault or a cancelled watch must leave torque and both camera streams untouched."""
    pytest.importorskip("placo")
    from scripts.DualArmLab import pose

    leader, follower = pair
    bus = follower.bus
    bus.write = Mock(side_effect=AssertionError("unexpected register write"))
    bus.registers["Torque_Enable"] = dict.fromkeys(bus.motors, 1)
    if mode == "fault":
        bus.registers["Status"]["wrist_flex"] = 1
        with pytest.raises(SystemExit, match="1"):
            so101.main(["pose"])
        assert "Status" in capsys.readouterr().err
    elif mode == "manual":
        with pytest.raises(SystemExit, match="1"):
            so101.main(["calibrate-tcp", "--kind", "probe", "--collect"])
        assert "卸力" in capsys.readouterr().err
    else:
        monkeypatch.setattr(pose.time, "sleep", Mock(side_effect=KeyboardInterrupt))
        so101.main(["pose", "--json"] + (["--watch"] if mode == "watch" else []))
        row = json.loads(capsys.readouterr().out)
        assert row["source"] == "follower" and row["arm_id"] == follower.config.id
        assert row["t_state_ns"] > 0 and len(row["servo_calibration_sha256"]) == 64
        assert row["state"] == [0, 0, 0, 0, 0, 50]
        assert row["T_base_tcp"] is None and row["T_base_probe"] is None
    assert not cli_dir.exists()
    leader.bus.connect.assert_not_called()
    bus.connect.assert_called_once()
    bus.write.assert_not_called()
    bus.sync_write.assert_not_called()
    bus.enable_torque.assert_not_called()
    bus.disable_torque.assert_not_called()
    bus.disconnect.assert_called_once_with(disable_torque=False)


def test_collect_pivot_then_probe_with_same_follower(
    pair: tuple,
    cli_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Replay a pivot through the real normalization and mock register I/O, including calibration changes."""
    pytest.importorskip("placo")
    bus = pair[1].bus
    fixture = Path(__file__).resolve().parents[2] / "examples/DualArmLab/calibration/pivot.jsonl"
    values = iter(json.loads(line)["state"] for line in fixture.read_text().splitlines())

    def place_probe(prompt: str) -> str:
        q = next(values, None)
        if q is None:
            return "done"
        for name, angle in zip(joints.JOINTS, q, strict=True):
            tick = 1000 + 20 * angle if name == "gripper" else 2000 + angle * 4095 / 360
            bus.registers["Present_Position"][name] = round(tick)
        return ""

    monkeypatch.setattr("builtins.input", place_probe)
    out = tmp_path / "probe.yaml"
    so101.main(["calibrate-tcp", "--kind", "probe", "--collect", "--output", str(out), "--max-error-mm", "1"])
    capsys.readouterr()
    so101.main(["pose", "--json", "--tcp", str(out)])
    sample = json.loads(capsys.readouterr().out)
    np.testing.assert_allclose(
        np.array(sample["T_base_probe"])[:3, 3], [0.30011, -0.05331, 0.08926], atol=0.001
    )
    assert sample["tool_offset_id"] and sample["T_base_tcp"] is None
    monkeypatch.setattr(devices, "calibration_path", lambda arm: fixture)
    with pytest.raises(SystemExit, match="1"):
        so101.main(["pose", "--tcp", str(out)])
    assert "校准版本" in capsys.readouterr().err
    pair[0].bus.connect.assert_not_called()
    bus.sync_write.assert_not_called()
    bus.disable_torque.assert_not_called()
    bus.enable_torque.assert_not_called()
    assert bus.disconnect.call_count == 3
    assert all(call.kwargs == {"disable_torque": False} for call in bus.disconnect.call_args_list)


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


@pytest.mark.parametrize("role", ["leader", "follower"])
def test_probe_six_axis_feedback(
    pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, role: str
) -> None:
    monkeypatch.setattr("sys.argv", ["so101.py", "probe", role])
    so101.main()
    output = capsys.readouterr().out
    if role == "follower":
        lines = [" ".join(line.split()) for line in output.splitlines() if "电流原值" in line]
        assert lines == [f"J{i} 状态码 0 | 电流原值 {6 - i} | 负载原值 {-94 - i}" for i in range(1, 7)]
        assert "J6 型号编号 777  固件 2.43  力矩开关 0  温度原值 30" in output
        assert [call.args[0] for call in pair[1].bus.sync_read.call_args_list] == [
            "Present_Position",
            "Model_Number",
            "Firmware_Major_Version",
            "Firmware_Minor_Version",
            "Torque_Enable",
            "Present_Temperature",
            "Status",
            "Present_Current",
            "Present_Load",
        ]
    else:
        assert "电流原值" not in output
        assert [call.args[0] for call in pair[0].bus.sync_read.call_args_list] == ["Present_Position"]
    selected, unused = pair if role == "leader" else pair[::-1]
    selected.bus.disconnect.assert_called_once_with(disable_torque=False)
    unused.bus.connect.assert_not_called()
    unused.bus.disconnect.assert_not_called()
    for arm in pair:
        arm.bus.read.assert_not_called()
        arm.bus.sync_write.assert_not_called()
        arm.bus.enable_torque.assert_not_called()
        arm.bus.disable_torque.assert_not_called()
    assert not cli_dir.exists()


@pytest.mark.parametrize("missing_info", [False, True])
def test_probe_fault_is_visible(
    pair: tuple,
    cli_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    missing_info: bool,
) -> None:
    monkeypatch.setattr("sys.argv", ["so101.py", "probe", "follower"])
    bus = pair[1].bus
    bus.registers["Status"]["gripper"] = 32
    if missing_info:
        del bus.registers["Model_Number"]
    with pytest.raises(SystemExit) as stop:
        so101.main()
    assert stop.value.code == 1
    output = capsys.readouterr()
    assert ("附加信息读取失败" if missing_info else "固件 2.43") in output.out
    assert "J6 的 Status 为 32" in output.err
    bus.sync_write.assert_not_called()
    bus.enable_torque.assert_not_called()
    bus.disable_torque.assert_not_called()
    bus.disconnect.assert_called_once_with(disable_torque=False)


@pytest.mark.parametrize("fault", ["elbow_flex", "gripper"])
def test_feedback_reports_and_status_stop(
    pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """A status fault interrupts sampling and the last attempted frame must not look like a write."""
    monkeypatch.setattr("sys.argv", ["so101.py", "teleoperate"])
    leader, follower = pair
    monkeypatch.setattr(devices, "load_teleop_settings", lambda: (30, follower.config.max_relative_target))
    leader.bus.registers["Present_Position"]["gripper"] = 2200
    bus = follower.bus

    def advance(delay: float) -> None:
        if bus.sync_write.call_count == 2:
            bus.registers["Present_Current"]["gripper"] = 18
            bus.registers["Present_Load"]["gripper"] = 75
        else:
            bus.registers["Status"][fault] = 32

    monkeypatch.setattr(teleop_guard.time, "sleep", advance)
    with pytest.raises(SystemExit):
        so101.main()
    leader.bus.read.assert_not_called()
    bus.read.assert_not_called()
    extra = ("Present_Current", "Present_Load")
    assert not any(c.args[0] in extra for c in leader.bus.sync_read.call_args_list)
    reads = [c for c in bus.sync_read.call_args_list if c.args[0] in extra]
    assert [c.args for c in reads] == [("Present_Current",), ("Present_Load",)] * 2
    assert all(c.kwargs == {"normalize": False, "num_retry": 1} for c in reads)
    assert bus.sync_write.call_count == 3  # Initial hold and two frames.
    bus.disable_torque.assert_called_once()
    (raw,) = cli_dir.glob("*.jsonl")
    summary, details = motion_log.report_paths(raw)
    frames = [row for row in map(json.loads, raw.read_text().splitlines()) if row["event"] == "frame"]
    assert [(f.get("j6_current_raw"), f.get("j6_load_raw")) for f in frames] == [
        (0, -100),
        (18, 75),
        (None, None),
    ]
    assert frames[0]["read_ms"] >= frames[0]["feedback_read_ms"] >= 0
    assert frames[0]["current_raw"] == {f"J{i}": 6 - i for i in range(1, 7)}
    assert frames[0]["load_raw"] == {f"J{i}": -94 - i for i in range(1, 7)}
    assert frames[0]["status"] == dict.fromkeys(frames[0]["current_raw"], 0)
    axis = joints.joint_label(fault)
    assert frames[2]["status"][axis] == 32 and not frames[2]["write_ok"]
    assert frames[2]["j6_status"] == frames[2]["status"]["J6"]
    assert "current_raw" not in frames[2] and "load_raw" not in frames[2]
    report = summary.read_text(encoding="utf-8")
    assert f"{axis} 状态码为 32" in report and "0 至 18（2 次）" in report and "-100 至 75（2 次）" in report
    assert "停机前 2 秒" in report and "状态码 0、32" in report
    assert (
        "手柄请求    60.00%" in report and "下发目标    53.00%" in report and "从臂实测    50.00%" in report
    )
    assert "Status" not in report and "ValueError" not in report
    with details.open(encoding="utf-8-sig", newline="") as stream:
        first, second, rejected = csv.DictReader(stream)
    assert first["J6 电流原值"] == "0" and first["J6 负载原值"] == "-100"
    assert first["J6 下发刻度"] == "2060" and first["J6 实测刻度"] == "2000"
    assert second["J6 电流原值"] == "18" and second["J6 负载原值"] == "75"
    for i in range(1, 7):
        assert first[f"J{i} 电流原值"] == str(6 - i)
        assert first[f"J{i} 负载原值"] == str(-94 - i)
        assert first[f"J{i} 状态码"] == "0"
        assert rejected[f"J{i} 电流原值"] == rejected[f"J{i} 负载原值"] == ""
    assert rejected[f"{axis} 状态码"] == "32" and rejected["发送结果"] == "未发送"
    assert rejected["J6 电流原值"] == rejected["J6 负载原值"] == rejected["J6 下发刻度"] == ""


@pytest.mark.parametrize("failure", ["disconnected", "missing", "invalid"])
def test_failed_group_sample(
    pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    monkeypatch.setattr("sys.argv", ["so101.py", "teleoperate"])
    bus = pair[1].bus
    original = bus.sync_read.side_effect

    def read(key: str, **kwargs: object) -> dict:
        values = original(key, **kwargs)
        if key == "Present_Load":
            if failure == "disconnected":
                raise ConnectionError("lost")
            if failure == "missing":
                del values["elbow_flex"]
            else:
                values["elbow_flex"] = True
        return values

    bus.sync_read.side_effect = read
    with pytest.raises(SystemExit):
        so101.main()
    assert bus.sync_write.call_count == 1  # Only the initial hold.
    bus.disable_torque.assert_called_once()
    (details,) = cli_dir.glob("运动明细_*.csv")
    with details.open(encoding="utf-8-sig", newline="") as stream:
        (row,) = csv.DictReader(stream)
    assert row["J3 电流原值"] == "3" and row["J3 负载原值"] == ""
    assert row["J6 电流原值"] == "0" and row["J6 负载原值"] == ""
    assert row["发送结果"] == "未发送"
    (summary,) = cli_dir.glob("遥操摘要_*.txt")
    assert "六轴负载读取失败" in summary.read_text(encoding="utf-8")


def test_feedback_latency_cannot_bypass_freshness(
    pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.argv", ["so101.py", "teleoperate"])
    bus = pair[1].bus
    now = Mock(return_value=0.0)

    original = bus.sync_read.side_effect

    def slow_read(key: str, **kwargs: object) -> dict:
        if key in ("Present_Current", "Present_Load"):
            now.return_value += 0.15
        return original(key, **kwargs)

    bus.sync_read.side_effect = slow_read
    monkeypatch.setattr(teleop_guard, "time", SimpleNamespace(monotonic=now, sleep=Mock()))
    with pytest.raises(SystemExit):
        so101.main()
    assert bus.sync_write.call_count == 1
    bus.disable_torque.assert_called_once()
    (summary,) = cli_dir.glob("遥操摘要_*.txt")
    assert "过期指令" in summary.read_text(encoding="utf-8")


def test_direct_follow_logs_sustained_offset(
    pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replay the 46-count J3 offset past the old timeout, including both reads each cycle."""
    monkeypatch.setattr("sys.argv", ["so101.py", "teleoperate"])
    leader, follower = pair
    clock = Mock(return_value=0.0)
    bus = follower.bus
    regs = bus.registers
    original = bus.sync_read.side_effect
    regs["Present_Current"]["elbow_flex"] = 999
    regs["Present_Position"]["elbow_flex"] = 1955
    leader.bus.registers["Present_Position"]["elbow_flex"] = 1955

    def read(key: str, **kwargs: object) -> dict:
        if key in ("Present_Current", "Present_Load"):
            clock.return_value += 0.001
        return original(key, **kwargs)

    def advance(delay: float) -> None:
        assert delay == pytest.approx(1 / 60 - 0.002)
        clock.return_value += delay
        if clock.return_value >= 3.5:
            raise KeyboardInterrupt
        regs["Present_Current"]["elbow_flex"] = 7
        if clock.return_value >= 2.1:
            leader.bus.registers["Present_Position"]["elbow_flex"] = 1909

    bus.sync_read.side_effect = read
    monkeypatch.setattr(teleop_guard, "time", SimpleNamespace(monotonic=clock, sleep=advance))
    monkeypatch.setattr(motion_log, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(
        executor, "time", SimpleNamespace(monotonic=clock, perf_counter_ns=lambda: round(clock() * 1e9))
    )
    so101.main()
    bus.disable_torque.assert_called_once()
    (summary,) = cli_dir.glob("遥操摘要_*.txt")
    report = summary.read_text(encoding="utf-8")
    tail, overall = report.split("从臂全程采样")
    assert "60.00 赫兹" in report and "电流与负载采样平均耗时    2.00 毫秒" in report
    assert "操作中断" in report and "J3  末帧偏差 46   最大 46" in tail and "容差" not in tail
    assert "电流 7 至 7 " in tail and "7 至 999" not in tail and "7 至 999" in overall
    (details,) = cli_dir.glob("运动明细_*.csv")
    with details.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert all(row["发送结果"] == "已发送" for row in rows)
    assert rows[-1]["J3 下发目标（度）"] != ""
    assert rows[-1]["J3 上帧目标减实测（刻度）"] == "-46"
    assert rows[-1]["J3 电流原值"] == "7" and rows[-1]["J3 负载原值"] == "-97"


def test_legacy_feedback_and_dropped_frame(tmp_path: Path) -> None:
    """Never infer J1–J5 currents from a J6-only log or a target across a dropped frame."""
    raw = tmp_path / "teleop_legacy.jsonl"
    first = {
        "event": "frame",
        "seq": 1,
        "elapsed_ms": 20,
        "write_ok": True,
        "command_raw": {"J6": 2001},
        "follower_raw": {"J6": 2000},
        "j6_current_raw": 0,
        "j6_load_raw": -11,
        "j6_status": 0,
        "j6_read_ms": 0.65,
    }
    rows = [
        {"event": "start", "elapsed_ms": 0},
        {"event": "alignment", "stall_timeout_s": 1.0, "tracking_tolerance_raw": {"J6": 86}},
        {"event": "following", "elapsed_ms": 10, "hold_raw": {"J6": 2000}},
        first,
        dict(first, seq=3, elapsed_ms=50, write_ok=False),
        {"event": "stop", "elapsed_ms": 3000, "reason": "KeyboardInterrupt", "dropped": 1},
    ]
    raw.write_text("".join(json.dumps(dict(row, time="2026-12-13T12:00:00.123")) + "\n" for row in rows))
    summary, details = motion_report.write_reports(raw)
    report = summary.read_text(encoding="utf-8")
    assert "2 帧，覆盖 0.03 秒" in report and "容差 86" in report
    with details.open(encoding="utf-8-sig", newline="") as stream:
        one, three = csv.DictReader(stream)
    assert one["J6 上帧目标减实测（刻度）"] == "0" and three["J6 上帧目标减实测（刻度）"] == ""
    assert one["J6 负载原值"] == "-11" and one["J6 电流原值"] == "0" and one["J3 电流原值"] == ""


@pytest.mark.parametrize("side", ["leader", "follower"])
@pytest.mark.parametrize("clip", [False, True])
def test_teleop_j4_uses_calibrated_range(
    pair: tuple,
    cli_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    clip: bool,
    capsys: pytest.CaptureFixture,
) -> None:
    """Cross +90° in either direction of the link, then reject a true calibration violation."""
    monkeypatch.setattr("sys.argv", ["so101.py", "teleoperate"])
    if clip:
        caps = pair[1].config.max_relative_target
        monkeypatch.setattr(devices, "load_teleop_settings", lambda: (30, caps))
    for arm in pair:
        cal = arm.bus.calibration["wrist_flex"]
        cal.range_min, cal.range_max = 803, 3146
        arm.bus.registers["Present_Position"]["wrist_flex"] = 2998  # +89.98°
    pair[0].bus.registers["Present_Position"]["shoulder_pan"] = 2050
    bus = pair[0 if side == "leader" else 1].bus
    samples = iter([3001, 3147])  # +90.24°，然后超出校准上限一个刻度

    def cross_limit(delay: float) -> None:
        bus.registers["Present_Position"]["wrist_flex"] = next(samples)

    monkeypatch.setattr(teleop_guard.time, "sleep", cross_limit)
    with pytest.raises(SystemExit, match="1"):
        so101.main()
    (path,) = cli_dir.glob("*.jsonl")
    assert str(path) in capsys.readouterr().out
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["event"] for row in events] == [
        "start",
        "alignment",
        "startup_torque",
        "startup_torque",
        "startup_torque",
        "following",
        "frame",
        "frame",
        "frame",
        "stop",
    ]
    assert events[1]["fps_cap"] == (30 if clip else 60)
    assert events[1]["stall_timeout_s"] is None
    if clip:
        assert events[1]["tracking_tolerance_raw"]["J1"] == 44
    else:
        assert events[1]["tracking_tolerance_raw"] is None
    assert (events[1]["step_raw"] is not None) == clip
    first, crossed, rejected, last = events[-4:]
    assert first["leader_raw"]["J1"] == 2050
    assert first["follower_raw"]["J1"] == 2000
    assert first["target_raw"]["J1"] == 2050
    assert first["phase"] == "following"
    assert first["command_raw"]["J1"] == (2022 if clip else 2050)
    assert first["limited"] == (["J1"] if clip else [])
    assert first["write_ok"] and first["read_ms"] >= 0 and first["write_ms"] >= 0
    assert crossed["seq"] == 2 and crossed["dt_ms"] >= 0
    assert crossed[side]["J4"] == pytest.approx(90.24, abs=0.01)
    assert crossed["write_ok"] and crossed["command_raw"]["J4"] == crossed["target_raw"]["J4"]
    assert crossed["command_raw"]["J4"] == (3001 if side == "leader" else 2998)
    assert rejected["seq"] == 3 and rejected[f"{side}_raw"]["J4"] == 3147
    assert not rejected["write_ok"] and "command_raw" not in rejected
    assert "J4 实际位置 3147 超出 803–3146" in last["reason"]
    assert last["frames"] == 3 and last["dropped"] == 0
    assert pair[1].bus.sync_write.call_count == 3
    pair[1].bus.disable_torque.assert_called_once()


def test_teleop_direct_rate_and_targets(
    pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Replay a 17° start, delayed feedback, a 5.1° leader move and the J4 feedback fault."""
    monkeypatch.setattr("sys.argv", ["so101.py", "teleoperate"])
    monkeypatch.setattr(teleop_guard, "_wait_for_alignment", _wait_for_alignment)
    leader, follower = pair
    # About -17 degrees each on J3/J4 and -10 percentage points on J6.
    leader.bus.registers["Present_Position"].update(elbow_flex=1806, wrist_flex=1804, gripper=1800)
    regs = follower.bus.registers
    now = 0.0
    delays: list[float] = []

    def advance(delay: float) -> None:
        nonlocal now
        now += delay
        if not follower.bus.sync_write.called:
            assert now <= 0.1
            return
        delays.append(delay)
        # First frames deliberately leave the follower behind the commands.
        if len(delays) == 1:
            leader.bus.registers["Present_Position"].update(shoulder_lift=1942, gripper=2080)
        if len(delays) == 6:
            regs["Present_Position"].update(regs["Goal_Position"])
        if len(delays) == 7:
            regs["Present_Position"]["wrist_flex"] = 5648

    monkeypatch.setattr(teleop_guard, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance))
    with pytest.raises(SystemExit):
        so101.main()
    assert "原位上力，开始跟随" in capsys.readouterr().out
    assert delays == pytest.approx([1 / 60] * 7)
    hold, first, *following = [call.args[1] for call in follower.bus.sync_write.call_args_list]
    assert set(hold.values()) == {2000}
    assert first == dict(hold, elbow_flex=1806, wrist_flex=1804, gripper=1800)
    assert following == [dict(first, shoulder_lift=1942, gripper=2080)] * 6
    (path,) = cli_dir.glob("*.jsonl")
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [e["event"] for e in events if e["event"] != "frame"] == [
        "start",
        "alignment",
        "startup_torque",
        "startup_torque",
        "startup_torque",
        "following",
        "stop",
    ]
    samples = [e for e in events if e["event"] == "startup_torque"]
    assert [s["stage"] for s in samples] == ["写入前", "写入后", "最终核对"]
    assert [set(s["torque"].values()) for s in samples] == [{0}, {0}, {1}]
    for frame in (row for row in events if row.get("write_ok")):
        assert frame["phase"] == "following" and not frame["limited"]
        assert frame["command_raw"] == frame["target_raw"]
    assert events[-2]["follower_raw"]["J4"] == 5648
    assert not events[-2]["write_ok"] and "J4" in events[-1]["reason"]
    follower.bus.disable_torque.assert_called_once()


@pytest.mark.parametrize("side", [0, 1])
def test_moving_arm_delays_handoff(pair: tuple, monkeypatch: pytest.MonkeyPatch, side: int) -> None:
    """A moving arm cannot trigger torque even if the two poses are close enough."""
    position = pair[side].bus.registers["Present_Position"]
    follower = pair[1].bus
    clock = Mock(return_value=0.0)

    def advance(delay: float) -> None:
        if follower.sync_write.called:
            assert clock.return_value == pytest.approx(0.2)
            raise KeyboardInterrupt
        clock.return_value += delay
        position["shoulder_pan"] = 2036

    monkeypatch.setattr(teleop_guard, "_wait_for_alignment", _wait_for_alignment)
    monkeypatch.setattr(teleop_guard, "time", SimpleNamespace(monotonic=clock, sleep=advance))
    with pytest.raises(KeyboardInterrupt):
        teleop_guard.run_pair(*pair, 60, move=True)
    follower.disable_torque.assert_called_once()


@pytest.mark.parametrize("fault", ["shoulder_lift", "elbow_flex", "gripper"])
def test_direct_grip_and_release_with_arm_offsets(
    pair: tuple, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """Keep following through the observed offsets and a blocked grip. Stop before writing a fault frame."""
    leader, follower = pair
    follower.config.max_relative_target = None
    handle = leader.bus.registers["Present_Position"]
    bus = follower.bus
    handle.update(shoulder_lift=2722, elbow_flex=1877)
    bus.registers["Present_Position"].update(shoulder_lift=2779, elbow_flex=1927)
    clock = Mock(return_value=0.0)

    def advance(delay: float) -> None:
        assert delay == pytest.approx(1 / 60)
        clock.return_value += delay
        frame = bus.sync_write.call_count - 1  # Exclude the initial hold.
        if frame == 1:
            handle["gripper"] = 1000
            bus.registers["Present_Position"]["gripper"] = 1300
        elif frame == 121:
            handle["gripper"] = 2800
        elif frame == 122:
            bus.registers["Status"][fault] = 32
        assert frame <= 122

    monkeypatch.setattr(teleop_guard, "time", SimpleNamespace(monotonic=clock, sleep=advance))
    with pytest.raises(ValueError, match=f"{joints.joint_label(fault)} 的 Status 为 32"):
        teleop_guard.run_pair(*pair, 60, move=True)
    hold, *sent = [call.args[1] for call in bus.sync_write.call_args_list]
    assert hold["shoulder_lift"] == 2779 and hold["elbow_flex"] == 1927
    assert all(row["shoulder_lift"] == 2722 and row["elbow_flex"] == 1877 for row in sent)
    assert [row["gripper"] for row in sent] == [2000] + [1000] * 120 + [2800]
    bus.disable_torque.assert_called_once()
    assert not any(bus.registers["Torque_Enable"].values())


def test_j6_contact_keeps_arm_targets_and_honors_fault(
    pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.argv", ["so101.py", "teleoperate"])
    leader, follower = pair
    bus = follower.bus
    handle = leader.bus.registers["Present_Position"]
    bus.registers["Present_Current"]["gripper"] = 520
    bus.registers["Present_Load"]["gripper"] = -500
    handle["gripper"] = 1800

    def advance(delay: float) -> None:
        frame = bus.sync_write.call_count - 1
        handle["shoulder_pan"] += 1
        if frame == 5:
            handle["gripper"] = 1000
        if frame == 9:
            bus.registers["Status"]["gripper"] = 32
        assert frame <= 9

    monkeypatch.setattr(teleop_guard.time, "sleep", advance)
    with pytest.raises(SystemExit) as stopped:
        so101.main()
    assert stopped.value.code == 1
    hold, *sent = [call.args[1] for call in bus.sync_write.call_args_list]
    assert hold["gripper"] == 2000
    assert [s["gripper"] for s in sent] == [1800] * 4 + [1980] * 4 + [1985]
    assert [s["shoulder_pan"] for s in sent] == list(range(2000, 2009))
    bus.disable_torque.assert_called_once()
    assert not any(bus.registers["Torque_Enable"].values())
    (raw,) = cli_dir.glob("*.jsonl")
    summary, details = motion_log.report_paths(raw)
    report = summary.read_text(encoding="utf-8")
    assert "J6 状态码为 32" in report and "首次检测接触    第 5 帧" in report
    assert "电流偏高后减小闭合量 1 次" in report
    with details.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[5]["J6 夹持状态"] == "夹持保持"
    assert rows[5]["J6 接触刻度"] == "2000" and rows[5]["J6 原请求刻度"] == "1000"
    assert rows[5]["J6 下发刻度"] == "1980" and rows[5]["限步关节"] == ""
    assert rows[8]["J6 电流调节量（刻度）"] == "5" and rows[8]["J6 下发刻度"] == "1985"
    assert rows[9]["发送结果"] == "未发送" and not rows[9]["J6 下发刻度"]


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
        summary, details = motion_log.report_paths(path)
        assert "操作中断" in summary.read_text(encoding="utf-8")
        assert details.is_file()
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
    summary, details = motion_log.report_paths(path)
    assert "未进入跟随阶段" in summary.read_text(encoding="utf-8")
    assert len(details.read_text(encoding="utf-8-sig").splitlines()) == 1
    pair[1].bus.sync_write.assert_not_called()


def test_report_failure_after_disconnect(
    pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr("sys.argv", ["so101.py", "teleoperate"])
    monkeypatch.setattr(teleop_guard.time, "sleep", Mock(side_effect=RuntimeError("signal lost")))
    disconnected = []

    def fail_report(path: Path) -> None:
        disconnected.extend(arm.bus.disconnect.called for arm in pair)
        raise OSError("disk full")

    monkeypatch.setattr(motion_log, "write_reports", fail_report)
    with pytest.raises(SystemExit):
        so101.main()
    assert disconnected == [True, True]
    errors = capsys.readouterr().err
    assert "中文日志生成失败" in errors and "signal lost" in errors
    (raw,) = cli_dir.glob("teleop_*.jsonl")
    assert "signal lost" in raw.read_text().splitlines()[-1]
    pair[1].bus.disable_torque.assert_called_once()


def test_motion_log_disk_error(
    pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """A write/flush failure must not mask the original stop or prevent torque cleanup."""
    monkeypatch.setattr("sys.argv", ["so101.py", "teleoperate"])
    stream = Mock()
    stream.write.side_effect = OSError("disk full")
    stream.close.side_effect = OSError("flush failed")
    monkeypatch.setattr(motion_log, "_new_file", lambda source: stream)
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


def test_wrist_roll_boundary(pair: tuple) -> None:
    """Reject a roll crossing the single-turn boundary."""
    for arm, value in zip(pair, (4000, 15), strict=True):
        cal = arm.bus.calibration["wrist_roll"]
        cal.range_min, cal.range_max = 0, 4095
        arm.bus.registers["Present_Position"]["wrist_roll"] = value
    with pytest.raises(ValueError, match="单圈边界"):
        teleop_guard.run_pair(*pair, 15, move=True)
    pair[1].bus.sync_write.assert_not_called()


def test_j4_target_must_fit_follower_calibration(pair: tuple) -> None:
    """Each arm reports an in-range position, but the leader requests more travel than the follower has."""
    lead, follow = (arm.bus for arm in pair)
    lead.calibration["wrist_flex"].range_max = 3400
    lead.registers["Present_Position"]["wrist_flex"] = 3300
    follow.registers["Present_Position"]["wrist_flex"] = 2999
    with pytest.raises(ValueError, match="J4 目标 .* 超出 1000–3000"):
        teleop_guard.run_pair(*pair, 60, move=True)
    follow.sync_write.assert_not_called()
    follow.enable_torque.assert_not_called()


def test_j4_above_90_at_start_and_manual_hold(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """A valid wrist position also works through preflight, hold and the mixed-torque recheck."""
    for arm in pair:
        arm.bus.calibration["wrist_flex"].range_max = 3400
        arm.bus.registers["Present_Position"]["wrist_flex"] = 3300
    bus = pair[1].bus
    monkeypatch.setattr(teleop_guard.time, "sleep", Mock())
    teleop_guard.run_pair(*pair, 60, move=False)
    bus.sync_write.assert_not_called()
    with teleop_guard.hold_current(bus, None):
        assert bus.registers["Goal_Position"]["wrist_flex"] == 3300
    assert not any(bus.registers["Torque_Enable"].values())
    bus.sync_write.reset_mock()
    _mixed_hold(bus)

    def settle(delay: float) -> None:
        if bus.sync_write.call_count > 1:
            raise KeyboardInterrupt
        bus.registers["Torque_Enable"]["elbow_flex"] = 1

    monkeypatch.setattr(teleop_guard, "time", SimpleNamespace(monotonic=lambda: 0.0, sleep=settle))
    with pytest.raises(KeyboardInterrupt):
        teleop_guard.run_pair(*pair, 60, move=True)
    assert bus.sync_write.call_count == 2
    assert not any(bus.registers["Torque_Enable"].values())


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


def _mixed_hold(bus: Mock) -> None:
    """模拟写入原位目标后只有 J3 未上力。"""
    write = bus.sync_write.side_effect

    def on_write(key: str, data: dict, **kwargs: object) -> None:
        write(key, data, **kwargs)
        if key == "Goal_Position" and bus.sync_write.call_count == 1:
            bus.registers["Torque_Enable"] = dict.fromkeys(bus.motors, 1)
            bus.registers["Torque_Enable"]["elbow_flex"] = 0

    bus.sync_write.side_effect = on_write


@pytest.mark.parametrize(("settles_on", "state"), [(1, 1), (2, 1), (1, 0), (2, 0)])
def test_startup_torque_settles(
    pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch, settles_on: int, state: int
) -> None:
    monkeypatch.setattr("sys.argv", ["so101.py", "teleoperate"])
    bus = pair[1].bus
    _mixed_hold(bus)
    clock = Mock(return_value=0.0)
    waits = []

    def advance(delay: float) -> None:
        if bus.sync_write.call_count > 1:
            raise KeyboardInterrupt
        bus.enable_torque.assert_not_called()
        waits.append(delay)
        clock.return_value += delay
        if len(waits) == settles_on:
            bus.registers["Torque_Enable"] = dict.fromkeys(bus.motors, state)

    monkeypatch.setattr(teleop_guard, "time", SimpleNamespace(monotonic=clock, sleep=advance))
    so101.main()
    assert waits == [0.01] * settles_on
    assert bus.enable_torque.call_count == 1 - state
    assert bus.sync_write.call_count == 2  # 一次保持，一次跟随
    bus.disable_torque.assert_called_once()
    (raw,) = cli_dir.glob("*.jsonl")
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    snapshots = [r for r in rows if r["event"] == "startup_torque"]
    assert [r["stage"] for r in snapshots] == [
        "写入前",
        "写入后",
        *(f"复读 {i + 1}" for i in range(settles_on)),
        "最终核对",
    ]
    assert snapshots[1]["torque"] == {f"J{i}": int(i != 3) for i in range(1, 7)}
    assert set(snapshots[-2]["torque"].values()) == {state}
    assert set(snapshots[-1]["torque"].values()) == {1}
    assert rows[-1]["frames"] == 1
    summary, _ = motion_log.report_paths(raw)
    report = summary.read_text(encoding="utf-8")
    assert "复读 1" in report and "最终核对" in report


def test_persistent_mixed_torque_report(
    pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr("sys.argv", ["so101.py", "teleoperate"])
    bus = pair[1].bus
    _mixed_hold(bus)
    sleep = Mock()
    monkeypatch.setattr(teleop_guard, "time", SimpleNamespace(monotonic=lambda: 0.0, sleep=sleep))
    with pytest.raises(SystemExit):
        so101.main()
    assert sleep.call_count == 2 and bus.sync_write.call_count == 1
    bus.enable_torque.assert_not_called()
    bus.disable_torque.assert_called_once()
    assert not any(bus.registers["Torque_Enable"].values())
    assert "未上力的关节为 J3" in capsys.readouterr().err
    (raw,) = cli_dir.glob("*.jsonl")
    events = [json.loads(line) for line in raw.read_text().splitlines()]
    assert [r["stage"] for r in events if r["event"] == "startup_torque"] == [
        "写入前",
        "写入后",
        "复读 1",
        "复读 2",
    ]
    assert events[-1]["frames"] == 0
    summary, csv_file = motion_log.report_paths(raw)
    report = summary.read_text(encoding="utf-8")
    assert "未进入跟随阶段" in report and "未上力的关节为 J3" in report
    assert "复读 2" in report and "J2 1   J3 0   J4 1" in report
    assert len(csv_file.read_text(encoding="utf-8-sig").splitlines()) == 1


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        ("status", "Status"),
        ("mode", "Operating_Mode"),
        ("goal", "回读"),
        ("movement", "移动"),
        ("timeout", "超时"),
        ("invalid", "力矩读数异常"),
    ],
)
def test_stop_on_fault_during_recheck(
    pair: tuple, monkeypatch: pytest.MonkeyPatch, fault: str, expected: str
) -> None:
    bus = pair[1].bus
    _mixed_hold(bus)
    clock = Mock(return_value=0.0)

    def inject(delay: float) -> None:
        assert clock.return_value == 0
        clock.return_value += delay
        regs = bus.registers
        if fault == "status":
            regs["Status"]["elbow_flex"] = 32
        elif fault == "mode":
            regs["Operating_Mode"]["elbow_flex"] = 1
        elif fault == "movement":
            regs["Present_Position"]["elbow_flex"] += 50
        elif fault == "goal":
            regs["Goal_Position"]["elbow_flex"] += 1
        elif fault == "invalid":
            regs["Torque_Enable"]["elbow_flex"] = 2
        else:
            clock.return_value += 0.1
            regs["Torque_Enable"] = dict.fromkeys(bus.motors, 0)

    monkeypatch.setattr(teleop_guard, "time", SimpleNamespace(monotonic=clock, sleep=inject))
    with pytest.raises((RuntimeError, ValueError), match=expected):
        teleop_guard.run_pair(*pair, 60, move=True)
    assert bus.sync_write.call_count == 1
    bus.enable_torque.assert_not_called()
    bus.disable_torque.assert_called_once()
    bus.disconnect.assert_called_once_with(disable_torque=False)


def test_manual_hold_rejects_mixed_torque_immediately(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    bus = pair[1].bus
    _mixed_hold(bus)
    sleep = Mock()
    monkeypatch.setattr(teleop_guard.time, "sleep", sleep)
    with pytest.raises(RuntimeError, match="仅部分关节上力"), teleop_guard.hold_current(bus, None):
        pytest.fail("Unexpected hold")
    sleep.assert_called_once_with(0.2)  # 手动锁定原有的静止检查
    bus.enable_torque.assert_not_called()
    bus.disable_torque.assert_called_once()


def test_final_mixed_torque_must_not_retry(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    bus = pair[1].bus

    def partial() -> None:
        bus.registers["Torque_Enable"]["elbow_flex"] = 1

    bus.enable_torque.side_effect = partial
    sleep = Mock()
    monkeypatch.setattr(teleop_guard.time, "sleep", sleep)
    with pytest.raises(RuntimeError, match="未能确认.*J3 1"):
        teleop_guard.run_pair(*pair, 60, move=True)
    sleep.assert_not_called()
    bus.enable_torque.assert_called_once()
    assert bus.sync_write.call_count == 1
    bus.disable_torque.assert_called_once()


@pytest.mark.parametrize("fault", ["interrupt", "serial", "late"])
def test_recheck_cleanup(pair: tuple, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    bus = pair[1].bus
    _mixed_hold(bus)
    clock = Mock(return_value=0.0)
    original = bus.sync_read.side_effect

    def delayed_read(key: str, **kwargs: object) -> dict:
        if clock.return_value > 0 and key == "Goal_Position":
            if fault == "serial":
                raise ConnectionError("lost")
            clock.return_value += 0.06  # 即使此时全部为 0，也不能采纳过期读数
        return original(key, **kwargs)

    def wait(delay: float) -> None:
        if fault == "interrupt":
            raise KeyboardInterrupt
        clock.return_value += delay
        bus.registers["Torque_Enable"] = dict.fromkeys(bus.motors, 0)

    bus.sync_read.side_effect = delayed_read
    monkeypatch.setattr(teleop_guard, "time", SimpleNamespace(monotonic=clock, sleep=wait))
    error = {"interrupt": KeyboardInterrupt, "serial": ConnectionError, "late": RuntimeError}[fault]
    with pytest.raises(error):
        teleop_guard.run_pair(*pair, 60, move=True)
    bus.enable_torque.assert_not_called()
    assert bus.sync_write.call_count == 1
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
    pair[0].bus.registers["Present_Position"]["wrist_flex"] += 300
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(
        teleop_guard,
        "time",
        SimpleNamespace(monotonic=clock, sleep=lambda delay: setattr(clock, "return_value", 46)),
    )
    monkeypatch.setattr(teleop_guard, "_wait_for_alignment", _wait_for_alignment)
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
    pair[0].bus.registers["Present_Position"].update(shoulder_lift=1700, wrist_flex=1750, gripper=2500)
    with pytest.raises(ValueError) as error:
        teleop_guard.run_pair(*pair, 15, move=False)
    assert str(error.value) == "待对齐（主减从）  J2 -26.37°  |  J4 -21.98°  |  J6 +25.00 个百分点"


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


def test_replay_uses_actual_feedback_twice_and_keeps_j6_state(
    pair: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    """每个 30 Hz 意图复用两次，两轮间仍需重新查询电流并保持接触状态。"""
    monkeypatch.setattr(executor.time, "sleep", Mock())
    leader, follower = pair
    bus = follower.bus
    bus.registers["Present_Current"]["gripper"] = 520
    bus.registers["Present_Load"]["gripper"] = -500
    action = interface.action_request([0, 0, 0, 0, 0, 40])
    log = Mock()
    executor.run_automatic(follower, log, actions=[action] * 5)
    leader.bus.sync_read.assert_not_called()
    leader.bus.sync_write.assert_not_called()
    rows = [call.args[1] for call in log.frame.call_args_list]
    assert [row["action_index"] for row in rows] == [i // 2 for i in range(10)]
    assert sum(call.args[0] == "Present_Current" for call in bus.sync_read.call_args_list) == 10
    assert all(row["write_ok"] and row["action_source"] == "replay" and "leader" not in row for row in rows)
    assert all(
        row["t_state_ns"] <= row["t_obs_ns"] <= row["t_request_ns"] <= row["t_write_ns"] for row in rows
    )
    assert rows[0]["state"] == [0, 0, 0, 0, 0, 50]
    assert rows[0]["action"][-1] == 40
    assert rows[0]["action_sent"][-1] == 47
    assert rows[4]["j6_state"] == "夹持保持"
    assert rows[4]["action_sent"][-1] == 49
    assert rows[8]["j6_relief_raw"] == 5
    bus.disable_torque.assert_called_once()
    assert not any(bus.registers["Torque_Enable"].values())


@pytest.mark.parametrize("invalid", [101, -1, float("nan"), float("inf")])
def test_automatic_invalid_tail_never_arms(pair: tuple, invalid: float) -> None:
    follower = pair[1]
    action = interface.action_request([0, 0, 0, 0, 0, 50])
    with pytest.raises(ValueError, match="第 1 帧"):
        executor.run_automatic(follower, Mock(), actions=[action, {**action, "gripper": invalid}])
    follower.bus.sync_write.assert_not_called()
    follower.bus.enable_torque.assert_not_called()


def test_automatic_no_motion_before_full_preflight(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    follower = pair[1]
    action = interface.action_request([0, 0, 0, 0, 0, 50])
    with pytest.raises(ValueError, match="一个动作来源"):
        executor.run_automatic(follower, Mock(), actions=[action], policy=Mock(), seconds=1)
    with pytest.raises(ValueError, match="一个动作来源"):
        executor.run_automatic(follower, Mock())
    with pytest.raises(ValueError, match="第 0 帧"):
        executor.run_automatic(follower, Mock(), actions=[{**action, "wrist_roll": 25}])
    with pytest.raises(ValueError, match="J1 目标"):
        executor.run_automatic(follower, Mock(), actions=[action, {**action, "shoulder_pan": 150}])
    policy = Mock()

    def move_during_prediction(state: list[float]) -> dict:
        follower.bus.registers["Present_Position"]["wrist_roll"] += 7
        return action

    monkeypatch.setattr(executor.time, "sleep", Mock())
    policy.first_request.side_effect = move_during_prediction
    with pytest.raises(ValueError, match="推理期间"):
        executor.run_automatic(follower, Mock(), policy=policy, seconds=1)
    follower.config.max_relative_target = None
    with pytest.raises(ValueError, match="限步"):
        executor.run_automatic(follower, Mock(), actions=[action])
    follower.bus.sync_write.assert_not_called()
    follower.bus.enable_torque.assert_not_called()


@pytest.mark.parametrize("error", [RuntimeError("过期"), KeyboardInterrupt(), ConnectionError("断开")])
def test_policy_fault_always_releases(
    pair: tuple, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    monkeypatch.setattr(executor.time, "sleep", Mock())
    follower = pair[1]
    bus, log, policy = follower.bus, Mock(), Mock()
    action = interface.action_request([0, 0, 0, 0, 0, 50])
    policy.first_request.return_value = action
    policy.current.side_effect = [action, action, error]
    with pytest.raises(type(error)):
        executor.run_automatic(follower, log, policy=policy, seconds=1)
    assert [c.kwargs["update"] for c in policy.current.call_args_list] == [True, False, True]
    rows = [c.args[1] for c in log.frame.call_args_list]
    assert rows[0]["action_source"] == "rollout"
    assert not rows[-1]["write_ok"] and "action_sent" not in rows[-1]
    assert bus.sync_write.call_count == 3  # 原位保持和两次反馈周期。
    bus.disable_torque.assert_called_once()
    assert not any(bus.registers["Torque_Enable"].values())


def test_automatic_failed_write_keeps_intent_but_never_marks_sent(
    pair: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(executor.time, "sleep", Mock())
    follower = pair[1]
    bus, log = follower.bus, Mock()
    original = bus.sync_write.side_effect

    def write(*args, **kwargs) -> None:
        if bus.sync_write.call_count > 1:
            raise ConnectionError("写入失败")
        original(*args, **kwargs)

    bus.sync_write.side_effect = write
    with pytest.raises(ConnectionError, match="写入失败"):
        executor.run_automatic(follower, log, actions=[interface.action_request([0, 0, 0, 0, 0, 50])])
    trace = log.frame.call_args.args[1]
    assert trace["action"][-1] == 50 and trace["write_attempted"]
    assert not trace["write_ok"] and "action_sent" not in trace
    bus.disable_torque.assert_called_once()


def test_replay_cli_reserves_only_follower_and_closes(
    pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.DualArmLab import rollout

    leader, follower = pair
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "replay")
    monkeypatch.setattr(executor.time, "sleep", Mock())
    action = interface.action_request([0, 0, 0, 0, 0, 50])
    monkeypatch.setattr(rollout, "load_episode", lambda *_: [action])
    so101.main(["replay", "--episode", "0", "--root", "demo", "--execute"])
    leader.bus.connect.assert_not_called()
    follower.bus.connect.assert_called_once()
    follower.bus.disable_torque.assert_called_once()
    follower.bus.disconnect.assert_called_once_with(disable_torque=False)
    (log,) = (cli_dir.parent / "replay").glob("replay_*.jsonl")
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert rows[-1]["frames"] == 2 and rows[-1]["dropped"] == 0
    assert not cli_dir.exists()


@pytest.mark.parametrize("stale", [False, True])
def test_rollout_cli_uses_live_views_only_after_warmup(
    pair: tuple, cli_dir: Path, monkeypatch: pytest.MonkeyPatch, stale: bool
) -> None:
    """Exercise the full CLI with synthetic cameras and motors, including the threaded policy boundary."""
    from scripts.DualArmLab import record_video, rollout

    leader, follower = pair
    engine = Mock()
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "rollout")
    monkeypatch.setattr(executor.time, "sleep", Mock())
    monkeypatch.setattr(rollout.time, "perf_counter_ns", lambda: 2_010_000_000)
    specs = dict.fromkeys(interface.VIEWS, SimpleNamespace(fps=30, width=640, height=480))
    cameras = {
        name: SimpleNamespace(
            frame_lock=Lock(),
            latest_timestamp=1.0 if stale and name == "wrist" else 2.0,
            latest_frame=np.full(interface.IMAGE_SHAPE, i, dtype=np.uint8),
        )
        for i, name in enumerate(interface.VIEWS, start=1)
    }
    monkeypatch.setattr(record_video, "camera_specs", lambda _: specs)
    monkeypatch.setattr(record_video, "open_cameras", lambda _: nullcontext(cameras))
    monkeypatch.setattr(rollout, "load_policy", lambda *_: engine)

    def infer(frame: dict[str, np.ndarray]) -> np.ndarray:
        if not frame["observation.state"].any():
            # Synthetic warm-up output must never be sent to the actuators.
            return np.array([120, 0, 0, 0, 0, 0])
        assert frame["observation.state"].tolist() == [0, 0, 0, 0, 0, 50]
        assert frame["observation.images.top"][0, 0, 0] == 1
        assert frame["observation.images.wrist"][0, 0, 0] == 2
        return np.array([0, 0, 0, 0, 0, 50])

    engine.get_action.side_effect = infer
    args = ["rollout", "--policy", "demo", "--execute", "--seconds", "1"]
    if stale:
        with pytest.raises(SystemExit) as stopped:
            so101.main(args)
        assert stopped.value.code == 1
        follower.bus.enable_torque.assert_not_called()
        follower.bus.sync_write.assert_not_called()
    else:
        so101.main(args)
        follower.bus.disable_torque.assert_called_once()
        assert follower.bus.sync_write.call_count == 61
        assert not any(follower.bus.registers["Torque_Enable"].values())
    leader.bus.connect.assert_not_called()
    follower.bus.disconnect.assert_called_once_with(disable_torque=False)
    engine.start.assert_called_once()
    engine.stop.assert_called_once()
    (log,) = (cli_dir.parent / "rollout").glob("rollout_*.jsonl")
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert rows[-1]["frames"] == (0 if stale else 60)
    assert rows[-1]["dropped"] == 0
    for row in rows:
        if row["event"] == "frame":
            assert row["action_sent"] == [0, 0, 0, 0, 0, 50]
            assert row["policy_state_ns"] == 2_010_000_000
            assert row["top_ns"] == row["wrist_ns"] == 2_000_000_000
