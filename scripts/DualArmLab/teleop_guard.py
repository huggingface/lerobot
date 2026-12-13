"""SO-101 双臂只读预检和受限跟随。只适用于位置模式、角度制、无相机。"""

import fcntl
import math
import os
import signal
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING

from lerobot.motors import MotorNormMode, SerialMotorsBus
from lerobot.robots.so_follower import SO101Follower
from lerobot.teleoperators.so_leader import SO101Leader

if TYPE_CHECKING or __package__:
    from .joints import joint_label, joint_values
    from .motion_log import MotionLog
else:
    from joints import joint_label, joint_values
    from motion_log import MotionLog

START_DEGREES = 5.0
START_GRIP_POINTS = 5.0
# 本机从臂夹爪曾读到下限外 1 和上限外 11 个刻度。仅容忍反馈偏差，目标仍用原校准范围。
GRIP_FEEDBACK_MARGIN = 12
# 这套从臂的腕俯仰上端仅实测至约 +97°，初次试用留出余量。
WRIST_FLEX_MAX_DEG = 90.0
MAX_FPS = 15
MAX_SAMPLE_AGE_S = 0.2
ALIGN_SECONDS = 3
ALIGN_TIMEOUT_S = 45


class _PoseMismatchError(ValueError):
    """Only a start-pose difference may be retried during a read-only alignment check."""


@contextmanager
def reserve_port(port: Path) -> Iterator[None]:
    """Reserve a Linux serial device before checking for external users with fuser."""
    if not port.is_char_device():
        raise ValueError(f"设备未接入，请检查 {port}")
    device = port.resolve()
    busy = f"{device.name} 被占用或无法确认空闲。请在原控制程序中停止并卸力。"
    # 在 fuser 检查和真正打开串口之间也互斥。进程退出时内核自动释放文件锁。
    lock = Path(tempfile.gettempdir()) / f"dualarmlab-{os.getuid()}-{device.name}.lock"
    fd = os.open(lock, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(busy) from exc
        result = subprocess.run(["fuser", str(device)], capture_output=True, timeout=3)
        if result.returncode != 1 or result.stderr:
            raise ValueError(busy)
        yield
    finally:
        os.close(fd)


def _check_calibration(bus: SerialMotorsBus, role: str) -> None:
    if len(bus.motors) != 6 or bus.motors.keys() != bus.calibration.keys():
        raise ValueError(f"{role} 校准文件必须包含全部六个关节")
    for name, motor in bus.motors.items():
        cal = bus.calibration[name]
        mode = MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.DEGREES
        if motor.norm_mode != mode or cal.id != motor.id or cal.drive_mode != 0:
            raise ValueError(f"{role} {joint_label(name)} 单位、编号或方向不符")
        if not 0 <= cal.range_min < cal.range_max < bus.resolution(motor.model):
            raise ValueError(f"{role} {joint_label(name)} 校准范围异常 {cal.range_min}–{cal.range_max}")
    if not bus.is_calibrated:
        raise ValueError(f"{role} 舵机与本地校准不一致")


def _read(bus: SerialMotorsBus, key: str) -> dict[str, int]:
    values = bus.sync_read(key, normalize=False, num_retry=1)
    if values.keys() != bus.motors.keys() or any(type(v) is not int for v in values.values()):
        raise ValueError(f"{key} 返回不完整或类型异常 {joint_values(values)}")
    return {name: int(value) for name, value in values.items()}


def _positions(
    bus: SerialMotorsBus, *, follower: bool, torque: int, trace: dict[str, object] | None = None
) -> dict[str, int]:
    role = "从臂" if follower else "主臂"
    for key, expected in (("Status", 0), ("Operating_Mode", 0), ("Torque_Enable", torque)):
        for name, value in _read(bus, key).items():
            if value != expected:
                raise ValueError(f"{role} {joint_label(name)} 的 {key} 为 {value}，预期 {expected}")
    raw = _read(bus, "Present_Position")
    if trace is not None:
        trace["follower_raw" if follower else "leader_raw"] = raw
    # 先查原始值。LeRobot 对百分比会截断，先归一化会掩盖夹爪越界。
    for name, pos in raw.items():
        c = bus.calibration[name]
        margin = 0
        if follower and name == "gripper":
            margin = min(GRIP_FEEDBACK_MARGIN, (c.range_max - c.range_min) // 100)
        if not (
            0 <= pos < bus.resolution(bus.motors[name].model)
            and c.range_min - margin <= pos <= c.range_max + margin
        ):
            raise ValueError(f"{role} {joint_label(name)} 实际位置 {pos} 超出 {c.range_min}–{c.range_max}")
    return raw


def _units(bus: SerialMotorsBus, raw: dict[str, int]) -> dict[str, float]:
    values = bus._normalize({bus.motors[name].id: pos for name, pos in raw.items()})
    return {name: values[m.id] for name, m in bus.motors.items()}


def _step_counts(bus: SerialMotorsBus, caps: float | dict[str, float] | None) -> dict[str, int]:
    if not isinstance(caps, dict) or caps.keys() != bus.motors.keys():
        raise ValueError("robot.max_relative_target 必须逐项指定六个关节的单步上限")
    steps = {}
    for name, cap in caps.items():
        cal = bus.calibration[name]
        if name == "gripper":
            scale = (cal.range_max - cal.range_min) / 100
        else:
            scale = (bus.resolution(bus.motors[name].model) - 1) / 360
        max_cap = START_GRIP_POINTS if name == "gripper" else START_DEGREES
        if not math.isfinite(cap) or not 0 < cap <= max_cap or math.floor(cap * scale) < 1:
            raise ValueError(f"{joint_label(name)} 单步上限无效 {cap}")
        # 向下取整，防止取整后实际发出的增量超出设置。
        steps[name] = math.floor(cap * scale)
    return steps


def _targets(
    leader: SerialMotorsBus,
    follower: SerialMotorsBus,
    source: dict[str, int],
    current: dict[str, int],
    *,
    startup: bool,
    display: bool = False,
    trace: dict[str, object] | None = None,
) -> dict[str, int]:
    desired = _units(leader, source)
    actual = _units(follower, current)
    grip = follower.calibration["gripper"]
    pos = current["gripper"]
    if not grip.range_min <= pos <= grip.range_max:
        # 保留真实偏差参与启动检查，避免百分比截断掩盖额外行程。
        actual["gripper"] = (pos - grip.range_min) * 100 / (grip.range_max - grip.range_min)
        if display:
            print(f"从臂 J6 反馈 {pos} 在端点容差内，指令仍限制在 {grip.range_min}–{grip.range_max}。")
    converted = follower._unnormalize({m.id: desired[n] for n, m in follower.motors.items()})
    targets = {n: converted[m.id] for n, m in follower.motors.items()}
    if trace is not None:
        trace.update(leader=desired, follower=actual, target_raw=targets)
    errors = []
    mismatch = []
    if display:
        print(
            f"启动偏差上限  J1–J5 {START_DEGREES:g}°，J6 {START_GRIP_POINTS:g} 个百分点。J4 临时上限 +{WRIST_FLEX_MAX_DEG:g}°。"
        )
        print("轴      主臂     从臂     主减从    目标 / 从臂校准范围   J1–J5 (°)  J6 (%)")
    for name, target in targets.items():
        cal = follower.calibration[name]
        diff = desired[name] - actual[name]
        tolerance = START_GRIP_POINTS if name == "gripper" else START_DEGREES
        if display:
            print(
                f"{joint_label(name):4}{desired[name]:7.2f} {actual[name]:8.2f} {diff:+9.2f}   "
                f"{target:4} / {cal.range_min}–{cal.range_max}"
            )
        if startup and abs(diff) > tolerance:
            mismatch.append(f"{joint_label(name)} {diff:+.2f}{' 个百分点' if name == 'gripper' else '°'}")
        if name == "wrist_roll" and abs(diff) > 180:
            errors.append(f"{joint_label(name)} 跨越单圈边界或差值超过半圈")
        if not cal.range_min <= target <= cal.range_max:
            errors.append(f"{joint_label(name)} 目标 {target} 超出 {cal.range_min}–{cal.range_max}")
        if name == "wrist_flex" and max(desired[name], actual[name]) > WRIST_FLEX_MAX_DEG:
            errors.append(
                f"{joint_label(name)} 超过临时上限 +{WRIST_FLEX_MAX_DEG:g}°"
                f"（主臂 {desired[name]:+.2f}°，从臂 {actual[name]:+.2f}°）"
            )
    if display:
        print("以上目标仅作换算，未发送给从臂。", flush=True)
    if errors:
        raise ValueError(" / ".join(errors))
    if mismatch:
        raise _PoseMismatchError("待对齐（主减从）  " + "  |  ".join(mismatch))
    return targets


def _limit_step(
    targets: dict[str, int], current: dict[str, int], previous: dict[str, int], steps: dict[str, int]
) -> dict[str, int]:
    # 同时约束目标相对实测位置和上一条指令的变化，避免舵机跟不上时指令持续累积。
    goals = {}
    for name, target in targets.items():
        low = max(previous[name], current[name]) - steps[name]
        high = min(previous[name], current[name]) + steps[name]
        if low > high:
            raise ValueError(f"{joint_label(name)} 反馈与上一帧目标差距过大")
        goals[name] = min(high, max(low, target))
    return goals


def _fresh(started: float) -> None:
    if time.monotonic() - started > MAX_SAMPLE_AGE_S:
        raise RuntimeError("本次读取耗时过长，已丢弃过期指令")


def _preflight(leader: SerialMotorsBus, follower: SerialMotorsBus, *, display: bool) -> dict[str, int]:
    started = time.monotonic()
    source = _positions(leader, follower=False, torque=0)
    current = _positions(follower, follower=True, torque=0)
    _fresh(started)
    _targets(leader, follower, source, current, startup=True, display=display)
    _fresh(started)
    return current


def _wait_for_alignment(leader: SerialMotorsBus, follower: SerialMotorsBus, steps: dict[str, int]) -> None:
    print(
        f"自动跟随。请支撑好从臂，手离开从臂和夹口，只调整主臂。J1–J5 差 ≤{START_DEGREES:g}°，"
        f"J6 差 ≤{START_GRIP_POINTS:g} 个百分点。对齐并保持 {ALIGN_SECONDS} 秒后自动启动，Ctrl+C 取消。",
        flush=True,
    )
    deadline = time.monotonic() + ALIGN_TIMEOUT_S
    aligned_since: float | None = None
    anchor: dict[str, int] = {}
    last_sample = last_report = -math.inf
    remaining = 0
    while time.monotonic() < deadline:
        try:
            current = _preflight(leader, follower, display=False)
        except _PoseMismatchError as exc:
            now = time.monotonic()
            if aligned_since is not None or now - last_report >= 2:
                print(exc, flush=True)
                last_report = now
            aligned_since = None
        else:
            now = time.monotonic()
            if now >= deadline:
                break
            # 从臂仍在被移动或程序曾暂停时，重新倒计时。
            if (
                aligned_since is None
                or now - last_sample > 0.5
                or any(abs(current[n] - anchor[n]) > steps[n] for n in current)
            ):
                anchor = current
                aligned_since = now
                remaining = 0
            last_sample = now
            seconds = math.ceil(ALIGN_SECONDS - (now - aligned_since))
            if seconds <= 0:
                return
            if seconds != remaining:
                print(f"已对齐，{seconds} 秒后自动启动力矩。Ctrl+C 取消。", flush=True)
                remaining = seconds
        time.sleep(0.1)
    raise RuntimeError("对齐等待超时，未发送目标，未启动力矩")


def _watch(leader: SerialMotorsBus, follower: SerialMotorsBus) -> None:
    print(
        f"只读观察，最多 45 秒。J1–J5 偏差 ≤{START_DEGREES:g}°，J6 偏差 ≤{START_GRIP_POINTS:g} 个百分点。"
        "连续 3 次通过即结束姿态检查，按 Ctrl+C 取消。",
        flush=True,
    )
    deadline = time.monotonic() + 45
    matches = 0
    last = ""
    while time.monotonic() < deadline:
        try:
            _preflight(leader, follower, display=matches == 2)
        except _PoseMismatchError as exc:
            matches = 0
            message = str(exc)
        else:
            matches += 1
            message = f"姿态匹配 {matches}/3"
        if message != last:
            print(message, flush=True)
            last = message
        if matches == 3:
            return
        time.sleep(0.4)
    raise RuntimeError("观察结束，未连续通过三次。未启动力矩。")


def _write_goals(follower: SerialMotorsBus, goals: dict[str, int]) -> None:
    # 最后一道检查覆盖初始保持目标和每次限步后的目标，不使用反馈容差。
    for name, target in goals.items():
        cal = follower.calibration[name]
        if not cal.range_min <= target <= cal.range_max:
            raise ValueError(f"从臂 {joint_label(name)} 指令 {target} 越界，已停止发送")
    follower.sync_write("Goal_Position", goals, normalize=False)


def torque_state(bus: SerialMotorsBus) -> dict[str, int]:
    """Read every joint; never infer torque state from a successful write."""
    values = _read(bus, "Torque_Enable")
    if not values or not set(values.values()) <= {0, 1}:
        raise RuntimeError(f"力矩读数异常 {joint_values(values)}")
    return values


def release_torque(bus: SerialMotorsBus) -> None:
    """Try all joints even after a communication error and verify the result twice."""
    # 收到第二个中断也先完成卸力和核对。仅适用于本项目的 Linux 主机。
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM, signal.SIGHUP})
    try:
        for attempt in range(2):
            try:
                if attempt == 0:
                    bus.disable_torque(num_retry=2)
                else:
                    bus.sync_write(
                        "Torque_Enable", dict.fromkeys(bus.motors, 0), normalize=False, num_retry=2
                    )
                for _ in range(2):
                    if any(torque_state(bus).values()):
                        raise RuntimeError("仍有舵机保持力矩")
            except Exception as exc:
                if attempt:
                    raise RuntimeError("无法确认从臂已卸力！请远离运动范围，按仍有力矩处理。") from exc
            else:
                return
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)


def _interrupt(signum: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt


@contextmanager
def _holding(
    follower: SerialMotorsBus, current: dict[str, int], steps: dict[str, int]
) -> Iterator[dict[str, int]]:
    # 写入目标本身就可能使舵机上力。首次写入、回读和跟随都必须在清理范围内。
    hold = current.copy()
    grip = follower.calibration["gripper"]
    hold["gripper"] = min(grip.range_max, max(grip.range_min, current["gripper"]))
    if abs(current["gripper"] - hold["gripper"]) > steps["gripper"]:
        raise RuntimeError("J6 离校准范围超过单步上限，未启动力矩")
    if _units(follower, current)["wrist_flex"] > WRIST_FLEX_MAX_DEG:
        raise ValueError("从臂 J4 超过临时上限")

    with ExitStack() as cleanup:
        for sig in (signal.SIGHUP, signal.SIGTERM):
            cleanup.callback(signal.signal, sig, signal.signal(sig, _interrupt))
        try:
            _write_goals(follower, hold)
            if _read(follower, "Goal_Position") != hold:
                raise RuntimeError("从臂初始保持目标回读不一致")
            enabled = set(torque_state(follower).values())
            if len(enabled) != 1:
                raise RuntimeError("写入保持目标后从臂仅部分关节上力")
            torque = enabled.pop()
            ready = _positions(follower, follower=True, torque=torque)
            if any(abs(ready[n] - hold[n]) > steps[n] for n in hold):
                raise RuntimeError("从臂在准备期间发生移动")
            if torque == 0:
                follower.enable_torque()
            if not all(torque_state(follower).values()):
                raise RuntimeError("未能确认从臂全部关节已上力")
            yield hold
        finally:
            release_torque(follower)
            print("已核对从臂的六个关节均已卸力。", flush=True)


@contextmanager
def hold_current(follower: SerialMotorsBus, caps: float | dict[str, float] | None) -> Iterator[None]:
    """Hold a supported, stationary follower until the caller exits the context."""
    _check_calibration(follower, "从臂")
    steps = _step_counts(follower, caps)
    first = _positions(follower, follower=True, torque=0)
    time.sleep(0.2)
    started = time.monotonic()
    current = _positions(follower, follower=True, torque=0)
    _fresh(started)
    if any(abs(current[n] - first[n]) > 5 for n in current):
        raise ValueError("从臂还在移动，未锁定。请支撑稳后重试。")
    with _holding(follower, current, steps):
        yield


def _follow(
    leader: SerialMotorsBus, follower: SerialMotorsBus, steps: dict[str, int], fps: int, log: MotionLog | None
) -> None:
    current = _preflight(leader, follower, display=False)
    with _holding(follower, current, steps) as previous:
        if log is not None:
            log.event("following", hold_raw=previous)
        print("从臂已上力，开始跟随。按 Ctrl+C 停止并卸力。", flush=True)
        first = True
        while True:
            start = time.monotonic()
            trace: dict[str, object] = {"write_ok": False}
            try:
                source = _positions(leader, follower=False, torque=0, trace=trace)
                current = _positions(follower, follower=True, torque=1, trace=trace)
                if log is not None:
                    trace["read_ms"] = round((time.monotonic() - start) * 1000, 3)
                targets = _targets(leader, follower, source, current, startup=first, trace=trace)
                goals = _limit_step(targets, current, previous, steps)
                trace["command_raw"] = goals
                trace["limited"] = [joint_label(n) for n in goals if goals[n] != targets[n]]
                write_start = time.monotonic() if log is not None else None
                _fresh(start)
                _write_goals(follower, goals)
                trace["write_ok"] = True
                if write_start is not None:
                    trace["write_ms"] = round((time.monotonic() - write_start) * 1000, 3)
            finally:
                if log is not None:
                    log.frame(start, trace)
            previous = goals
            first = False
            time.sleep(max(0.0, 1 / fps - (time.monotonic() - start)))


def run_pair(
    leader: SO101Leader,
    follower: SO101Follower,
    fps: int,
    *,
    move: bool,
    watch: bool = False,
    log: MotionLog | None = None,
) -> None:
    """共用同一套预检逻辑。只读模式不配置电机，不切换力矩，也不打开摄像头。"""
    if not leader.config.use_degrees or not follower.config.use_degrees:
        raise ValueError("受限遥操作需要两条臂都设置 use_degrees: true")
    if fps <= 0 or not math.isfinite(fps):
        raise ValueError("控制频率必须为正数")
    if watch and move:
        raise ValueError("连续观察仅可用于只读预检")
    lead, follow = leader.bus, follower.bus
    with ExitStack() as ports:
        for bus in (lead, follow):
            # 只打开总线。整臂 connect() 会重配电机并可能在预检前开启力矩。
            ports.callback(bus.disconnect, disable_torque=False)
            bus.connect()
        # 本地文件与舵机的校准比对每次连接只需一次，位置、模式和力矩仍实时检查。
        _check_calibration(lead, "主臂")
        _check_calibration(follow, "从臂")
        steps = _step_counts(follow, follower.config.max_relative_target)
        if move:
            if log is not None:
                log.event(
                    "alignment", fps_cap=min(fps, MAX_FPS), step_raw=steps, j4_max_deg=WRIST_FLEX_MAX_DEG
                )
            _wait_for_alignment(lead, follow, steps)
            _follow(lead, follow, steps, min(fps, MAX_FPS), log)
            return
        if watch:
            _watch(lead, follow)
        else:
            _preflight(lead, follow, display=True)
        print("当前姿态预检通过。未写入舵机，未启动力矩。")
