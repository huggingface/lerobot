# 用途  负责串口互斥、姿态预检、跟随和退出卸力。
# 入口  内部模块，so101.py 调用 run_pair()，torque.py 调用保持和卸力接口。
# 帮助  python scripts/DualArmLab/so101.py preflight --help
# 示例  python scripts/DualArmLab/so101.py preflight --watch
# 说明  preflight 只读。teleoperate 检查通过后原位上力，J6 根据接触反馈调整目标。
"""SO-101 双臂只读预检和跟随。只适用于位置模式、角度制、无相机。"""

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
    from .gripper import GripperController
    from .joints import joint_label, joint_values
    from .motion_log import MotionLog
else:
    from gripper import GripperController
    from joints import joint_label, joint_values
    from motion_log import MotionLog

# 粗对齐只用于启动检查，不裁剪目标。
START_DEGREES = 20.0
START_GRIP_POINTS = 20.0
# 只放宽主臂 J6 闭合端读数。其余 J6 端点仍取 1% 行程与 12 刻度中的较小值。
LEADER_GRIP_CLOSE_MARGIN_PERCENT = 2
GRIP_FEEDBACK_MARGIN = 12
# 幻尔配套 LeRobot 纯遥操上限，独立于视频和数据集的帧率。
MAX_FPS = 60
MAX_SAMPLE_AGE_S = 0.2
ALIGN_TIMEOUT_S = 45
# 仅限遥操写入原位目标后出现混合力矩的瞬间。复读期间不重发目标或上力命令。
TORQUE_RECHECKS = 2
TORQUE_RECHECK_INTERVAL_S = 0.010
TORQUE_RECHECK_TIMEOUT_S = 0.050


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


def read_status(bus: SerialMotorsBus, role: str, trace: dict[str, object] | None = None) -> dict[str, int]:
    """先记录整组状态，再检查故障。异常时不等后续采样。"""
    values = _read(bus, "Status")
    if trace is not None:
        trace["status"] = values
        trace["j6_status"] = values["gripper"]
    for name, value in values.items():
        if value != 0:
            raise ValueError(f"{role} {joint_label(name)} 的 Status 为 {value}，预期 0")
    return values


def read_feedback(
    bus: SerialMotorsBus, trace: dict[str, object] | None = None
) -> tuple[dict[str, int], dict[str, int]]:
    """每个寄存器组读一次。保留符号，后一次失败也保留已读到的那一组。"""

    def sample(register: str, field: str, label: str) -> dict[str, int]:
        try:
            values = _read(bus, register)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            raise RuntimeError(f"从臂六轴{label}读取失败，{exc}") from exc
        if trace is not None:
            trace[field] = values
            trace[f"j6_{field}"] = values["gripper"]  # 兼容原有的 J6 分析脚本
        return values

    current = sample("Present_Current", "current_raw", "电流")
    load = sample("Present_Load", "load_raw", "负载")
    return current, load


def _check_mode(bus: SerialMotorsBus, role: str) -> None:
    for name, value in _read(bus, "Operating_Mode").items():
        if value != 0:
            raise ValueError(f"{role} {joint_label(name)} 的 Operating_Mode 为 {value}，预期 0")


def _position_feedback(
    bus: SerialMotorsBus, *, follower: bool, trace: dict[str, object] | None = None
) -> dict[str, int]:
    role = "从臂" if follower else "主臂"
    raw = _read(bus, "Present_Position")
    if trace is not None:
        trace["follower_raw" if follower else "leader_raw"] = raw
    # 先查原始值。LeRobot 对百分比会截断，先归一化会掩盖夹爪越界。
    for name, pos in raw.items():
        c = bus.calibration[name]
        low, high = c.range_min, c.range_max
        if name == "gripper":
            span = high - low
            margin = min(GRIP_FEEDBACK_MARGIN, span // 100)
            low -= margin if follower else span * LEADER_GRIP_CLOSE_MARGIN_PERCENT // 100
            high += margin
        low = max(0, low)
        high = min(bus.resolution(bus.motors[name].model) - 1, high)
        if not low <= pos <= high:
            message = f"{role} {joint_label(name)} 实际位置 {pos} 超出 {low}–{high}"
            if name == "gripper":
                message += f"（含反馈容差，校准范围 {c.range_min}–{c.range_max}）"
            raise ValueError(message)
    return raw


def _positions(
    bus: SerialMotorsBus,
    *,
    follower: bool,
    torque: int,
    trace: dict[str, object] | None = None,
    startup_log: MotionLog | None = None,
) -> dict[str, int]:
    role = "从臂" if follower else "主臂"
    read_status(bus, role, trace if follower else None)
    _check_mode(bus, role)
    states = _read(bus, "Torque_Enable")
    if startup_log is not None:
        startup_log.event("startup_torque", stage="写入前", torque=states)
    for name, value in states.items():
        if value != torque:
            raise ValueError(f"{role} {joint_label(name)} 的 Torque_Enable 为 {value}，预期 {torque}")
    return _position_feedback(bus, follower=follower, trace=trace)


def _units(bus: SerialMotorsBus, raw: dict[str, int]) -> dict[str, float]:
    values = bus._normalize({bus.motors[name].id: pos for name, pos in raw.items()})
    return {name: values[m.id] for name, m in bus.motors.items()}


def _counts_per_unit(bus: SerialMotorsBus, name: str) -> float:
    if name == "gripper":
        cal = bus.calibration[name]
        return (cal.range_max - cal.range_min) / 100
    return (bus.resolution(bus.motors[name].model) - 1) / 360


def _step_counts(bus: SerialMotorsBus, caps: float | dict[str, float] | None) -> dict[str, int]:
    # null 时仅用这些容差检查启动稳定性和初始保持，不参与跟随。
    if caps is None:
        caps = {name: 3.0 if name == "gripper" else 2.0 for name in bus.motors}
    if not isinstance(caps, dict) or caps.keys() != bus.motors.keys():
        raise ValueError("max_relative_target 应为 null 或六轴单步上限字典")
    steps = {}
    for name, cap in caps.items():
        scale = _counts_per_unit(bus, name)
        if type(cap) not in (float, int) or not 0 < cap <= 5.0 or math.floor(cap * scale) < 1:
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
    # LeRobot 将容差内的手柄读数映射到 0% 或 100%，原始刻度仍保留在 leader_raw。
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
        print(f"启动偏差上限  J1–J5 {START_DEGREES:g}°，J6 {START_GRIP_POINTS:g} 个百分点。")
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
    if display:
        print("以上目标仅作换算，未发送给从臂。", flush=True)
    if errors:
        raise ValueError(" / ".join(errors))
    if mismatch:
        raise _PoseMismatchError("待对齐（主减从）  " + "  |  ".join(mismatch))
    return targets


def _limit_step(
    targets: dict[str, int],
    current: dict[str, int],
    previous: dict[str, int],
    steps: dict[str, int],
) -> dict[str, int]:
    # 仅当用户显式配置了六轴限步时调用。
    goals = {}
    for name, target in targets.items():
        if abs(current[name] - previous[name]) > 2 * steps[name]:
            raise ValueError(f"{joint_label(name)} 反馈与上一帧目标差距过大")
        low = max(previous[name], current[name]) - steps[name]
        high = min(previous[name], current[name]) + steps[name]
        goals[name] = min(high, max(low, target))
    return goals


def _fresh(started: float) -> None:
    if time.monotonic() - started > MAX_SAMPLE_AGE_S:
        raise RuntimeError("本次读取耗时过长，已丢弃过期指令")


def _preflight(
    leader: SerialMotorsBus, follower: SerialMotorsBus, *, display: bool, startup_log: MotionLog | None = None
) -> tuple[dict[str, int], dict[str, int]]:
    started = time.monotonic()
    source = _positions(leader, follower=False, torque=0)
    current = _positions(follower, follower=True, torque=0, startup_log=startup_log)
    _fresh(started)
    targets = _targets(leader, follower, source, current, startup=True, display=display)
    _fresh(started)
    return current, targets


def _wait_for_alignment(leader: SerialMotorsBus, follower: SerialMotorsBus, steps: dict[str, int]) -> None:
    print(
        f"自动跟随。请支撑好从臂，手离开从臂和夹口，只调整主臂。J1–J5 差 ≤{START_DEGREES:g}°，"
        f"J6 差 ≤{START_GRIP_POINTS:g} 个百分点。检查通过后原位上力并立即跟随，"
        "起始偏差可能导致从臂快速运动。Ctrl+C 取消。",
        flush=True,
    )
    deadline = time.monotonic() + ALIGN_TIMEOUT_S
    previous: tuple[dict[str, int], dict[str, int]] | None = None
    last_sample = last_report = -math.inf
    while time.monotonic() < deadline:
        try:
            sample = _preflight(leader, follower, display=False)
        except _PoseMismatchError as exc:
            now = time.monotonic()
            if previous is not None or now - last_report >= 2:
                print(exc, flush=True)
                last_report = now
            previous = None
        else:
            now = time.monotonic()
            if now >= deadline:
                break
            # 只比较相邻两次有效采样，确认从臂和主臂换算目标均稳定后立即接管。
            if (
                previous is not None
                and now - last_sample <= 0.5
                and all(
                    abs(cur[n] - prev[n]) <= steps[n]
                    for cur, prev in zip(sample, previous, strict=True)
                    for n in steps
                )
            ):
                return
            previous = sample
            last_sample = now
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
    # 初始保持和每帧最终目标都需要通过校准范围检查，不使用反馈容差。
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


def _hold_torque(
    follower: SerialMotorsBus,
    hold: dict[str, int],
    steps: dict[str, int],
    *,
    teleop: bool,
    log: MotionLog | None,
) -> int:
    """只在刚写入保持目标时容许短暂的混合读数。返回经再次核实的全 0 或全 1。"""
    deadline: float | None = None
    attempt = 0
    while True:
        if _read(follower, "Goal_Position") != hold:
            raise RuntimeError("从臂初始保持目标回读不一致")
        states = torque_state(follower)
        torque = next(iter(states.values())) if len(set(states.values())) == 1 else None
        if torque is None and deadline is None:
            deadline = time.monotonic() + TORQUE_RECHECK_TIMEOUT_S
        if log is not None:
            stage = f"复读 {attempt}" if attempt else "写入后"
            log.event("startup_torque", stage=stage, torque=states)
        if torque is None:
            if not teleop:
                raise RuntimeError(f"写入保持目标后从臂仅部分关节上力，{joint_values(states)}")
            # 混合时只放宽本次力矩一致性检查。故障、模式或姿态异常必须立即退出。
            read_status(follower, "从臂")
            _check_mode(follower, "从臂")
            ready = _position_feedback(follower, follower=True)
        else:
            ready = _positions(follower, follower=True, torque=torque)
        for name, pos in ready.items():
            if abs(pos - hold[name]) > steps[name]:
                raise RuntimeError(
                    f"从臂在准备期间发生移动，{joint_label(name)} 目标 {hold[name]}，实测 {pos}"
                )
        if deadline is not None and time.monotonic() >= deadline:
            break
        if torque is not None:
            return torque
        if attempt >= TORQUE_RECHECKS:
            off = "、".join(joint_label(name) for name, value in states.items() if not value)
            raise RuntimeError(f"从臂复读 {attempt} 次后仍仅部分关节上力，卸力前未上力的关节为 {off}")
        if deadline is None or time.monotonic() + TORQUE_RECHECK_INTERVAL_S >= deadline:
            break
        attempt += 1
        time.sleep(TORQUE_RECHECK_INTERVAL_S)
        if time.monotonic() >= deadline:
            break
    raise RuntimeError(f"从臂启动力矩复核超时，末次读数 {joint_values(states)}")


@contextmanager
def _holding(
    follower: SerialMotorsBus,
    current: dict[str, int],
    steps: dict[str, int],
    *,
    teleop: bool = False,
    log: MotionLog | None = None,
) -> Iterator[dict[str, int]]:
    # 写入目标本身就可能使舵机上力。首次写入、回读和跟随都必须在清理范围内。
    hold = current.copy()
    grip = follower.calibration["gripper"]
    hold["gripper"] = min(grip.range_max, max(grip.range_min, current["gripper"]))
    if abs(current["gripper"] - hold["gripper"]) > steps["gripper"]:
        raise RuntimeError("J6 离校准范围超过单步上限，未启动力矩")

    with ExitStack() as cleanup:
        for sig in (signal.SIGHUP, signal.SIGTERM):
            cleanup.callback(signal.signal, sig, signal.signal(sig, _interrupt))
        try:
            _write_goals(follower, hold)
            torque = _hold_torque(follower, hold, steps, teleop=teleop, log=log)
            if torque == 0:
                follower.enable_torque()
            final = torque_state(follower)
            if log is not None:
                log.event("startup_torque", stage="最终核对", torque=final)
            if not all(final.values()):
                raise RuntimeError(f"未能确认从臂全部关节已上力，{joint_values(final)}")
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
    leader: SerialMotorsBus,
    follower: SerialMotorsBus,
    steps: dict[str, int],
    fps: int,
    log: MotionLog | None,
    *,
    clip: bool,
) -> None:
    current, _ = _preflight(leader, follower, display=False, startup_log=log)
    grip = follower.calibration["gripper"]
    controller = GripperController(grip.range_min, grip.range_max)
    with _holding(follower, current, steps, teleop=True, log=log) as previous:
        first = True
        if log is not None:
            log.event("following", hold_raw=previous)
        print("从臂已原位上力，开始跟随。Ctrl+C 停止并卸力。", flush=True)
        while True:
            start = time.monotonic()
            trace: dict[str, object] = {"write_ok": False, "phase": "following"}
            try:
                source = _positions(leader, follower=False, torque=0, trace=trace)
                current = _positions(follower, follower=True, torque=1, trace=trace)
                feedback_start = time.monotonic()
                try:
                    currents, loads = read_feedback(follower, trace)
                finally:
                    finished = time.monotonic()
                    trace["feedback_read_ms"] = round((finished - feedback_start) * 1000, 3)
                    trace["read_ms"] = round((finished - start) * 1000, 3)
                targets = _targets(leader, follower, source, current, startup=first, trace=trace)
                # target_raw 保留原始意图。只替换 J6，仍经可选限步和最终校准范围检查。
                adjusted = targets.copy()
                adjusted["gripper"] = controller.command(
                    request=targets["gripper"],
                    previous=previous["gripper"],
                    position=current["gripper"],
                    current=currents["gripper"],
                    load=loads["gripper"],
                )
                trace.update(
                    j6_state=controller.state,
                    j6_contact_raw=controller.contact_raw,
                    j6_relief_raw=controller.relief_raw,
                )
                goals = _limit_step(adjusted, current, previous, steps) if clip else adjusted
                trace["command_raw"] = goals
                if log is not None:
                    trace["command"] = _units(follower, goals)
                trace["limited"] = [joint_label(n) for n in goals if goals[n] != adjusted[n]]
                write_start = time.monotonic() if log is not None else None
                _fresh(start)
                trace["write_attempted"] = True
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
        raise ValueError("遥操作需要两条臂都设置 use_degrees: true")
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
        caps = follower.config.max_relative_target
        steps = _step_counts(follow, caps)
        if move:
            rate = min(fps, MAX_FPS)
            clip = caps is not None
            mode = "按配置启用逐帧限步" if clip else "J1–J5 直接跟随，不限步"
            print(f"纯遥操上限 {rate} Hz，{mode}。J6 接触后按电流减小闭合量，松开手柄释放。", flush=True)
            if log is not None:
                log.event(
                    "alignment",
                    fps_cap=rate,
                    step_raw=steps if clip else None,
                    tracking_tolerance_raw={name: 2 * step for name, step in steps.items()} if clip else None,
                    stall_timeout_s=None,
                )
            _wait_for_alignment(lead, follow, steps)
            _follow(lead, follow, steps, rate, log, clip=clip)
            return
        if watch:
            _watch(lead, follow)
        else:
            _preflight(lead, follow, display=True)
        print("当前姿态预检通过。未写入舵机，未启动力矩。")
