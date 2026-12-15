# 用途  从臂位置与反馈读取、J6 接触调节、限步、指令下发和诊断记录。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 入口  内部模块。teleoperate、replay --execute 和 rollout --execute 共用，不能单独启动。
# 帮助  python scripts/DualArmLab/so101.py preflight --help
# 示例  python scripts/DualArmLab/so101.py preflight
# 说明  示例为只读预检。执行模式由入口独占串口，在原位保持和退出卸力之间调用本模块。
"""SO-101 统一执行器。每次上力只创建一次，动作来源不直接接触串口写入。"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Iterator

    from lerobot.motors import SerialMotorsBus
    from lerobot.robots.so_follower import SO101Follower

    from .rollout import PolicyRequests

if TYPE_CHECKING or __package__:
    from . import teleop_guard as guard
    from .gripper import GripperController
    from .interface import FPS
    from .joints import JOINTS, joint_label
    from .motion_log import MotionLog
else:
    import teleop_guard as guard
    from gripper import GripperController
    from interface import FPS
    from joints import JOINTS, joint_label
    from motion_log import MotionLog


@dataclass(frozen=True)
class Observation:
    """同一次写入前读到的从臂反馈。状态以度和开度百分点表示，原始反馈供 J6 使用。"""

    state: list[float]
    positions: dict[str, int]
    currents: dict[str, int]
    loads: dict[str, int]


def _vector(values: dict[str, float]) -> list[float]:
    return [values[name] for name in JOINTS]


class Executor:
    def __init__(
        self,
        bus: SerialMotorsBus,
        hold: dict[str, int],
        steps: dict[str, int] | None,
        source: Literal["teleoperate", "replay", "rollout"],
        log: MotionLog | None,
    ) -> None:
        if source != "teleoperate" and not steps:
            raise ValueError("回放和自主执行必须提供六轴限步")
        self.bus = bus
        self.previous = hold
        self.steps = steps
        self.source = source
        self.log = log
        self.first = True
        grip = bus.calibration["gripper"]
        self.controller = GripperController(grip.range_min, grip.range_max)

    @contextmanager
    def cycle(self, start: float) -> Iterator[dict[str, object]]:
        """包括读失败和写失败的周期也落入同一份诊断日志。"""
        trace: dict[str, object] = {"write_ok": False, "phase": "following", "action_source": self.source}
        try:
            yield trace
        finally:
            if self.log is not None:
                self.log.frame(start, trace)

    def get_observation(self, start: float, trace: dict[str, object]) -> Observation:
        current = guard._positions(self.bus, follower=True, torque=1, trace=trace)
        trace["t_state_ns"] = time.perf_counter_ns()
        feedback_start = time.monotonic()
        try:
            currents, loads = guard.read_feedback(self.bus, trace)
        finally:
            finished = time.monotonic()
            trace["feedback_read_ms"] = round((finished - feedback_start) * 1000, 3)
            trace["read_ms"] = round((finished - start) * 1000, 3)
        state = _vector(guard._units(self.bus, current))
        trace.update(state=state, t_obs_ns=time.perf_counter_ns())
        return Observation(state, current, currents, loads)

    def send_action(
        self, desired: dict[str, float], obs: Observation, start: float, trace: dict[str, object]
    ) -> None:
        """反馈、J6 调节、限步、校准边界与写入集中在同一线程完成。"""
        current, previous = obs.positions, self.previous
        trace["t_request_ns"] = time.perf_counter_ns()
        targets = guard.convert_action(self.bus, desired, current, startup=self.first, trace=trace)
        # action 是从臂刻度对应的原始意图。与夹持调节后的 command 及写入结果分开。
        trace["action"] = _vector(guard._units(self.bus, targets))
        adjusted = targets.copy()
        adjusted["gripper"] = self.controller.command(
            request=targets["gripper"],
            previous=previous["gripper"],
            position=current["gripper"],
            current=obs.currents["gripper"],
            load=obs.loads["gripper"],
        )
        trace.update(
            j6_state=self.controller.state,
            j6_contact_raw=self.controller.contact_raw,
            j6_relief_raw=self.controller.relief_raw,
        )
        goals = guard._limit_step(adjusted, current, previous, self.steps) if self.steps else adjusted
        command = guard._units(self.bus, goals)
        trace.update(
            command_raw=goals,
            command=command,
            limited=[joint_label(n) for n in goals if goals[n] != adjusted[n]],
        )
        write_start = time.monotonic()
        guard._fresh(start)
        trace.update(write_attempted=True, t_write_ns=time.perf_counter_ns())
        guard._write_goals(self.bus, goals)
        trace.update(
            write_ok=True,
            write_ms=round((time.monotonic() - write_start) * 1000, 3),
            action_sent=_vector(command),
        )
        self.previous = goals
        self.first = False


def run_automatic(
    follower: SO101Follower,
    log: MotionLog,
    *,
    actions: list[dict[str, float]] | None = None,
    policy: PolicyRequests | None = None,
    seconds: int | None = None,
) -> None:
    """只允许一个动作来源。真机按 60 Hz 上限读反馈，每两轮更新一次 30 Hz 请求。"""
    bus = follower.bus
    caps = follower.config.max_relative_target
    if caps is None or not follower.config.use_degrees:
        raise ValueError("回放和自主执行需要从臂角度制与六轴限步")
    if (actions is None) == (policy is None):
        raise ValueError("必须只选择一个动作来源")
    guard._check_calibration(bus, "从臂")
    steps = guard._step_counts(bus, caps)
    initial = guard._positions(bus, follower=True, torque=0)
    sequence = actions or []
    if actions is not None:
        if not sequence:
            raise ValueError("不能回放空示教")
        # 包括末帧在内，所有目标先经过从臂校准范围及 J5 跨界检查。
        last = initial
        for i, action in enumerate(sequence):
            try:
                last = guard.convert_action(bus, action, last, startup=i == 0)
            except ValueError as exc:
                raise ValueError(f"第 {i} 帧预检失败，{exc}") from exc
        count = len(sequence)
    elif type(seconds) is int and seconds > 0:
        count = seconds * FPS
    else:
        raise ValueError("自主执行需要正整数时长")
    time.sleep(0.2)
    start = time.monotonic()
    current = guard._positions(bus, follower=True, torque=0, startup_log=log)
    if any(abs(current[n] - initial[n]) > 5 for n in current):
        raise ValueError("从臂还在移动，未启动力矩")
    if policy is None:
        request = sequence[0]
    else:
        request = policy.first_request(_vector(guard._units(bus, current)))
        # 首次推理期间若关节已移动，不能按旧姿态原位上力。
        checked = guard._positions(bus, follower=True, torque=0)
        if any(abs(checked[n] - current[n]) > 5 for n in current):
            raise ValueError("首次推理期间从臂发生移动，未启动力矩")
        current = checked
    guard.convert_action(bus, request, current, startup=True)
    guard._fresh(start)

    source: Literal["rollout", "replay"] = "rollout" if policy is not None else "replay"
    ticks_per_action = guard.MAX_FPS // FPS
    log.event("alignment", fps_cap=guard.MAX_FPS, action_fps=FPS, step_raw=steps, planned_steps=count)
    with guard._holding(bus, current, steps, log=log) as hold:
        arm = Executor(bus, hold, steps, source, log)
        log.event("following", hold_raw=hold)
        print(f"开始 {source}。Ctrl+C 停止并卸力。", flush=True)
        previous = time.monotonic()
        deadline = previous + count / FPS if policy is not None else None
        for tick in range(count * ticks_per_action):
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                break
            guard._fresh(previous)
            previous = now
            with arm.cycle(now) as trace:
                obs = arm.get_observation(now, trace)
                index = tick // ticks_per_action
                trace["action_index"] = index
                if policy is not None:
                    request = policy.current(obs.state, trace, update=tick % ticks_per_action == 0)
                else:
                    request = sequence[index]
                if deadline is not None and time.monotonic() >= deadline:
                    break
                arm.send_action(request, obs, now, trace)
            # 延迟时绝不补发一串过期动作。
            time.sleep(max(0.0, 1 / guard.MAX_FPS - (time.monotonic() - now)))
