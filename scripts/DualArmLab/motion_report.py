# 用途  用一份原始运动日志生成中文遥操摘要与逐帧运动明细，不访问硬件。
# 入口  motion_log.py 在退出遥操作、释放串口后调用 write_reports()。
# 帮助  python scripts/DualArmLab/so101.py teleoperate --help
# 示例  ls -lt ~/dualarmlab-logs/teleop/
"""Stream one completed JSONL session into two local, human-readable reports."""

import csv
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Row = dict[str, Any]
_AXES = ("J1", "J2", "J3", "J4", "J5", "J6")
_WINDOW_MS = 2000


def _axis_columns(axis: str) -> tuple[str, ...]:
    position = ("主臂（度）", "下发目标（度）", "从臂（度）")
    if axis == "J6":
        position = ("手柄请求（%）", "下发目标（%）", "从臂实测（%）")
    labels = (*position, "上帧目标减实测（刻度）", "电流原值", "负载原值", "状态码")
    return tuple(f"{axis} {label}" for label in labels)


_HEADER = (
    "帧号",
    "本地时间",
    "发送结果",
    "周期（毫秒）",
    "读取耗时（毫秒）",
    "电流与负载采样耗时（毫秒）",
    "写入耗时（毫秒）",
    "限步关节",
    *(label for axis in _AXES for label in _axis_columns(axis)),
    "J6 下发刻度",
    "J6 实测刻度",
    "J6 原请求刻度",
    "J6 夹持状态",
    "J6 接触刻度",
    "J6 电流调节量（刻度）",
)


def report_paths(raw: Path) -> tuple[Path, Path]:
    stamp = raw.stem.removeprefix("teleop_")
    return raw.with_name(f"遥操摘要_{stamp}.txt"), raw.with_name(f"运动明细_{stamp}.csv")


def _result(row: Row) -> str:
    if row["write_ok"]:
        return "已发送"
    return "写入未确认" if row.get("write_attempted") else "未发送"


def _prepare_frame(row: Row, prev: Row | None, following: Row) -> None:
    """兼容旧的单轴日志。用上次已发送目标计算偏差，缺帧时不跨帧推断。"""
    for key in ("current_raw", "load_raw", "status"):
        if key not in row and f"j6_{key}" in row:
            row[key] = {"J6": row[f"j6_{key}"]}
    if "j6_read_ms" in row:
        row.setdefault("feedback_read_ms", row["j6_read_ms"])

    previous: dict[str, int] = {}
    if row["seq"] == 1:
        previous = following.get("hold_raw", {})
    elif prev and prev["write_ok"] and prev["seq"] + 1 == row["seq"]:
        previous = prev.get("command_raw", {})
    row["gap_raw"] = {
        axis: previous[axis] - pos for axis, pos in row.get("follower_raw", {}).items() if axis in previous
    }


def _detail(row: Row) -> list[object]:
    # 读取失败留空。未发送或写入失败时，不能把计算出的目标标记成已下发。
    columns = (
        row.get("leader", {}),
        row.get("command", {}) if row["write_ok"] else {},
        row.get("follower", {}),
        row["gap_raw"],
        row.get("current_raw", {}),
        row.get("load_raw", {}),
        row.get("status", {}),
    )
    return [
        row["seq"],
        row["time"][11:23],
        _result(row),
        row.get("dt_ms"),
        row.get("read_ms"),
        row.get("feedback_read_ms"),
        row.get("write_ms"),
        " ".join(row.get("limited", [])),
        *(values.get(axis) for axis in _AXES for values in columns),
        row.get("command_raw", {}).get("J6") if row["write_ok"] else None,
        row.get("follower_raw", {}).get("J6"),
        row.get("target_raw", {}).get("J6"),
        row.get("j6_state"),
        row.get("j6_contact_raw"),
        row.get("j6_relief_raw"),
    ]


def _reason(reason: str) -> str:
    if reason == "KeyboardInterrupt":
        return "操作中断（Ctrl+C 或系统信号）"
    kind, _, message = reason.partition(" ")
    if kind.endswith("Error") and message:
        reason = message
    if reason.startswith("从臂") and "读取失败，" in reason:
        return reason.partition("，")[0] + "，详细错误见原始日志"
    if reason.isascii():
        if kind in {"OSError", "ConnectionError", "TimeoutError", "PermissionError"}:
            return "设备连接或读写失败，详细错误见原始日志"
        return "程序异常停止，详细错误见原始日志"
    for key, label in (("Status", "状态码"), ("Torque_Enable", "力矩开关"), ("Operating_Mode", "工作模式")):
        reason = reason.replace(f"的 {key} 为", f"{label}为").replace(key, label)
    return reason


@dataclass
class _Range:
    count: int = 0
    low: int = 0
    high: int = 0

    def add(self, value: int | None) -> None:
        if value is not None:
            self.low = min(self.low, value) if self.count else value
            self.high = max(self.high, value) if self.count else value
            self.count += 1

    def describe(self, *, counts: bool = True) -> str:
        if not self.count:
            return "未采到"
        return f"{self.low} 至 {self.high}" + (f"（{self.count} 次）" if counts else "")


@dataclass
class _Joint:
    current: _Range = field(default_factory=_Range)
    load: _Range = field(default_factory=_Range)
    statuses: set[int] = field(default_factory=set)

    def add(self, row: Row, axis: str) -> None:
        self.current.add(row.get("current_raw", {}).get(axis))
        self.load.add(row.get("load_raw", {}).get(axis))
        status = row.get("status", {}).get(axis)
        if status is not None:
            self.statuses.add(status)

    def describe(self, *, counts: bool) -> str:
        codes = "、".join(map(str, sorted(self.statuses))) or "未采到"
        return (
            f"电流 {self.current.describe(counts=counts)}   "
            f"负载 {self.load.describe(counts=counts)}   状态码 {codes}"
        )


def _window_report(window: deque[Row], alignment: Row) -> list[str]:
    # stop 事件在卸力和串口清理后才记录。以最后一次跟随尝试为止点，包括未发送的故障帧。
    end = window[-1]
    span = (end["elapsed_ms"] - window[0]["elapsed_ms"]) / 1000
    # 只有旧版停滞检测启用时才有对应的停机容差。
    limits = alignment.get("tracking_tolerance_raw", {}) if alignment.get("stall_timeout_s") else {}
    lines = [
        "",
        f"停机前 2 秒    截至 {end['time'][11:23]}    {len(window)} 帧，覆盖 {span:.2f} 秒",
        "偏差为上一帧下发目标与本帧实测位置的绝对差（刻度）。缺少连续记录时显示 —。",
    ]
    for axis in _AXES:
        joint = _Joint()
        peak = None
        for row in window:
            joint.add(row, axis)
            if axis in row["gap_raw"]:
                peak = max(peak or 0, abs(row["gap_raw"][axis]))
        last = abs(end["gap_raw"][axis]) if axis in end["gap_raw"] else "—"
        limit = f"   容差 {limits[axis]}" if axis in limits else ""
        lines.append(
            f"{axis}  末帧偏差 {last}   最大 {peak if peak is not None else '—'}{limit}   "
            f"{joint.describe(counts=False)}"
        )
    return lines


@dataclass
class _Summary:
    frames: int = 0
    sent: int = 0
    periods: int = 0
    total_ms: float = 0
    longest_ms: float = 0
    sample_ms: float = 0
    samples: int = 0
    startup_torque: list[Row] = field(default_factory=list)
    joints: dict[str, _Joint] = field(default_factory=lambda: {axis: _Joint() for axis in _AXES})
    window: deque[Row] = field(default_factory=deque)
    last_sent: Row | None = None
    last_frame: Row | None = None
    unchanged_since: float = 0
    holding_frames: int = 0
    relief_steps: int = 0
    first_contact: Row | None = None

    def add(self, row: Row) -> None:
        self.frames += 1
        self.window.append(row)
        while self.window[0]["elapsed_ms"] < row["elapsed_ms"] - _WINDOW_MS:
            self.window.popleft()
        for axis, joint in self.joints.items():
            joint.add(row, axis)
        if row.get("feedback_read_ms") is not None:
            self.sample_ms += row["feedback_read_ms"]
            self.samples += 1
        if row.get("dt_ms") is not None:
            self.periods += 1
            self.total_ms += row["dt_ms"]
            self.longest_ms = max(self.longest_ms, row["dt_ms"])
        if row["write_ok"]:
            self.sent += 1
            if row.get("j6_state") == "夹持保持":
                self.holding_frames += 1
                if row.get("j6_relief_raw", 0) > 0:
                    self.relief_steps += 1
                if self.first_contact is None:
                    self.first_contact = row
            prev = self.last_frame
            if (
                not prev
                or not prev["write_ok"]
                or row["seq"] != prev["seq"] + 1
                or any(row[k]["J6"] != prev[k]["J6"] for k in ("command_raw", "follower_raw"))
            ):
                self.unchanged_since = row["elapsed_ms"]
            self.last_sent = row
        self.last_frame = row

    def render(self, events: dict[str, Row], details: Path) -> str:
        start, stop = events["start"], events["stop"]
        following = events.get("following")
        rate = f"{1000 * self.periods / self.total_ms:.2f} 赫兹" if self.total_ms else "样本不足"
        lines = [
            f"双臂遥操记录    {start['time'][:10]}    日志启动 {start['time'][11:23]}",
            "",
            f"停止原因    {_reason(stop['reason'])}",
            f"停止时间    {stop['time'][11:23]}",
        ]
        if following:
            duration = (stop["elapsed_ms"] - following["elapsed_ms"]) / 1000
            lines += [
                f"开始跟随    {following['time'][11:23]}",
                f"跟随时长    {duration:.2f} 秒    平均频率    {rate}",
                f"记录帧数    {self.frames} 帧，其中 {self.sent} 帧已发送    日志丢失 {stop['dropped']} 条",
            ]
        else:
            lines.append("未进入跟随阶段")
        if stop["dropped"]:
            lines.append(f"注意    丢失 {stop['dropped']} 条日志，统计仅包括已保存的记录。")
        if self.last_frame and not self.last_frame["write_ok"]:
            lines.append(f"最后记录    第 {self.last_frame['seq']} 帧，{_result(self.last_frame)}")
        if self.periods:
            lines.append(f"最长控制周期    {self.longest_ms:.2f} 毫秒")
        if self.samples:
            lines.append(f"电流与负载采样平均耗时    {self.sample_ms / self.samples:.2f} 毫秒")
        if self.startup_torque:
            lines += ["", "从臂启动力矩    0 表示卸力，1 表示上力"]
            for sample in self.startup_torque:
                values = "   ".join(f"{axis} {sample['torque'][axis]}" for axis in _AXES)
                lines.append(f"{sample['time'][11:23]}    {sample['stage']}    {values}")
        if self.window:
            lines += _window_report(self.window, events.get("alignment", {}))
            lines += ["", "从臂全程采样    电流和负载保留驱动原值及符号，未换算为安培或夹持力。"]
            lines.extend(f"{axis}  {joint.describe(counts=True)}" for axis, joint in self.joints.items())
        last = self.last_sent
        if last and last.get("command"):
            if last.get("j6_state"):
                lines += [
                    "",
                    f"J6 最近状态    {last['j6_state']}    夹持保持共 {self.holding_frames} 帧    "
                    f"电流偏高后减小闭合量 {self.relief_steps} 次",
                ]
            if self.first_contact:
                hit = self.first_contact
                lines.append(
                    f"首次检测接触    第 {hit['seq']} 帧    {hit['time'][11:23]}    "
                    f"实测 {hit['j6_contact_raw']}    原请求 {hit['target_raw']['J6']}    "
                    f"保持目标 {hit['command_raw']['J6']}（刻度）"
                )
            lines += [
                "",
                f"J6 最近一次发送    第 {last['seq']} 帧    {last['time'][11:23]}",
                f"手柄请求    {last['leader']['J6']:.2f}%",
                f"下发目标    {last['command']['J6']:.2f}%    {last['command_raw']['J6']} 刻度",
                f"从臂实测    {last['follower']['J6']:.2f}%    {last['follower_raw']['J6']} 刻度",
            ]
            unchanged = (last["elapsed_ms"] - self.unchanged_since) / 1000
            if unchanged >= 0.1:
                lines.append(f"截至该帧，目标和实测刻度已各自保持不变 {unchanged:.2f} 秒。")
            lines.append("先读从臂位置，再发本帧目标。已发送仅表示程序完成写入。")
        lines += ["", f"逐帧明细    {details.name}"]
        return "\n".join(lines) + "\n"


def write_reports(raw: Path) -> tuple[Path, Path]:
    """只在串口释放后逐行处理，内存占用不随遥操时长增加。"""
    summary, details = report_paths(raw)
    events: dict[str, Row] = {}
    stats = _Summary()
    with raw.open(encoding="utf-8") as source, details.open("x", encoding="utf-8-sig", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(_HEADER)
        for line in source:
            row = json.loads(line)
            if row["event"] == "frame":
                _prepare_frame(row, stats.last_frame, events.get("following", {}))
                stats.add(row)
                writer.writerow(_detail(row))
            elif row["event"] == "startup_torque":
                stats.startup_torque.append(row)
            else:
                events[row["event"]] = row
    with summary.open("x", encoding="utf-8") as out:
        out.write(stats.render(events, details))
    return summary, details
