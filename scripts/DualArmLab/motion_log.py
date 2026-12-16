# 用途  在本机记录主从位置、目标、限步、控制周期和退出原因。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 入口  so101.py 的 teleoperate、replay --execute 和 rollout --execute 按来源记录。
# 帮助  python scripts/DualArmLab/so101.py teleoperate --help
# 示例  ls -lt ~/dualarmlab-logs/teleop/
# 说明  每次按本机时间创建 JSONL，遥操退出时另存中文摘要和运动明细。J1–J6 电流和负载均为驱动原值。
"""Local SO-101 motion logs. The writer has no access to the buses."""

import json
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from queue import Full, Queue
from threading import Thread
from typing import TYPE_CHECKING, TextIO

if TYPE_CHECKING or __package__:
    from .joints import joint_label
    from .motion_report import report_paths, write_reports
else:
    from joints import joint_label
    from motion_report import report_paths, write_reports


def _new_file(source: str = "teleop", directory: Path | None = None) -> TextIO:
    directory = directory or Path.home() / "dualarmlab-logs" / source
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S_%f")
    index = 0
    while True:
        suffix = f"_{index}" if index else ""
        path = directory / f"{source}_{stamp}{suffix}.jsonl"
        if any(sidecar.exists() for sidecar in report_paths(path)):
            index += 1
            continue
        try:
            return path.open("x", encoding="utf-8", buffering=1)
        except FileExistsError:
            index += 1


class MotionLog:
    """Queue immutable snapshots without waiting on disk in the control loop."""

    def __init__(self, source: str = "teleop", *, directory: Path | None = None) -> None:
        if source not in ("teleop", "replay", "rollout"):
            raise ValueError("未知运动日志来源")
        self.source = source
        self.directory = directory
        self._queue: Queue[dict[str, object] | None] = Queue(maxsize=512)
        self._started = time.monotonic()
        self._previous: float | None = None
        self._frames = 0
        self._dropped = 0
        self._error: Exception | None = None

    def event(self, event: str, **fields: object) -> None:
        """Timestamp in the producer, not when the writer eventually runs."""
        row = {
            "time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "elapsed_ms": round((time.monotonic() - self._started) * 1000, 3),
            "event": event,
            **fields,
        }
        try:
            # Only the final reason may wait for space, after releasing both buses.
            self._queue.put(row, block=event == "stop")
        except Full:
            self._dropped += 1

    def frame(self, start: float, data: dict[str, object]) -> None:
        """Record one control cycle, including attempts rejected before writing."""
        self._frames += 1
        dt = None if self._previous is None else round((start - self._previous) * 1000, 3)
        self._previous = start
        self.event("frame", seq=self._frames, dt_ms=dt, **data)

    def _write(self, stream: TextIO) -> None:
        while (row := self._queue.get()) is not None:
            if self._error is not None:
                continue
            try:
                for key, values in row.items():
                    if isinstance(values, dict):
                        row[key] = {joint_label(n): round(v, 5) for n, v in values.items()}
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            except Exception as exc:
                # Keep draining even on a full disk. Never interrupt torque cleanup.
                self._error = exc
                print(f"本机运动日志写入失败，记录不完整。{exc}", file=sys.stderr)

    @contextmanager
    def session(self) -> Iterator["MotionLog"]:
        """Open before connecting, drain only after the caller has released the arms."""
        stream = _new_file(self.source) if self.directory is None else _new_file(self.source, self.directory)
        try:
            print(f"本机运动日志  {stream.name}", flush=True)
            worker = Thread(target=self._write, args=(stream,), name="motion-log", daemon=True)
            worker.start()
            reason = "正常退出"
            try:
                self.event(
                    "start",
                    source=self.source,
                    units="J1-J5 degrees, J6 percent, *_raw counts",
                    feedback="从臂 J1–J6，current_raw 电流原值，load_raw 负载原值，status 状态码",
                )
                yield self
            except BaseException as exc:
                reason = f"{type(exc).__name__} {exc}".strip()
                raise
            finally:
                self.event("stop", reason=reason, frames=self._frames, dropped=self._dropped)
                self._queue.put(None)
                worker.join()
                if self._dropped:
                    print(f"日志写入滞后，丢失 {self._dropped} 条记录。", file=sys.stderr)
        finally:
            try:
                stream.close()
            except OSError as exc:
                print(f"无法确认运动日志已完整保存。{exc}", file=sys.stderr)
            else:
                if self._error is None and self.source == "teleop":
                    try:
                        summary, details = write_reports(Path(stream.name))
                        print(f"遥操摘要  {summary}\n运动明细  {details}", flush=True)
                    except Exception as exc:
                        # 报表异常不能掩盖原始停机原因，JSONL 仍可用于复查。
                        print(f"中文日志生成失败，原始日志保留在 {stream.name}。{exc}", file=sys.stderr)
