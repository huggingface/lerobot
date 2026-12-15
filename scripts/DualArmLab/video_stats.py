# 用途  从录像时间戳统计双摄帧率，按需配对同一次遥操的控制日志。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 入口  通过 so101.py video --report 调用，本文件无需直接运行。
# 帮助  python scripts/DualArmLab/so101.py video --help
# 示例  python scripts/DualArmLab/so101.py video --report ~/dualarmlab-videos/本次目录
# 说明  替换为真实目录。可加 --motion-log 本次日志.jsonl，不打开设备，不读取图像。
"""从已有时间戳统计有效帧率与配对质量。只读取日志，不读取视频或设备。"""

import csv
import json
import math
from bisect import bisect_right
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from .interface import FPS
else:
    from interface import FPS

NS = 1_000_000_000


def _distribution(samples_ns: list[int]) -> str:
    if not samples_ns:
        return "无样本"
    values = sorted(samples_ns)
    p95 = values[math.ceil(len(values) * 0.95) - 1]
    return f"中位 {median(values) / 1e6:.1f} / P95 {p95 / 1e6:.1f} / 最大 {values[-1] / 1e6:.1f} ms"


def _alignment(stamps: dict[str, list[int]], log: Path) -> None:
    """每个数据窗只取首个控制周期。相机只可选该周期已经接收的帧。"""
    times: list[int] = []
    windows: dict[int, int | None] = {}
    dropped = failed = 0
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("event") == "stop":
                dropped = row.get("dropped", 0)
            if row.get("event") != "frame":
                continue
            if not row.get("write_ok"):
                failed += 1
            t = row.get("t_obs_ns")
            if t is None:
                continue
            if type(t) is not int or (times and t <= times[-1]):
                raise ValueError("控制观测时间无效或倒序")
            times.append(t)
            # T[k] = round(k * 1e9 / FPS)，纳秒级边界归入新的窗口。
            window = ((t - times[0]) * FPS + FPS // 2) // NS
            windows.setdefault(window, t if row.get("write_ok") else None)
    if len(times) < 2:
        raise ValueError("控制日志缺少足够的 t_obs_ns，旧版相对时间不能直接配对")
    if any(ts[-1] < times[0] or ts[0] > times[-1] for ts in stamps.values()):
        raise ValueError("控制和双摄时段没有重叠，请使用同机同次录像与运动日志")
    print(
        f"控制 {(len(times) - 1) * NS / (times[-1] - times[0]):.2f} Hz  写入未成功 {failed} 周期  "
        f"日志丢弃 {dropped} 条  30 Hz 空窗 {max(windows) + 1 - len(windows)}  "
        f"首周期未成功 {sum(t is None for t in windows.values())} 窗"
    )
    selected = [t for t in windows.values() if t is not None]
    paired: list[list[int | None]] = []
    for view, values in stamps.items():
        matched = [values[i] if (i := bisect_right(values, t) - 1) >= 0 else None for t in selected]
        paired.append(matched)
        ages = [t - v for t, v in zip(selected, matched, strict=True) if v is not None]
        repeats = sum(a is not None and a == b for a, b in zip(matched, matched[1:], strict=False))
        print(
            f"{view}  配对 {len(ages)}/{len(selected)}  重复 {repeats}  "
            f"超过一帧周期 {sum(age * FPS > NS for age in ages)}  画面年龄 {_distribution(ages)}"
        )
    skew = [abs(a - b) for a, b in zip(*paired, strict=True) if a is not None and b is not None]
    print(f"同一观测时刻双摄时差  {_distribution(skew)}")


def report(folder: Path, motion_log: Path | None = None) -> None:
    stamps: dict[str, list[int]] = {"主摄": [], "腕摄": []}
    with (folder / "时间戳.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"机位", "帧序号", "收到画面_相对秒"}.issubset(reader.fieldnames or []):
            raise ValueError("时间戳.csv 缺少机位、帧序号或相对时间")
        absolute = "主机可用时间_ns" in (reader.fieldnames or [])
        for row in reader:
            view = row["机位"]
            if view not in stamps or int(row["帧序号"]) != len(stamps[view]):
                raise ValueError(f"第 {reader.line_num} 行机位或帧号异常")
            ts = int(row["主机可用时间_ns"]) if absolute else round(float(row["收到画面_相对秒"]) * NS)
            if stamps[view] and ts <= stamps[view][-1]:
                raise ValueError(f"{view}时间戳重复或倒序")
            stamps[view].append(ts)
    for view, values in stamps.items():
        if len(values) < 2:
            raise ValueError(f"{view}不足两帧，无法统计")
        gaps = [b - a for a, b in zip(values, values[1:], strict=False)]
        print(
            f"{view}  {len(values)} 帧  {len(gaps) * NS / sum(gaps):.2f} FPS  "
            f"间隔 >50 ms 共 {sum(g > 50_000_000 for g in gaps)} 次  {_distribution(gaps)}"
        )
    if motion_log:
        if not absolute:
            raise ValueError("旧录像仅有相对时间，无法与控制周期精确配对")
        _alignment(stamps, motion_log)
