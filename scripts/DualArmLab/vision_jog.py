"""主摄与从臂联调。诊断坐标仅供比较，点动方向必须由现场人员独立指定。"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

from .interface import FPS, action_request
from .joints import JOINTS
from .motion_log import MotionLog

PAN = "shoulder_pan"
SIGNS = {"J1+": 1, "J1-": -1}


def scene(rows: list[dict]) -> np.ndarray:
    """只接收同一轮主摄连续八帧的两个目标，输出单位 mm。"""
    if len(rows) != 8 or len({r["diagnostic_sha256"] for r in rows}) != 1:
        raise ValueError("主摄帧数或标定来源不一致")
    points = []
    for r in rows:
        if (r["base_frame"], r["unit"], r["status"], r["allowed_for_motion"]) != (
            "base_link",
            "mm",
            "diagnostic_only",
            False,
        ):
            raise ValueError("需要基座系毫米制诊断数据")
        if not r["cube"] or not r["rim"]:
            raise ValueError("请露出完整盒口，并在盒外裸台面单独放一个方块")
        points.append([r[k]["estimated_base_mm"] for k in ("cube", "rim")])
    p = np.asarray(points, dtype=float)
    if p.shape != (8, 2, 3) or not np.isfinite(p).all() or np.max(np.ptp(p, axis=0)) > 3:
        raise ValueError("坐标缺失或波动超过 3 mm，请检查主摄和目标")
    return np.median(p, axis=0)


def capture_scene(setup, tracker) -> np.ndarray:
    from .calibration import visual

    tracker.guide = None
    with visual.stream(setup, tracker.intr) as (read, _):
        return scene([tracker.analyze(read())[0] for _ in range(8)])


def offsets(sign: int, ticks: int) -> list[int]:
    """一秒渐进、短暂停留、一秒返回、停稳。"""
    if sign not in (-1, 1) or not 1 <= ticks <= 11:
        raise ValueError("J1 点动方向或幅度异常")
    ramp = [sign * round(ticks * (1 - math.cos(math.pi * i / FPS)) / 2) for i in range(FPS + 1)]
    return ramp + [ramp[-1]] * (FPS // 3) + ramp[::-1] + [0] * (FPS // 3)


def tool(fk, state: list[float]) -> np.ndarray:
    row = fk.compute(state)
    if row["outside_model"] or (row["base_frame"], row["length_unit"], row["tool_frame"]) != (
        "base_link",
        "m",
        "gripper_frame_link",
    ):
        raise ValueError(f"FK 坐标系或关节范围异常 {row['outside_model']}")
    return np.array(row["T_base_tool"])[:3, 3] * 1000


def sample(bus) -> dict:
    from . import teleop_guard as guard

    guard._check_calibration(bus, "从臂")
    first = guard._positions(bus, follower=True, torque=0)
    time.sleep(0.22)
    raw = guard._positions(bus, follower=True, torque=0)
    if any(abs(raw[k] - first[k]) > 2 for k in JOINTS):
        raise ValueError("从臂未停稳，请检查支撑")
    return raw


def plan(bus, fk, raw: dict, key: str) -> tuple[list, np.ndarray, np.ndarray]:
    """只由实测关节和人工选择生成轨迹。视觉估计不参与舵机目标计算。"""
    from . import teleop_guard as guard

    counts = bus.resolution(bus.motors[PAN].model) - 1
    ticks = min(11, counts // 360)
    actions = []
    last = raw
    for delta in offsets(SIGNS[key], ticks):
        goal = {**raw, PAN: raw[PAN] + delta}
        units = guard._units(bus, goal)
        req = action_request([float(units[k]) for k in JOINTS])
        actual = guard.convert_action(bus, req, last, startup=not actions)
        if actual != goal:
            raise ValueError("关节刻度换算不一致，取消点动")
        actions.append(req)
        last = actual
    start = tool(fk, list(actions[0].values()))
    end = tool(fk, list(actions[FPS].values()))
    return actions, start, end


def compare(original: np.ndarray, fresh: np.ndarray, first: dict, last: dict) -> None:
    if np.max(np.linalg.norm(original - fresh, axis=1)) > 3:
        raise ValueError("目标或相机已移动，请重新预演")
    if any(abs(last[k] - first[k]) > 2 for k in JOINTS):
        raise ValueError("关节已移动，请重新预演")


class JogLog(MotionLog):
    """保留团队逐帧日志，并统计实际 J1 角位移。"""

    def __init__(self, directory: Path):
        super().__init__("replay", directory=directory)
        self.angles: list[float] = []

    def frame(self, start: float, data: dict) -> None:
        if data.get("write_ok") and "state" in data:
            self.angles.append(data["state"][0])
        super().frame(start, data)


def run(args: argparse.Namespace) -> None:
    from . import devices, executor, pose
    from .calibration import live_xyz

    folder, setup, tracker = live_xyz.load_model(args.round, args.diagnostic)
    cfg = devices.load_config()
    arm = devices.one_arm(cfg, "follower")
    if arm.robot.port != args.port:
        raise ValueError("从臂端口已改变，请重新核对设备")
    fk = pose.FollowerFK()
    print("主摄实时采样，粗外参仅供预演，禁止自动抓放。", flush=True)
    points = capture_scene(setup, tracker)
    print("方块、盒口估计 XYZ (mm)\n", points.round(2))
    print(f"基座 XY 间距 {np.linalg.norm(points[0, :2] - points[1, :2]):.1f} mm")
    with devices.open_follower(cfg) as follower:
        bus = follower.bus
        raw = sample(bus)
        for key in SIGNS:
            actions, start, end = plan(bus, fk, raw, key)
            if key == "J1+":
                print("从臂", arm.robot.id, "工具参考点 (mm)", start.round(2), "并非夹爪触点")
            diff = np.linalg.norm(points[:, :2] - end[:2], axis=1) - np.linalg.norm(
                points[:, :2] - start[:2], axis=1
            )
            print(
                key,
                f"{actions[0][PAN]:.2f}° → {actions[FPS][PAN]:.2f}° → 原位",
                "位移 (mm)",
                (end - start).round(2),
                "到方块、盒口的 XY 距离变化 (mm)",
                diff.round(2),
            )
        if not args.execute:
            print("预演结束。未上力、未写入。")
            return
        if not sys.stdin.isatty():
            raise ValueError("只接受现场交互终端输入")
        print("六轴将上力，J1 试转不超过 1° 后返回。结束或中断均会卸力，Ctrl+C 可中止。")
        print("确认支撑稳固且允许转动、夹爪悬空、手和线缆离开运动区、可立即断电。")
        then = time.monotonic()
        key = input("45 秒内输入 J1+ 或 J1- 后回车试动一次，其他输入取消 > ").strip()
        if time.monotonic() - then > 45:
            print("已超过 45 秒，未进入执行，未上力。")
            return
        if key not in SIGNS:
            print("未输入有效方向，已取消，未上力。")
            return
        fresh = capture_scene(setup, tracker)
        now = sample(bus)
        compare(points, fresh, raw, now)
        actions, _, _ = plan(bus, fk, now, key)
        with JogLog(folder / "运动联调").session() as log:
            log.event(
                "vision_preview",
                operator_choice=key,
                diagnostic_sha256=tracker.source,
                targets_mm=fresh.tolist(),
                allowed_for_motion=False,
            )
            from . import teleop_guard as guard

            executor.run_automatic(follower, log, actions=actions)
            torque = guard.torque_state(bus)
            status = guard.read_status(bus, "从臂")
            log.event("post_motion", torque=torque, status=status)
            if any(torque.values()):
                raise RuntimeError("退出后仍有力矩，请保持距离并立即检查供电")
        if not log.angles:
            raise ValueError("缺少实际运动反馈，请检查日志")
        changes = np.subtract(log.angles, actions[0][PAN])
        print(
            f"上力期间 J1 实测变化范围 {changes.min():+.2f}° 至 {changes.max():+.2f}°，末帧 {changes[-1]:+.2f}°"
        )
        if max(changes * SIGNS[key]) < 0.4 or abs(changes[-1]) > 0.4 or max(abs(changes)) > 1.5:
            raise ValueError("反馈与小幅往返预期不符，暂停下一步并复查日志。")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--port", required=True)
    parser.add_argument(
        "--execute", action="store_true", help="现场输入方向后六轴上力，J1 点动并返回，退出卸力"
    )
    try:
        run(parser.parse_args())
    except (ValueError, OSError, RuntimeError, KeyError, EOFError, KeyboardInterrupt) as exc:
        sys.exit(f"联调停止。{exc} 请检查实际支撑和力矩状态。")


if __name__ == "__main__":
    main()
