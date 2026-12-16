# 用途  查看或切换从臂力矩，以下命令按需单独运行，不与遥操作同时占用串口。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 配置  configs/DualArmLab/so101.yaml 中的 robot
# 帮助  python scripts/DualArmLab/torque.py --help
# 示例  python scripts/DualArmLab/torque.py lock --help
#
# 打开面板并读取状态（等同于 panel）
# python scripts/DualArmLab/torque.py
# 只读查询一次，不改变力矩
# python scripts/DualArmLab/torque.py status
# 真机操作，先可靠支撑从臂、手离开夹口。卸力后从臂可能下落。
# python scripts/DualArmLab/torque.py lock     # 保持当前位置，Ctrl+C 请求卸力并退出
# python scripts/DualArmLab/torque.py unlock   # 请求卸力并读回确认
"""DualArmLab SO-101 从臂力矩工具。无参数时打开面板并读取状态。"""

import argparse
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

if TYPE_CHECKING or __package__:
    from .joints import JOINTS, joint_values
    from .teleop_guard import hold_current, release_torque, reserve_port, torque_state
else:
    from joints import JOINTS, joint_values
    from teleop_guard import hold_current, release_torque, reserve_port, torque_state

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "DualArmLab" / "so101.yaml"


def _config() -> SO101FollowerConfig:
    # 不加载录制、训练和摄像头依赖。沿用团队设备路径和单步限制。
    doc = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    arm = doc["robot"]
    port = Path(arm["port"])
    if (
        arm["type"] != "so101_follower"
        or arm["id"] == doc["teleop"]["id"]
        or port.parent != Path("/dev/serial/by-id")
        or port.resolve() == Path(doc["teleop"]["port"]).resolve()
        or arm["use_degrees"] is not True
    ):
        raise ValueError("请检查 YAML 中的从臂身份、串口和角度单位")
    return SO101FollowerConfig(
        port=str(port),
        id=arm["id"],
        cameras={},
        use_degrees=True,
        calibration_dir=Path(arm["calibration_dir"]) if arm.get("calibration_dir") else None,
        max_relative_target=arm.get("max_relative_target"),
    )


@contextmanager
def _connected(cfg: SO101FollowerConfig, *, lock: bool) -> Iterator[SerialMotorsBus]:
    if lock:
        # 只有锁定需要校准。即使本地校准文件损坏也应能查询和卸力。
        follower = SO101Follower(cfg)
        bus = follower.bus
        if list(bus.motors) != list(JOINTS) or [m.id for m in bus.motors.values()] != list(JOINTS.values()):
            raise ValueError("从臂关节配置与本面板不一致")
    else:
        bus = SerialMotorsBus(
            port=cfg.port,
            motors={
                n: Motor(i, "sts3215", MotorNormMode.RANGE_0_100 if n == "gripper" else MotorNormMode.DEGREES)
                for n, i in JOINTS.items()
            },
        )
    with reserve_port(Path(cfg.port)):
        try:
            bus.connect()
            yield bus
        finally:
            bus.disconnect(disable_torque=False)


def _snapshot(cfg: SO101FollowerConfig, *, unlock: bool = False) -> dict[str, int]:
    with _connected(cfg, lock=False) as bus:
        if unlock:
            release_torque(bus)
        return torque_state(bus)


@contextmanager
def _locked(cfg: SO101FollowerConfig) -> Iterator[SerialMotorsBus]:
    with _connected(cfg, lock=True) as bus, hold_current(bus, cfg.max_relative_target):
        yield bus


def _verify_hold(bus: SerialMotorsBus) -> dict[str, int]:
    states = torque_state(bus)
    status = bus.sync_read("Status", normalize=False, num_retry=1)
    if not all(states.values()) or status.keys() != states.keys() or any(status.values()):
        raise RuntimeError("从臂保持状态异常，已请求卸力")
    return states


def _panel(cfg: SO101FollowerConfig) -> None:
    import tkinter as tk

    from PIL import ImageTk

    if TYPE_CHECKING or __package__:
        from . import torque_view as view
    else:
        import torque_view as view

    root = tk.Tk()
    root.title("DualArmLab  ·  从臂力矩")
    root.configure(bg=view.BG)
    root.resizable(False, False)
    scale = min(
        max(1.0, root.winfo_fpixels("1i") / 96),
        1.25,
        (root.winfo_screenwidth() - 48) / view.WIDTH,
        (root.winfo_screenheight() - 110) / 450,
    )
    session = ExitStack()
    held: SerialMotorsBus | None = None
    board = tk.Label(root, bg=view.BG, borderwidth=0, highlightthickness=0)
    board.pack()
    notice = tk.Label(root, bg=view.BG, borderwidth=0, highlightthickness=0)
    notice.pack()
    refs: dict[str, ImageTk.PhotoImage] = {}
    last_states: dict[str, int] | None = None
    last_message = ""
    buttons: dict[str, tk.Button] = {}

    def show(values: dict[str, int] | None, message: str) -> None:
        nonlocal last_states, last_message
        # 轮询保持状态时只重绘有变化的区域，避免占用串口监控的时间。
        if not refs.get("board") or values != last_states:
            refs["board"] = ImageTk.PhotoImage(
                view.dashboard(str(cfg.id), cfg.port, values, scale), master=root
            )
            board.configure(image=refs["board"])
            last_states = values.copy() if values is not None else None
            enabled = values is not None and not any(values.values())
            buttons["lock"].configure(
                state="normal" if enabled else "disabled",
                image=refs["lock/normal" if enabled else "lock/disabled"],
                cursor="hand2" if enabled else "arrow",
                takefocus=enabled,
            )
        if message != last_message:
            refs["notice"] = ImageTk.PhotoImage(view.notice(message, values is None, scale), master=root)
            notice.configure(image=refs["notice"])
            last_message = message

    def stop() -> None:
        nonlocal held
        held = None
        session.close()

    def action(command: str) -> None:
        nonlocal held
        try:
            if command == "lock" and held is None:
                held = session.enter_context(_locked(cfg))
            if command == "unlock" and held is not None:
                stop()
                show(dict.fromkeys(JOINTS, 0), "已卸力并核对。串口已释放。")
            elif held is not None:
                show(_verify_hold(held), "本窗口正在保持当前位置。卸力或关闭窗口后请注意支撑。")
            else:
                values = _snapshot(cfg, unlock=command == "unlock")
                show(
                    values,
                    f"最近读取    {time.strftime('%H:%M:%S')}     ·     串口已释放，点击刷新重新读取。",
                )
        except Exception as exc:
            message = str(exc)
            try:
                stop()
            except Exception as release_error:
                message = str(release_error)
            show(None, message)

    def monitor() -> None:
        if held is not None:
            action("status")
        root.after(400, monitor)

    # 保留原生按钮的焦点、键盘和点击行为，图像仅负责外观。
    controls = tk.Frame(root, bg=view.BG)
    controls.pack()

    def hover(kind: str, state: str, event: tk.Event) -> None:
        if buttons[kind].cget("state") != "disabled":
            buttons[kind].configure(image=refs[f"{kind}/{state}"])

    for i, (cmd, title, width) in enumerate(view.ACTIONS):
        for appearance in ("normal", "hover", "disabled"):
            key = f"{cmd}/{appearance}"
            refs[key] = ImageTk.PhotoImage(view.control(cmd, title, width, appearance, scale), master=root)
        button = tk.Button(
            controls,
            text=title,
            command=partial(action, cmd),
            image=refs[f"{cmd}/normal"],
            relief="flat",
            overrelief="flat",
            borderwidth=0,
            highlightthickness=2,
            highlightcolor=view.BLUE,
            highlightbackground=view.BG,
            bg=view.BG,
            activebackground=view.BG,
            cursor="hand2",
            takefocus=True,
            padx=0,
            pady=0,
        )
        button.pack(side="left", padx=(round(12 * scale) - 4 if i else 0, 0))
        button.bind("<Enter>", partial(hover, cmd, "hover"))
        button.bind("<Leave>", partial(hover, cmd, "normal"))
        buttons[cmd] = button
    refs["footer"] = ImageTk.PhotoImage(view.footer(scale), master=root)
    tk.Label(root, image=refs["footer"], bg=view.BG, borderwidth=0, highlightthickness=0).pack()
    show(None, "正在读取从臂状态…")

    def close_panel() -> None:
        try:
            stop()
        except Exception as exc:
            # 留下可见警告和重试卸力的入口。
            show(None, str(exc))
            return
        root.quit()

    root.protocol("WM_DELETE_WINDOW", close_panel)
    root.after(50, action, "status")
    root.after(400, monitor)
    try:
        root.mainloop()
    finally:
        try:
            stop()
        finally:
            root.destroy()


def build_parser() -> argparse.ArgumentParser:
    """构造力矩工具的命令说明，不打开窗口或串口。"""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "在仓库根目录激活 dualarmlab 后，按需选择一条命令\n"
            "  python scripts/DualArmLab/torque.py\n"
            "  python scripts/DualArmLab/torque.py status\n"
            "  python scripts/DualArmLab/torque.py lock --help\n\n"
            "不要与遥操作同时占用从臂串口。"
        ),
    )
    commands = parser.add_subparsers(dest="action")
    parser.set_defaults(action="panel")
    for name, description in (
        ("panel", "打开面板，自动读取从臂力矩状态。"),
        ("status", "只读查询 J1–J6 的力矩状态并退出。"),
        ("lock", "真机上力保持当前位置，按 Ctrl+C 请求卸力并退出。"),
        ("unlock", "请求从臂六轴卸力并读回确认。"),
    ):
        caution = "先可靠支撑从臂，手离开夹口。卸力后从臂可能下落。" if name != "status" else ""
        commands.add_parser(
            name,
            help=description,
            description=description + caution,
            epilog=f"示例  python scripts/DualArmLab/torque.py {name}",
        )
    return parser


def main() -> None:
    """操作团队配置里的白色从臂，不操作主臂或摄像头。"""
    parser = build_parser()
    args = parser.parse_args()
    try:
        cfg = _config()
        if args.action == "panel":
            _panel(cfg)
        elif args.action == "lock":
            with _locked(cfg) as bus:
                print(f"{cfg.id} 正在保持当前位置。先支撑好从臂，按 Ctrl+C 卸力并退出。", flush=True)
                while True:
                    time.sleep(0.4)
                    _verify_hold(bus)
        else:
            values = _snapshot(cfg, unlock=args.action == "unlock")
            print(cfg.id, "Torque_Enable", joint_values(values))
            if any(values.values()):
                print("从臂仍有力矩。")
                if args.action == "unlock":
                    raise RuntimeError("卸力未确认")
            else:
                print("六个关节均已卸力。")
    except KeyboardInterrupt:
        print("已中止。")
    except Exception as exc:
        parser.exit(1, f"从臂操作已停止。{exc}\n")


if __name__ == "__main__":
    main()
