"""DualArmLab SO-101 设备检查、单臂校准与无视觉遥操作。运行 --help 查看用法。"""

import argparse
import subprocess
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import draccus

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.scripts.lerobot_calibrate import CalibrateConfig, calibrate
from lerobot.scripts.lerobot_record import RecordConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS, TELEOPERATORS

if TYPE_CHECKING or __package__:
    from .joints import joint_label, joint_values
    from .motion_log import MotionLog
    from .teleop_guard import reserve_port, run_pair
else:
    from joints import joint_label, joint_values
    from motion_log import MotionLog
    from teleop_guard import reserve_port, run_pair

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "dualarmlab" / "so101.yaml"


def load_config(path: Path = CONFIG) -> RecordConfig:
    """读取团队 YAML，校验两条臂的身份和单位。"""
    with path.open(encoding="utf-8") as stream:
        cfg = draccus.load(RecordConfig, stream)
    if not isinstance(cfg.teleop, SO101LeaderConfig) or not isinstance(cfg.robot, SO101FollowerConfig):
        raise ValueError("请检查 SO-101 主从臂类型")
    if not cfg.teleop.id or not cfg.robot.id or cfg.teleop.id == cfg.robot.id:
        raise ValueError("请分别设置主臂和从臂的 id")
    if Path(cfg.teleop.port).resolve() == Path(cfg.robot.port).resolve():
        raise ValueError("主臂和从臂指向同一个串口")
    if cfg.teleop.use_degrees != cfg.robot.use_degrees:
        raise ValueError("主从臂的关节单位不一致")
    return cfg


def one_arm(cfg: RecordConfig, role: str) -> CalibrateConfig:
    """构造不打开相机的单臂配置。"""
    # LeRobot 校准每次只接受一条臂。去掉 cameras，避免从臂连接时打开相机。
    if role == "leader":
        return CalibrateConfig(teleop=cfg.teleop)
    if role == "follower":
        return CalibrateConfig(robot=replace(cfg.robot, cameras={}))
    raise ValueError(f"未知的机械臂角色 {role}")


def calibration_path(arm: CalibrateConfig) -> Path:
    """解析当前设备的本地校准文件路径。"""
    # 只拼路径。实例化硬件对象会创建目录，检查时避免这一副作用。
    if arm.teleop is not None:
        default = HF_LEROBOT_CALIBRATION / TELEOPERATORS / SO101Leader.name
    else:
        default = HF_LEROBOT_CALIBRATION / ROBOTS / SO101Follower.name
    return (arm.device.calibration_dir or default) / f"{arm.device.id}.json"


def check(cfg: RecordConfig) -> None:
    """列出设备路径和配置，不连接设备。"""
    print(f"配置文件 {CONFIG}")
    for role in ("leader", "follower"):
        arm = one_arm(cfg, role)
        port = Path(arm.device.port)
        file = calibration_path(arm)
        target = port.resolve() if port.is_char_device() else "未接入"
        print(f"{role}  {arm.device.id}  {port} -> {target}")
        print(f"  校准文件 {'已存在' if file.is_file() else '未生成'}  {file}")
    for name, cam in cfg.robot.cameras.items():
        path = Path(cam.index_or_path)
        print(f"{name}  {path} -> {path.resolve() if path.is_char_device() else '未接入'}")
        print(f"  请求 {cam.width}x{cam.height} {cam.fourcc} {cam.fps} FPS")
    print(f"试录频率 {cfg.dataset.fps} Hz，上传数据集 {cfg.dataset.push_to_hub}")


def check_positions(arm: CalibrateConfig) -> None:
    """只读检查单圈范围，允许在没有校准文件时使用。"""
    # 只连接总线。整臂 connect() 会配置舵机，从臂还可能恢复力矩。
    device = SO101Leader(arm.teleop) if arm.teleop is not None else SO101Follower(arm.robot)
    bus = device.bus
    bus.connect()
    try:
        positions = bus.sync_read("Present_Position", normalize=False, num_retry=2)
        print(arm.device.id, joint_values(positions))
        for name, motor in bus.motors.items():
            limit = bus.resolution(motor.model) - 1
            if name not in positions or not 0 <= positions[name] <= limit:
                raise ValueError(
                    f"{joint_label(name)} 位置 {positions.get(name)} 超出单圈范围 0–{limit}，"
                    "请核对关节读数，已停止，未写入舵机。"
                )
    finally:
        # LeRobot 的默认断开行为会关闭力矩，检查阶段必须显式禁用该行为。
        bus.disconnect(disable_torque=False)


def main() -> None:
    """选择检查、校准或受限遥操作。"""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("check", help="只查看配置、设备路径和校准文件，不打开设备")
    for command, help_text in (
        ("probe", "只读取指定臂的位置，不写舵机"),
        ("calibrate", "启动指定机械臂的交互校准，会写入舵机"),
    ):
        commands.add_parser(command, help=help_text).add_argument("role", choices=("leader", "follower"))
    preflight = commands.add_parser("preflight", help="只读比对两臂姿态、舵机校准和目标范围，不启动力矩")
    preflight.add_argument("--watch", action="store_true", help="只读显示未对齐的关节，最多 45 秒")
    commands.add_parser(
        "teleoperate",
        help="对齐保持 3 秒自动跟随，Ctrl+C 停止并卸力。日志自动保存到 ~/dualarmlab-logs/teleop/",
    )
    args = parser.parse_args()
    cfg = load_config()
    if args.action == "check":
        check(cfg)
        return

    paired = args.action in ("preflight", "teleoperate")
    roles = ["leader", "follower"] if paired else [args.role]
    try:
        with ExitStack() as reserved:
            log = reserved.enter_context(MotionLog().session()) if args.action == "teleoperate" else None
            for role in roles:
                arm = one_arm(cfg, role)
                port = Path(arm.device.port)
                if not port.is_char_device():
                    raise ValueError(f"{role} 未接入，请检查 {arm.device.port}")
                if paired and not calibration_path(arm).is_file():
                    raise ValueError(f"请先校准 {role}，缺少 {calibration_path(arm)}")
                reserved.enter_context(reserve_port(port))

            if paired:
                run_pair(
                    SO101Leader(cfg.teleop),
                    SO101Follower(replace(cfg.robot, cameras={})),
                    cfg.dataset.fps,
                    move=args.action == "teleoperate",
                    watch=args.action == "preflight" and args.watch,
                    log=log,
                )
            else:
                single = one_arm(cfg, args.role)
                check_positions(single)
                if args.action == "calibrate":
                    calibrate(single)
    except KeyboardInterrupt:
        print("操作已中止。")
    except (OSError, EOFError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"{args.action} 已停止。{exc}\n")


if __name__ == "__main__":
    main()
