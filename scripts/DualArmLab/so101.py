# 用途  检查 SO-101 设备、校准单臂、对齐并遥操作。以下命令按需单独运行。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 配置  configs/DualArmLab/so101.yaml 定义设备，teleoperate.yaml 单独配置纯遥操频率和限步。
# 帮助  python scripts/DualArmLab/so101.py --help
# 示例  python scripts/DualArmLab/so101.py probe --help
#
# 查看配置和设备路径，不打开串口
# python scripts/DualArmLab/so101.py check
# 只读串口检查
# python scripts/DualArmLab/so101.py probe leader
# python scripts/DualArmLab/so101.py probe follower
# python scripts/DualArmLab/so101.py preflight
# python scripts/DualArmLab/so101.py preflight --watch
# 校准会写舵机和本机校准文件，仅在需要时选择对应的臂
# python scripts/DualArmLab/so101.py calibrate leader
# python scripts/DualArmLab/so101.py calibrate follower
# 真机遥操作，最高 60 Hz，J6 接触后减小闭合量。清空运动范围，Ctrl+C 停止并请求卸力
# python scripts/DualArmLab/so101.py teleoperate
# 日志  ~/dualarmlab-logs/teleop/，每次遥操作按启动时间保存中文摘要、运动明细和原始 JSONL
"""DualArmLab SO-101 设备检查、单臂校准与无视觉遥操作。"""

import argparse
import subprocess
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import draccus
import yaml

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.scripts.lerobot_calibrate import CalibrateConfig, calibrate
from lerobot.scripts.lerobot_record import RecordConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS, TELEOPERATORS

if TYPE_CHECKING or __package__:
    from .joints import joint_label, joint_values
    from .motion_log import MotionLog
    from .teleop_guard import MAX_FPS, read_feedback, read_status, reserve_port, run_pair
else:
    from joints import joint_label, joint_values
    from motion_log import MotionLog
    from teleop_guard import MAX_FPS, read_feedback, read_status, reserve_port, run_pair

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "DualArmLab" / "so101.yaml"
TELEOP_CONFIG = CONFIG.with_name("teleoperate.yaml")


def load_teleop_settings(path: Path = TELEOP_CONFIG) -> tuple[int, dict[str, float] | None]:
    """Require an explicit step setting so an incomplete file cannot silently disable limiting."""
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict) or set(settings) != {"fps", "max_relative_target"}:
        raise ValueError(f"{path.name} 必须明确指定 fps 和 max_relative_target")
    fps, caps = settings["fps"], settings["max_relative_target"]
    if type(fps) is not int or not 1 <= fps <= MAX_FPS:
        raise ValueError(f"遥操频率必须为 1–{MAX_FPS} 的整数")
    if caps is not None and not isinstance(caps, dict):
        raise ValueError("遥操 max_relative_target 应为 null 或六轴字典")
    return fps, caps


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
    fps, caps = load_teleop_settings()
    mode = "无逐帧限步" if caps is None else "启用逐帧限步"
    print(f"无视觉遥操原位上力后立即跟随，最高 {fps} Hz，{mode}，J6 接触保持，配置 {TELEOP_CONFIG}")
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


def check_positions(arm: CalibrateConfig, *, show_feedback: bool = False) -> None:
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
        if show_feedback and arm.robot is not None:
            # 型号和固件用于核对状态位定义。额外查询只在只读 probe 中执行。
            try:
                model, major, minor, torque, temperature = (
                    bus.sync_read(key, motors=["gripper"], normalize=False, num_retry=1)["gripper"]
                    for key in (
                        "Model_Number",
                        "Firmware_Major_Version",
                        "Firmware_Minor_Version",
                        "Torque_Enable",
                        "Present_Temperature",
                    )
                )
                print(f"J6 型号编号 {model}  固件 {major}.{minor}  力矩开关 {torque}  温度原值 {temperature}")
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                print(f"J6 附加信息读取失败，继续核对状态码。{exc}")
            status = read_status(bus, "从臂")
            current, load = read_feedback(bus)
            print("从臂反馈（仅查询，不改变力矩）")
            for name in bus.motors:
                print(
                    f"{joint_label(name)}  状态码 {status[name]}  |  电流原值 {current[name]:>5}  |  "
                    f"负载原值 {load[name]:>5}"
                )
    finally:
        # LeRobot 的默认断开行为会关闭力矩，检查阶段必须显式禁用该行为。
        bus.disconnect(disable_torque=False)


def build_parser() -> argparse.ArgumentParser:
    """构造帮助与参数解析器，不读取配置或连接设备。"""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "在仓库根目录激活 dualarmlab 后，按需选择一条命令\n"
            "  python scripts/DualArmLab/so101.py check\n"
            "  python scripts/DualArmLab/so101.py probe leader\n"
            "  python scripts/DualArmLab/so101.py preflight --watch\n\n"
            "在子命令后加 --help 查看参数和操作影响，例如\n"
            "  python scripts/DualArmLab/so101.py teleoperate --help"
        ),
    )
    commands = parser.add_subparsers(dest="action", required=True)

    def command(name: str, description: str, example: str = "") -> argparse.ArgumentParser:
        return commands.add_parser(
            name,
            help=description,
            description=description,
            epilog=f"示例  python scripts/DualArmLab/so101.py {name}{example}",
        )

    command("check", "查看 YAML、设备路径和校准文件是否存在，不打开设备。")
    probe = command(
        "probe", "只读 J1–J6 位置。从臂另查 J6 型号、固件及六轴状态码、电流和负载原值。", " follower"
    )
    calibrate = command("calibrate", "交互校准一条臂，会写入舵机和本地校准文件。", " follower")
    for sub in (probe, calibrate):
        sub.add_argument("role", choices=("leader", "follower"), help="leader 主臂，follower 从臂")
    preflight = command("preflight", "只读比对两臂姿态、舵机校准和目标范围，不启动力矩。", " --watch")
    preflight.add_argument("--watch", action="store_true", help="只读显示未对齐的关节，最多 45 秒")
    command(
        "teleoperate",
        "检查通过后原位上力，最高 60 Hz。J1–J5 默认直接跟随，J6 检测接触后减小闭合量，手柄回松释放。"
        "起始偏差可能引起快速运动。"
        "执行前支撑从臂并远离运动范围，Ctrl+C 停止并请求卸力。"
        "逐帧记录从臂 J1–J6 的电流、负载和状态码。中文摘要、运动明细和原始日志自动保存到 ~/dualarmlab-logs/teleop/",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """选择检查、校准或遥操作。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config()
    paired = args.action in ("preflight", "teleoperate")
    try:
        if args.action == "check":
            check(cfg)
            return
        roles = ["leader", "follower"] if paired else [args.role]
        with ExitStack() as reserved:
            if paired:
                fps, caps = load_teleop_settings()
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
                    SO101Follower(replace(cfg.robot, cameras={}, max_relative_target=caps)),
                    fps,
                    move=args.action == "teleoperate",
                    watch=args.action == "preflight" and args.watch,
                    log=log,
                )
            else:
                single = one_arm(cfg, args.role)
                check_positions(single, show_feedback=args.action == "probe")
                if args.action == "calibrate":
                    calibrate(single)
    except KeyboardInterrupt:
        print("操作已中止。")
    except (OSError, EOFError, ValueError, RuntimeError, subprocess.TimeoutExpired, yaml.YAMLError) as exc:
        parser.exit(1, f"{args.action} 已停止。{exc}\n")


if __name__ == "__main__":
    main()
