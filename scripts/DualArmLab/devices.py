# 用途  读取 SO-101 配置，检查、校准设备，并管理主从遥操。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 入口  so101.py 的设备子命令调用本模块，不直接运行 devices.py。
# 帮助  python scripts/DualArmLab/so101.py check --help
# 示例  python scripts/DualArmLab/so101.py check
# 说明  check 只查看路径。calibrate 写入校准，teleoperate 会使从臂上力运动。
"""SO-101 设备连接与检查。通过 so101.py 按需加载，离线训练无需导入硬件模块。"""

import argparse
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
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
    from .calibration.cameras import local_camera_paths
    from .interface import SO101_CONFIG
    from .joints import joint_label, joint_values
    from .motion_log import MotionLog
    from .teleop_guard import MAX_FPS, read_feedback, read_status, reserve_port, run_pair
else:
    from calibration.cameras import local_camera_paths
    from interface import SO101_CONFIG
    from joints import joint_label, joint_values
    from motion_log import MotionLog
    from teleop_guard import MAX_FPS, read_feedback, read_status, reserve_port, run_pair

CONFIG = SO101_CONFIG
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
    ports = local_camera_paths()
    for name, cam in cfg.robot.cameras.items():
        if ports and name not in ports:
            print(f"{name}  本机单摄配置中未启用")
            continue
        path = Path(ports[name] if ports else cam.index_or_path)
        print(f"{name}  {path} -> {path.resolve() if path.is_char_device() else '未接入'}")
        print(f"  请求 {cam.width}x{cam.height} {cam.fourcc} {cam.fps} FPS")
    print(f"试录数据集 {cfg.dataset.repo_id}  任务 {cfg.dataset.single_task}")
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


@contextmanager
def open_follower(cfg: RecordConfig) -> Iterator[SO101Follower]:
    """回放和推理只占用从臂，不调用可能自动上力的整机 connect()。"""
    arm = one_arm(cfg, "follower")
    if not arm.robot.use_degrees or arm.robot.max_relative_target is None:
        raise ValueError("从臂必须开启角度制并配置六轴限步")
    if not calibration_path(arm).is_file():
        raise ValueError(f"请先校准 follower，缺少 {calibration_path(arm)}")
    with reserve_port(Path(arm.robot.port)):
        follower = SO101Follower(arm.robot)
        try:
            follower.bus.connect()
            yield follower
        finally:
            follower.bus.disconnect(disable_torque=False)


def run(args: argparse.Namespace) -> None:
    """只在检查、校准和遥操作时加载设备和配置。"""
    cfg = load_config()
    paired = args.action in ("preflight", "teleoperate")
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
