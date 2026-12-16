# 用途  SO-101 设备、遥操、双摄录像、示教回放、ACT 训练与推理。以下命令按需单独运行。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 入口  直接运行本文件，在命令后指定所需的子命令。无参数时显示用法。
# 配置  configs/DualArmLab/ 下的 so101.yaml 定义设备，teleoperate.yaml 管遥操，train_act.yaml 管训练。
# 帮助  python scripts/DualArmLab/so101.py --help
# 示例  python scripts/DualArmLab/so101.py probe --help
# 说明  check、帮助和默认回放、推理不打开设备。带 --execute 的命令会请求控制真机。
#
# 查看配置和设备路径，不打开串口
# python scripts/DualArmLab/so101.py check
# 只读串口检查
# python scripts/DualArmLab/so101.py probe leader
# python scripts/DualArmLab/so101.py probe follower
# python scripts/DualArmLab/so101.py preflight
# python scripts/DualArmLab/so101.py preflight --watch
# 从臂只读位姿。--state 为离线关节角样例，无此参数时默认读从臂一次
# python scripts/DualArmLab/so101.py pose --state 10 -15 20 45 30 50 --json
# 工具偏移拟合与主摄标定核对，交接格式见 docs/DualArmLab/视觉标定与机械臂交接.md
# python scripts/DualArmLab/so101.py calibrate-tcp --help
# python scripts/DualArmLab/so101.py calibration-check --calibration-dir examples/DualArmLab/calibration
# 校准会写舵机和本机校准文件，仅在需要时选择对应的臂
# python scripts/DualArmLab/so101.py calibrate leader
# python scripts/DualArmLab/so101.py calibrate follower
# 真机遥操作，最高 60 Hz，J6 接触后减小闭合量。清空运动范围，Ctrl+C 停止并请求卸力
# python scripts/DualArmLab/so101.py teleoperate
# 日志  ~/dualarmlab-logs/teleop/，每次遥操作按启动时间保存中文摘要、运动明细和原始 JSONL
# 双摄限时录像，不启动机械臂。测速、联动和真机执行见 docs/DualArmLab/运行与联调.md
# python scripts/DualArmLab/so101.py video --seconds 60
# 离线质检、回读、检查训练参数、加载本地 ACT 模型。替换为本机数据集和模型目录。
# python scripts/DualArmLab/so101.py dataset-check --manifest ~/data/qc.json --frames ~/data/frames.csv
# python scripts/DualArmLab/so101.py replay --root ~/data/demo --episode 0
# python scripts/DualArmLab/so101.py train --root ~/data/demo --dry-run
# python scripts/DualArmLab/so101.py rollout --policy ~/models/pretrained_model --device cpu
"""DualArmLab SO-101 设备、位姿与视觉标定、遥操、双摄录像、示教回放和 ACT 训练与推理。"""

import argparse
import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import yaml


def build_parser() -> argparse.ArgumentParser:
    """构造帮助与参数解析器，不读取配置或连接设备。"""
    parser = argparse.ArgumentParser(
        prog="so101.py",
        description=__doc__,
        allow_abbrev=False,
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
            allow_abbrev=False,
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
    pose = command(
        "pose",
        "默认只读从臂一次，输出底座系工具位姿。不给舵机写指令，不打开相机。",
        " --state 10 -15 20 45 30 50 --json",
    )
    source = pose.add_mutually_exclusive_group()
    source.add_argument("--watch", action="store_true", help="连续只读从臂，Ctrl+C 退出")
    source.add_argument("--state", type=float, nargs=6, metavar="Q", help="离线 J1–J5 度、J6 开度百分比")
    source.add_argument("--motion-log", type=Path, help="离线读取本机运动 JSONL 的从臂实测值")
    pose.add_argument("--seq", type=int, help="只取运动日志中指定的 seq")
    pose.add_argument("--tcp", type=Path, help="显式使用 calibrate-tcp 导出的探针或夹持中心偏移 YAML")
    pose.add_argument("--json", action="store_true", help="每帧一行 JSON，矩阵平移以米为单位")

    tcp = command(
        "calibrate-tcp",
        "同一固定点多姿态拟合工具偏移。仅 --collect 只读串口，永不改写舵机校准。",
        " --samples examples/DualArmLab/calibration/pivot.jsonl --kind probe",
    )
    method = tcp.add_mutually_exclusive_group(required=True)
    method.add_argument("--samples", type=Path, help="离线读取同一点的多行 pose --json 记录")
    method.add_argument("--collect", action="store_true", help="交互只读从臂，静止后按回车采样")
    tcp.add_argument(
        "--kind", choices=("probe", "tcp"), required=True, help="探针尖端 probe 或固定开度夹持中心 tcp"
    )
    tcp.add_argument("--output", type=Path, help="另存偏移 YAML，禁止覆盖。默认仅打印")
    tcp.add_argument(
        "--opening-tolerance", type=float, default=2.0, help="相对标定开度的容差，默认 2 个百分点"
    )
    tcp.add_argument("--max-error-mm", type=float, help="固定点最大残差上限，超出不保存")

    geometry = command(
        "calibration-check",
        "离线检查标定文件、主摄投影和独立点误差，不打开设备。",
        " --calibration-dir examples/DualArmLab/calibration",
    )
    geometry.add_argument("--calibration-dir", type=Path, help="版本目录，默认 ~/dualarmlab-calibration/C01")
    geometry.add_argument(
        "--pixel", type=float, nargs=2, metavar=("U", "V"), help="主摄原图像素，须给出 --height-mm"
    )
    geometry.add_argument(
        "--image-wh",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        help="主摄原图宽高，非 640×480 的像素和验证批次必填",
    )
    geometry.add_argument("--height-mm", type=float, help="目标平面沿桌面法向的高度（毫米）")
    geometry.add_argument(
        "--validation", type=Path, help="独立验证 CSV，默认读取版本目录内存在的 validation.csv"
    )
    geometry.add_argument(
        "--max-error-mm", type=float, help="验证点最大 XY 误差，板点模式为最大三维残差，超出退出码为 1"
    )
    geometry.add_argument("--board-pairs", type=Path, help="独立模式，仅从同名点 CSV 拟合 T_base_board")
    geometry.add_argument("--json", action="store_true", help="输出 JSON 及逐点结果")
    command(
        "teleoperate",
        "检查通过后原位上力，最高 60 Hz。J1–J5 默认直接跟随，J6 检测接触后减小闭合量，手柄回松释放。"
        "起始偏差可能引起快速运动。"
        "执行前支撑从臂并远离运动范围，Ctrl+C 停止并请求卸力。"
        "逐帧记录从臂 J1–J6 的电流、负载和状态码。中文摘要、运动明细和原始日志自动保存到 ~/dualarmlab-logs/teleop/",
    )
    video = command("video", "双摄独立录像或测速。默认不启动机械臂。", " --seconds 60")
    video.add_argument("--no-preview", action="store_true", help="不打开预览窗口")
    video.add_argument("--teleop", action="store_true", help="录像就绪后等待终端手动确认，再启动真实遥操")
    video.add_argument(
        "--measure-only", action="store_true", help="只测新帧，保存时间戳并输出统计，不编码视频"
    )
    video.add_argument("--seconds", type=int, help="录像或测速秒数，最少 3 秒，不与 --teleop 同用")
    video.add_argument("--report", type=Path, help="只分析已有双摄目录中的时间戳，不打开设备")
    video.add_argument("--motion-log", type=Path, help="配合 --report 统计同次遥操 JSONL 的配对情况")

    check = command(
        "dataset-check",
        "离线核对 ACT 阶段、来源、划分、裁剪和动作窗口。只读本地索引，不打开设备。",
        " --manifest ~/data/qc.json --frames ~/data/frames.csv",
    )
    check.add_argument("--manifest", type=Path, required=True, help="原始轨迹及派生集清单 JSON")
    check.add_argument("--frames", type=Path, required=True, help="裁剪后的逐帧来源映射 CSV")
    check.add_argument(
        "--dataset",
        nargs=2,
        action="append",
        metavar=("ID", "DIR"),
        help="直接核对派生数据集 ID 和本地 LeRobot v3 根目录，可重复指定",
    )
    check.add_argument("--chunk-size", type=int, help="ACT 动作窗口长度，默认取 train_act.yaml")
    check.add_argument("--json", action="store_true", help="向标准输出打印 JSON 报告")

    train = command(
        "train", "使用本地标准数据和 LeRobot 原生训练程序训练 ACT。", " --root ~/data/demo --dry-run"
    )
    train.add_argument("--root", type=Path, required=True, help="本地 LeRobotDataset 根目录")
    train.add_argument("--output-dir", type=Path, help="新训练目录，默认在 ~/dualarmlab-models/ 下按时间创建")
    train.add_argument("--steps", type=int, help="覆盖 train_act.yaml 中的优化步数")
    train.add_argument("--batch-size", type=int, help="每批样本数")
    train.add_argument("--num-workers", type=int, help="数据读取子进程数，设 0 时只用主进程")
    train.add_argument("--device", choices=("cpu", "cuda"), help="覆盖训练设备")
    train.add_argument("--dry-run", action="store_true", help="检查数据集元信息和训练参数，打印命令后退出")

    replay = command("replay", "默认离线回读指定集，逐帧检查六轴请求。", " --root ~/data/demo --episode 0")
    replay.add_argument("--root", type=Path, required=True, help="本地 LeRobotDataset 根目录")
    replay.add_argument("--episode", type=int, required=True, help="从 0 开始的示教编号，只回放这一集")
    rollout = command(
        "rollout", "默认用合成输入验证本地 ACT 模型和处理器。", " --policy ~/models/pretrained_model"
    )
    rollout.add_argument("--policy", type=Path, required=True, help="本地 pretrained_model 目录")
    rollout.add_argument("--device", choices=("cpu", "cuda"), default="cuda", help="默认 cuda")
    rollout.add_argument("--samples", type=int, default=1, help="离线预热后推理次数，默认 1 次")
    rollout.add_argument("--seconds", type=int, help="真机执行的最长秒数，仅 --execute 时必填")
    for sub in (replay, rollout):
        sub.add_argument(
            "--execute", action="store_true", help="终端二次确认后启动真机，Ctrl+C 停止并请求卸力"
        )
    return parser


def main(argv: list[str] | None = None) -> None:
    """先解析参数，再按命令加载依赖。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.action in ("pose", "calibrate-tcp"):
            if args.action == "pose" and args.seq is not None and (not args.motion_log or args.seq < 1):
                parser.error("--seq 必须为正整数且需同时指定 --motion-log")
            if TYPE_CHECKING or __package__:
                from . import pose
            else:
                import pose
            pose.run(args)
        elif args.action == "calibration-check":
            if TYPE_CHECKING or __package__:
                from . import calibration_check
            else:
                import calibration_check
            calibration_check.run(args)
        elif args.action == "video":
            if args.report:
                if args.teleop or args.measure_only or args.seconds is not None or args.no_preview:
                    parser.error("--report 仅可配合 --motion-log")
                if TYPE_CHECKING or __package__:
                    from .video_stats import report
                else:
                    from video_stats import report
                report(args.report.expanduser(), args.motion_log.expanduser() if args.motion_log else None)
                return
            if args.motion_log:
                parser.error("--motion-log 需同时指定 --report")
            if args.teleop and (args.measure_only or args.seconds is not None):
                parser.error("--teleop 需要持续录像，不能与 --measure-only 或 --seconds 同用")
            if args.seconds is not None and args.seconds < 3:
                parser.error("--seconds 至少为 3 秒")
            if TYPE_CHECKING or __package__:
                from . import record_video
            else:
                import record_video
            record_video.run(args)
        elif args.action == "dataset-check":
            if TYPE_CHECKING or __package__:
                from . import dataset_check
            else:
                import dataset_check
            dataset_check.run(args)
        elif args.action == "train":
            if TYPE_CHECKING or __package__:
                from . import training
            else:
                import training
            training.run(args)
        elif args.action in ("replay", "rollout"):
            if args.action == "rollout" and args.samples < 1:
                parser.error("--samples 应为正整数")
            if args.action == "rollout" and (
                args.execute != (args.seconds is not None) or args.execute and args.seconds <= 0
            ):
                parser.error("真机 rollout 必须同时提供 --execute 和正整数 --seconds")
            if __name__ == "__main__":
                # 本地缺文件时，禁止原生数据集读取器退回 Hub 补下载。只改变本次命令的进程环境。
                os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
            if TYPE_CHECKING or __package__:
                from . import rollout
            else:
                import rollout
            rollout.run(args)
        else:
            if TYPE_CHECKING or __package__:
                from . import devices
            else:
                import devices
            devices.run(args)
    except KeyboardInterrupt:
        if args.action != "pose" or not args.json:
            print("操作已中止。")
    except (OSError, EOFError, ValueError, RuntimeError, subprocess.TimeoutExpired, yaml.YAMLError) as exc:
        parser.exit(1, f"{args.action} 已停止。{exc}\n")


if __name__ == "__main__":
    main()
