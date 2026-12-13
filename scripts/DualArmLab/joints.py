# 用途  将 LeRobot 关节名转换为 J1–J6，供终端、面板和日志共用。
# 入口  内部模块，由 so101.py、teleop_guard.py、torque.py 等导入，无需单独运行。
# 帮助  python scripts/DualArmLab/so101.py probe --help
# 示例  joint_label("wrist_flex") 返回 "J4"，不会改动 YAML 或校准文件的键名。
"""Shared SO-101 joint labels. LeRobot keys stay unchanged in every data structure."""

from collections.abc import Mapping

JOINTS = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "wrist_roll": 5,
    "gripper": 6,
}


def joint_label(name: str) -> str:
    """Show just the servo number, preserving unfamiliar keys in diagnostics."""
    if name not in JOINTS:
        return name
    return f"J{JOINTS[name]}"


def joint_values(values: Mapping[str, int | float]) -> str:
    """Format a named register read in physical motor order."""
    return "  |  ".join(f"{joint_label(n)} {values.get(n, '缺失')}" for n in JOINTS)
