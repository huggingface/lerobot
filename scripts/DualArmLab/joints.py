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
