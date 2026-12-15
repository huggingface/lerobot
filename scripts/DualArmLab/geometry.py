# 用途  统一底座、工具、标定板和相机之间的刚体变换，拟合探针偏移及板位姿。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 入口  由 so101.py 的 pose、calibrate-tcp 和 calibration-check 调用，也可作为纯计算模块导入。
# 帮助  python scripts/DualArmLab/so101.py calibration-check --help
# 示例  python scripts/DualArmLab/so101.py calibration-check --board-pairs examples/DualArmLab/calibration/board_pairs.csv
# 说明  不访问设备。T_A_B 左乘 B 系齐次列向量得到 A 系坐标，矩阵平移使用米。
"""SO-101 几何接口。相机组与机械臂组共用，独立于串口、相机和运动控制。"""

import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

BASE = "base_link"
TOOL = "gripper_frame_link"
VERSION = 1


def read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.expanduser().read_text(encoding="utf-8"))
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != VERSION:
        raise ValueError(f"{path.name} 应为 version={VERSION} 的 YAML 映射")
    return data


def numbers(value: object, shape: tuple[int, ...], name: str) -> np.ndarray:
    """拒绝缺项、布尔值、数字字符串和非有限值，避免把坏数据默认为零。"""
    try:
        array = np.asarray(value, dtype=object)
        valid = array.shape == shape and all(
            type(x) in (int, float) or isinstance(x, (np.integer, np.floating)) for x in array.flat
        )
        if valid:
            result = array.astype(np.float64)
            if np.isfinite(result).all():
                return result
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError(f"{name} 应为形状 {shape} 的有限数值")


def transform(value: object, name: str) -> np.ndarray:
    """验证 SE(3)，拒绝缩放、镜像和错误的齐次行。"""
    matrix = numbers(value, (4, 4), name)
    rotation = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
        or not math.isclose(float(np.linalg.det(rotation)), 1, abs_tol=1e-5)
    ):
        raise ValueError(f"{name} 必须为 4×4 刚体变换，旋转正交且行列式为 +1")
    return matrix


def residuals(delta_m: np.ndarray) -> dict[str, Any]:
    distances = np.linalg.norm(delta_m, axis=1) * 1000
    return {
        "count": len(distances),
        "errors_mm": distances.tolist(),
        "rms_mm": float(np.sqrt(np.mean(distances**2))),
        "max_mm": float(distances.max()),
    }


def fit_pivot(poses: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """同一物理点、多种朝向。求工具系平移和底座系固定点，保留 tool 的坐标轴。"""
    if len(poses) < 3:
        raise ValueError("固定点标定至少需要 3 个姿态，建议沿不同轴转动并采集 6–10 次")
    frames = np.stack([transform(t, "T_base_tool") for t in poses])
    # R_i @ offset + t_i = pivot。只改变末端位置或绕同一根轴转动会导致欠约束。
    lhs = np.hstack((frames[:, :3, :3].reshape(-1, 3), -np.tile(np.eye(3), (len(frames), 1))))
    solution, _, rank, singular = np.linalg.lstsq(lhs, -frames[:, :3, 3].reshape(-1), rcond=None)
    if rank < 6 or singular[0] / singular[-1] > 1000:
        raise ValueError("姿态退化或旋转跨度太小。保持同一点，换不同旋转轴后再采样")
    offset = np.eye(4)
    offset[:3, 3] = solution[:3]
    pivot = solution[3:]
    stats = residuals((frames @ offset)[:, :3, 3] - pivot)
    stats["condition_number"] = float(singular[0] / singular[-1])
    return offset, pivot, stats


def fit_board(board_m: np.ndarray, base_m: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """由同序对应点做无缩放的刚体拟合。平面板允许秩为 2，点序和法向仍须实物核对。"""
    if len(board_m) < 3:
        raise ValueError("至少需要 3 对不共线的标定板点")
    shape = (len(board_m), 3)
    board = numbers(board_m, shape, "board_m")
    base = numbers(base_m, shape, "base_m")
    x, y = board - board.mean(axis=0), base - base.mean(axis=0)
    u, s, vt = np.linalg.svd(x.T @ y)
    if s[0] == 0 or s[1] < 1e-6 * s[0]:
        raise ValueError("标定板对应点共线或过于集中，无法确定板位姿")
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1, 1, sign]) @ u.T
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = base.mean(axis=0) - rotation @ board.mean(axis=0)
    return matrix, residuals(board @ rotation.T + matrix[:3, 3] - base)


def base_from_camera(t_base_board: object, t_camera_board: object) -> np.ndarray:
    """solvePnP 的物点若在板坐标系，得到的板到相机变换须先求逆。"""
    return transform(t_base_board, "T_base_board") @ np.linalg.inv(
        transform(t_camera_board, "T_camera_board")
    )


def base_from_wrist(t_base_tool: object, t_tool_wrist: object) -> np.ndarray:
    """预留腕摄接口。调用者先将工具姿态与腕摄图像配对，不能用开度修正后的夹持中心。"""
    return transform(t_base_tool, "T_base_tool") @ transform(t_tool_wrist, "T_tool_wrist")
