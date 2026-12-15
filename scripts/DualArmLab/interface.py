# 用途  核对 V1 数据集元信息，按固定顺序解析 J1–J6 绝对位置请求。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 入口  内部模块，由 so101.py train、replay 和 rollout 调用，无需单独运行。
# 帮助  python scripts/DualArmLab/so101.py replay --help
# 示例  python scripts/DualArmLab/so101.py replay --root ~/data/demo --episode 0
# 说明  示例离线读取第 0 集。J1–J5 用度，J6 用 0–100% 校准开度。
"""DualArmLab V1 的六轴请求与双摄格式。只检查接入条件，不代替逐帧数据质检。"""

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING or __package__:
    from .joints import JOINTS
else:
    from joints import JOINTS

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "DualArmLab"
SO101_CONFIG = CONFIG_DIR / "so101.yaml"
FPS = 30
IMAGE_SHAPE = (480, 640, 3)
VIEWS = ("top", "wrist")
IMAGE_KEYS = tuple(f"observation.images.{name}" for name in VIEWS)
AXES = tuple(f"{name}.pos" for name in JOINTS)
ROBOT_TYPE = "so_follower"
MODEL_INTERFACE = "dualarmlab_interface.json"


def configured_task() -> str:
    """离线工具只读任务描述，不加载串口驱动。"""
    config = yaml.safe_load(SO101_CONFIG.read_text(encoding="utf-8"))
    data = config.get("dataset") if isinstance(config, dict) else None
    task = data.get("single_task") if isinstance(data, dict) else None
    if not isinstance(task, str) or not task.strip():
        raise ValueError("请检查 so101.yaml 的 dataset.single_task")
    return task


def report_tasks(source: str, tasks: list[str]) -> None:
    """区分文件内的实际任务与本机试录配置。历史批次不重命名。"""
    if (
        not isinstance(tasks, list)
        or not tasks
        or any(not isinstance(t, str) or not t.strip() for t in tasks)
    ):
        raise ValueError(f"{source}缺少有效的任务描述")
    print(f"{source}任务  {tasks!r}")
    expected = configured_task()
    if tasks != [expected]:
        print(f"提醒  {source}任务与当前试录配置不同。请核对批次，保留原标签。当前配置  {expected!r}")


def model_interface() -> dict[str, Any]:
    """标准权重的特征形状不含轴序和单位。将本项目约定随模型一同交付。"""
    return {
        "version": "1.0",
        "robot_type": ROBOT_TYPE,
        "fps": FPS,
        "images_rgb_hwc": dict.fromkeys(IMAGE_KEYS, list(IMAGE_SHAPE)),
        "state_and_action_names": list(AXES),
        "units": ["degree"] * 5 + ["percent_open"],
        "action": "absolute_position_before_gripper_and_step_limit",
    }


def action_request(values: Sequence[float]) -> dict[str, float]:
    """外部向量只允许按 V1 顺序提供六维绝对目标。逐台校准范围由执行器复查。"""
    if len(values) != len(JOINTS) or any(type(v) not in (float, int) or not math.isfinite(v) for v in values):
        raise ValueError("动作必须为有限的六维绝对目标")
    if any(abs(v) > 180 for v in values[:5]):
        raise ValueError("J1–J5 超出单圈角度范围")
    if not 0 <= values[5] <= 100:
        raise ValueError("J6 请求开度超出 0–100%")
    return dict(zip(JOINTS, values, strict=True))


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} 须为 JSON 对象")
    return data


def dataset_info(root: Path) -> dict[str, Any]:
    """训练和回放都先检查本地元信息，避免把错序关节或不同频率当作本机示教。"""
    info = read_json(root / "meta/info.json")
    if (
        info.get("codebase_version") != "v3.0"
        or info.get("robot_type") != ROBOT_TYPE
        or info.get("fps") != FPS
    ):
        raise ValueError(f"需要 LeRobotDataset v3.0、{ROBOT_TYPE}、{FPS} Hz")
    for key in ("total_frames", "total_episodes"):
        if type(info.get(key)) is not int or info[key] < 1:
            raise ValueError(f"数据集 {key} 为空或无效")
    features = info.get("features")
    if not isinstance(features, dict):
        raise ValueError("数据集缺少 features")
    for key in ("observation.state", "action"):
        field = features.get(key)
        if (
            not isinstance(field, dict)
            or field.get("dtype") != "float32"
            or field.get("shape") != [6]
            or field.get("names") != list(AXES)
        ):
            raise ValueError(f"{key} 需要 float32[6]，关节顺序为 {', '.join(AXES)}")
    if {key for key in features if key.startswith("observation.images.")} != set(IMAGE_KEYS):
        raise ValueError("需要 top、wrist 两路观测")
    for key in IMAGE_KEYS:
        field = features[key]
        if (
            not isinstance(field, dict)
            or field.get("dtype") not in ("video", "image")
            or field.get("shape") != list(IMAGE_SHAPE)
        ):
            raise ValueError(f"{key} 需要 RGB {IMAGE_SHAPE}")
        if field["dtype"] == "video" and not any((root / "videos" / key).rglob("*.mp4")):
            raise ValueError(f"{key} 没有本地 MP4 文件")
    for file in ("meta/stats.json", "meta/tasks.parquet"):
        if not (root / file).is_file():
            raise ValueError(f"本地数据集缺少 {file}")
    for folder in ("data", "meta/episodes"):
        if not any((root / folder).rglob("*.parquet")):
            raise ValueError(f"本地数据集缺少 {folder} 下的 Parquet 文件")
    return info
