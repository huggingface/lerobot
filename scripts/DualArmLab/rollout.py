# 用途  离线回读一集 LeRobot 示教，或加载本地 ACT 权重与处理器检查推理。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 入口  通过 so101.py replay 或 rollout 调用，无需直接运行本文件。
# 帮助  python scripts/DualArmLab/so101.py replay --help
# 帮助  python scripts/DualArmLab/so101.py rollout --help
# 示例  python scripts/DualArmLab/so101.py replay --root ~/data/demo --episode 0
# 示例  python scripts/DualArmLab/so101.py rollout --policy ~/models/pretrained_model --device cpu
# 说明  示例均不打开设备。替换为真实目录。--execute 会请求真机控制权，需在终端单独确认。
"""LeRobot 原生数据回读与 ACT 推理。检查通过且显式确认后才将请求交给统一执行器。"""

from __future__ import annotations

import argparse
import math
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from lerobot.cameras.opencv import OpenCVCamera
    from lerobot.inference.sync import SyncInferenceEngine

if TYPE_CHECKING or __package__:
    from .interface import (
        AXES,
        FPS,
        IMAGE_KEYS,
        IMAGE_SHAPE,
        MODEL_INTERFACE,
        ROBOT_TYPE,
        action_request,
        configured_task,
        dataset_info,
        model_interface,
        read_json,
        report_tasks,
    )
else:
    from interface import (
        AXES,
        FPS,
        IMAGE_KEYS,
        IMAGE_SHAPE,
        MODEL_INTERFACE,
        ROBOT_TYPE,
        action_request,
        configured_task,
        dataset_info,
        model_interface,
        read_json,
        report_tasks,
    )


def load_episode(root: Path, episode: int) -> list[dict[str, float]]:
    """一次性读取和校验全部请求，避免上力后解码或读盘。"""
    info = dataset_info(root)
    if not 0 <= episode < info["total_episodes"]:
        raise ValueError(f"示教编号应在 0–{info['total_episodes'] - 1} 之间")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(
        repo_id=f"local/{root.name}",
        root=root,
        episodes=[episode],
        download_videos=False,
        video_backend="pyav",
    )
    episode_meta = dataset.meta.episodes[episode]
    report_tasks(f"第 {episode} 集", episode_meta.get("tasks", []))
    rows = dataset.select_columns(["action", "frame_index", "episode_index", "timestamp"])
    if not len(rows) or len(rows) != episode_meta["length"]:
        raise ValueError("示教为空或帧数与元信息不符")
    actions = []
    for i, row in enumerate(rows):
        if (
            int(row["episode_index"]) != episode
            or int(row["frame_index"]) != i
            or not math.isclose(float(row["timestamp"]), i / FPS, abs_tol=1e-4)
        ):
            raise ValueError(f"第 {i} 帧的示教编号、帧号或采样时间不符")
        try:
            actions.append(action_request(row["action"].tolist()))
        except ValueError as exc:
            raise ValueError(f"第 {i} 帧无效，{exc}") from exc
    return actions


def load_policy(path: Path, device: str) -> SyncInferenceEngine:
    """加载完整处理器链和指定设备，避免重新下载骨干权重。"""
    metadata = read_json(path / "config.json")
    if metadata.get("type") != "act":
        raise ValueError("只支持本地 ACT 的 pretrained_model 目录")
    for name in ("model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
        if not (path / name).is_file():
            raise ValueError(f"缺少 {name}，请复制完整的 pretrained_model 目录")

    contract = path / MODEL_INTERFACE
    task = configured_task()
    if contract.is_file():
        description = read_json(contract)
        tasks = description.pop("training_tasks", None)
        if description != model_interface():
            raise ValueError("模型接口与 DualArmLab V1 不符，请核对轴序、单位、动作语义和采样率")
        if tasks is not None:
            report_tasks("模型训练集", tasks)
            if len(tasks) == 1:
                task = tasks[0]
        else:
            print("旧接口说明未记录训练任务，请核对批次。")
    else:
        print("原生模型未附 DualArmLab 接口说明，无法自动确认训练任务、关节顺序、单位与采样率。")
    for processor in ("policy_preprocessor", "policy_postprocessor"):
        for step in read_json(path / f"{processor}.json").get("steps", []):
            state_file = step.get("state_file")
            if state_file and not (path / state_file).is_file():
                raise ValueError(f"缺少处理器状态 {state_file}，请复制完整的 pretrained_model 目录")

    import torch

    from lerobot.inference.sync import SyncInferenceEngine
    from lerobot.policies.act import ACTConfig, ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前环境没有可用的 CUDA，可用 --device cpu 做离线检查")
    cfg = ACTConfig.from_pretrained(path, local_files_only=True, cli_overrides=[f"--device={device}"])
    inputs = {key: tuple(feature.shape) for key, feature in (cfg.input_features or {}).items()}
    outputs = {key: tuple(feature.shape) for key, feature in (cfg.output_features or {}).items()}
    height, width, channels = IMAGE_SHAPE
    expected = {"observation.state": (6,), **dict.fromkeys(IMAGE_KEYS, (channels, height, width))}
    if inputs != expected or outputs != {"action": (6,)}:
        raise ValueError("ACT 输入输出须为 top、wrist 双摄和六维状态、六维动作")
    cfg.pretrained_backbone_weights = None
    if cfg.n_action_steps != 1:
        print(f"载入的 n_action_steps 为 {cfg.n_action_steps}，本次每步重新观测，仅执行动作块首步。")
        cfg.n_action_steps = 1
    policy = ACTPolicy.from_pretrained(path, config=cfg, local_files_only=True, strict=True)
    before, after = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=path,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    return SyncInferenceEngine(
        policy=policy,
        preprocessor=before,
        postprocessor=after,
        dataset_features={},
        ordered_action_keys=list(AXES),
        task=task,
        device=device,
        robot_type=ROBOT_TYPE,
    )


def predict(engine: SyncInferenceEngine, frame: dict[str, np.ndarray]) -> list[float]:
    """以去归一化后的物理量返回动作，不向硬件传递张量。"""
    result = engine.get_action(frame)
    if getattr(result, "shape", None) != (6,):
        raise RuntimeError("ACT 未返回一条六维动作")
    vector = result.tolist()
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("ACT 出现非有限输出")
    return vector


def smoke_test(engine: SyncInferenceEngine, samples: int) -> None:
    """排除首轮冷启动开销，检查图像布局、处理器与权重能否一起工作。"""
    frame: dict[str, np.ndarray] = {key: np.zeros(IMAGE_SHAPE, dtype=np.uint8) for key in IMAGE_KEYS}
    frame["observation.state"] = np.zeros(6, dtype=np.float32)
    engine.reset()
    predict(engine, frame)
    times = []
    for _ in range(samples):
        start = time.perf_counter()
        predict(engine, frame)
        times.append((time.perf_counter() - start) * 1000)
    engine.reset()
    print(
        f"ACT 合成输入通过，输出 6 维。预热后 {samples} 次，"
        f"中位 {np.median(times):.1f} / P95 {np.percentile(times, 95):.1f} / 最大 {max(times):.1f} ms。"
        "未评估任务成功率。"
    )


@dataclass(frozen=True)
class Prediction:
    action: dict[str, float]
    top_ns: int
    wrist_ns: int
    state_ns: int


class PolicyRequests:
    """最多一个在途推理。只有主线程读写设备，工作线程只接收观测快照。"""

    def __init__(
        self,
        engine: SyncInferenceEngine,
        cameras: dict[str, OpenCVCamera],
        worker: ThreadPoolExecutor,
        max_age_s: float,
    ) -> None:
        self.engine = engine
        self.cameras = cameras
        self.worker = worker
        self.max_age_s = max_age_s
        self.latest: Prediction | None = None
        self.pending: Future[Prediction] | None = None

    def _submit(self, state: list[float], state_ns: int) -> Future[Prediction]:
        frame = {"observation.state": np.asarray(state, dtype=np.float32)}
        stamps = {}
        for name in ("top", "wrist"):
            camera = self.cameras[name]
            with camera.frame_lock:
                stamp, image = camera.latest_timestamp, camera.latest_frame
            if stamp is None or image is None or image.shape != IMAGE_SHAPE or image.dtype != np.uint8:
                raise RuntimeError(f"{name} 缺帧或图像格式不符")
            stamps[name] = round(stamp * 1e9)
            frame[f"observation.images.{name}"] = image
        self._fresh(min(state_ns, *stamps.values()))

        def infer() -> Prediction:
            return Prediction(
                action_request(predict(self.engine, frame)), stamps["top"], stamps["wrist"], state_ns
            )

        return self.worker.submit(infer)

    def _fresh(self, stamp_ns: int) -> None:
        if not 0 <= time.perf_counter_ns() - stamp_ns <= self.max_age_s * 1e9:
            raise RuntimeError("ACT 观测或推理结果已过期，停止执行")

    def first_request(self, state: list[float]) -> dict[str, float]:
        # 首次真实观测推理在上力前完成，禁止把合成输入的输出送给从臂。
        try:
            self.latest = self._submit(state, time.perf_counter_ns()).result(timeout=self.max_age_s)
        except TimeoutError as exc:
            raise RuntimeError("首次 ACT 推理超时，未启动力矩") from exc
        return self.current(state, {}, update=False)

    def current(self, state: list[float], trace: dict[str, object], *, update: bool) -> dict[str, float]:
        if update:
            if self.pending is not None and self.pending.done():
                self.latest = self.pending.result()
                self.pending = None
            if self.pending is None:
                state_ns = trace["t_state_ns"]
                if not isinstance(state_ns, int):
                    raise ValueError("缺少状态采样时间")
                self.pending = self._submit(state, state_ns)
        if self.latest is None:
            raise RuntimeError("ACT 尚未就绪")
        prediction = self.latest
        self._fresh(min(prediction.top_ns, prediction.wrist_ns, prediction.state_ns))
        trace.update(
            policy_state_ns=prediction.state_ns, top_ns=prediction.top_ns, wrist_ns=prediction.wrist_ns
        )
        return prediction.action


def _execute(
    args: argparse.Namespace,
    *,
    actions: list[dict[str, float]] | None = None,
    engine: SyncInferenceEngine | None = None,
) -> None:
    if not sys.stdin.isatty():
        raise ValueError("--execute 必须在交互终端中确认")
    print("真机将按 J1–J5 度、J6 开度 0–100% 执行绝对位置请求。请核实数据单位、顺序和起姿。")
    print("支撑好从臂，清空运动范围，手离开夹口。Ctrl+C 停止并请求卸力。")
    label = f"第 {args.episode} 集" if actions is not None else f"ACT 最长 {args.seconds} 秒"
    if input(f"确认执行 {label} 请键入 {args.action} 并回车，其他输入取消 > ").strip() != args.action:
        print("已取消，未打开设备。")
        return
    if TYPE_CHECKING or __package__:
        from . import devices, executor, record_video
        from .motion_log import MotionLog
        from .teleop_guard import MAX_SAMPLE_AGE_S
    else:
        import devices
        import executor
        import record_video
        from motion_log import MotionLog
        from teleop_guard import MAX_SAMPLE_AGE_S

    cfg = devices.load_config()
    with ExitStack() as stack:
        policy = None
        if engine is not None:
            specs = record_video.camera_specs(devices.CONFIG)
            if any((c.height, c.width, c.fps) != (*IMAGE_SHAPE[:2], FPS) for c in specs.values()):
                raise ValueError("ACT 需要 640×480、30 FPS 双摄")
            cameras = stack.enter_context(record_video.open_cameras(specs))
            worker = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="act"))
            policy = PolicyRequests(engine, cameras, worker, MAX_SAMPLE_AGE_S)
        log = stack.enter_context(MotionLog(args.action).session())
        follower = stack.enter_context(devices.open_follower(cfg))
        executor.run_automatic(
            follower, log, actions=actions, policy=policy, seconds=getattr(args, "seconds", None)
        )


def run(args: argparse.Namespace) -> None:
    if args.action == "replay":
        actions = load_episode(args.root.expanduser().resolve(), args.episode)
        print(
            f"第 {args.episode} 集已回读，{len(actions)} 帧，{FPS} Hz，计划时长 {len(actions) / FPS:.2f} 秒。"
        )
        print("首帧目标  " + "  ".join(f"{name} {value:.2f}" for name, value in actions[0].items()))
        if args.execute:
            _execute(args, actions=actions)
    else:
        engine = load_policy(args.policy.expanduser().resolve(), args.device)
        engine.start()
        try:
            smoke_test(engine, args.samples)
            if args.execute:
                _execute(args, engine=engine)
        finally:
            engine.stop()
    if not args.execute:
        print("离线检查结束，未打开串口或相机。")
