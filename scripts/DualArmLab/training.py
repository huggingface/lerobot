# 用途  读取 train_act.yaml，检查本地双摄数据并调用本仓库的 LeRobot ACT 训练。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 入口  通过 so101.py train 启动，本文件无需直接运行。
# 帮助  python scripts/DualArmLab/so101.py train --help
# 示例  python scripts/DualArmLab/so101.py train --root ~/data/demo --dry-run
# 说明  把 ~/data/demo 换成训练集目录。去掉 --dry-run 才训练，默认不上传。
"""本地 ACT 训练入口。仅组织配置，数据读取、损失、优化器和 checkpoint 由 LeRobot 负责。"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING or __package__:
    from .interface import CONFIG_DIR, MODEL_INTERFACE, dataset_info, model_interface, report_tasks
else:
    from interface import CONFIG_DIR, MODEL_INTERFACE, dataset_info, model_interface, report_tasks

CONFIG = CONFIG_DIR / "train_act.yaml"


def train_command(args: argparse.Namespace, path: Path = CONFIG) -> tuple[list[str], Path, str, list[str]]:
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    integers = {"steps", "batch_size", "save_freq", "log_freq", "chunk_size", "n_action_steps", "num_workers"}
    if not isinstance(settings, dict) or set(settings) != integers | {
        "device",
        "pretrained_backbone_weights",
    }:
        raise ValueError(f"请检查 {path.name} 的训练配置字段")
    for key in ("steps", "batch_size", "device", "num_workers"):
        if (override := getattr(args, key)) is not None:
            settings[key] = override
    for key in integers:
        if type(settings[key]) is not int or settings[key] < (0 if key == "num_workers" else 1):
            raise ValueError(f"训练参数 {key} 无效")
    if settings["device"] not in ("cpu", "cuda"):
        raise ValueError("训练设备应为 cpu 或 cuda")
    if settings["n_action_steps"] > settings["chunk_size"]:
        raise ValueError("n_action_steps 不能超过 chunk_size")
    weights = settings["pretrained_backbone_weights"]
    if weights not in (None, "ResNet18_Weights.IMAGENET1K_V1"):
        raise ValueError("请核对 ResNet18 的预训练权重名称")
    root = args.root.expanduser().resolve()
    info = dataset_info(root)
    if settings["batch_size"] > info["total_frames"]:
        raise ValueError("batch_size 大于数据集总帧数")
    out = args.output_dir or Path.home() / "dualarmlab-models" / datetime.now().strftime("act_%Y%m%d_%H%M%S")
    out = out.expanduser().resolve()
    if out.exists() or out.is_relative_to(root):
        raise ValueError(f"请在数据集之外指定尚不存在的输出目录，当前为 {out}")
    from lerobot.datasets.io_utils import load_tasks

    tasks = load_tasks(root).index.tolist()
    report_tasks("训练集", tasks)
    print(f"本地数据 {info['total_episodes']} 集，{info['total_frames']} 帧，{info['fps']} Hz。输出 {out}")
    command = [
        sys.executable,
        "-m",
        "lerobot.scripts.lerobot_train",
        f"--dataset.repo_id=local/{root.name}",
        f"--dataset.root={root}",
        f"--output_dir={out}",
        "--policy.type=act",
        f"--policy.device={settings['device']}",
        f"--policy.pretrained_backbone_weights={weights or 'null'}",
        f"--policy.chunk_size={settings['chunk_size']}",
        f"--policy.n_action_steps={settings['n_action_steps']}",
        f"--steps={settings['steps']}",
        f"--batch_size={settings['batch_size']}",
        f"--num_workers={settings['num_workers']}",
        f"--save_freq={min(settings['save_freq'], settings['steps'])}",
        f"--log_freq={min(settings['log_freq'], settings['steps'])}",
        "--env_eval_freq=0",
        "--trackio.enable=false",
        "--save_checkpoint_to_hub=false",
        "--policy.push_to_hub=false",
    ]
    return command, out, settings["device"], tasks


def export_interface(out: Path, tasks: list[str]) -> None:
    """仅写本次训练的新目录，保留原生权重、配置及处理器内容。"""
    models = sorted((out / "checkpoints").glob("[0-9]*/pretrained_model"))
    if not models:
        raise RuntimeError(f"训练退出但 {out} 中没有找到模型，请检查训练日志")
    description = {**model_interface(), "training_tasks": tasks}
    for model in models:
        with (model / MODEL_INTERFACE).open("x", encoding="utf-8") as stream:
            json.dump(description, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(f"已保存 {len(models)} 个检查点的接口约定。最后一个模型目录  {models[-1]}")


def run(args: argparse.Namespace) -> None:
    command, out, device, tasks = train_command(args)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("当前环境没有可用的 CUDA，请核对驱动或明确选择 --device cpu")
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    result = subprocess.run(command, env=env, check=False)
    if result.returncode:
        raise SystemExit(result.returncode)
    export_interface(out, tasks)
