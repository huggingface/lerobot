#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Convert an EgoCraft training checkpoint into a LeRobot ``pretrained_model``.

Recipes:
    base         G2 pretraining with the DINOv3 goal-image flow. Processors are built from
                 the dataset at fine-tune / eval time (needs G2 ``field_descriptions``).
    robocasa365  RoboCasa365 history-4 policy. Takes the 16-d state and three cameras of the
                 LeRobot RoboCasa env and returns its 12-d command.
    gr1          RoboCasa-GR1 Tabletop (hands24). Single ``ego_view`` camera, canvas 52-d
                 state / action I/O, no goal-image flow.

    python examples/ego_craft/convert_checkpoint.py --recipe robocasa365 \\
        --checkpoint /path/to/ckpt/150000/model.safetensors \\
        --norm-stats /path/to/ckpt/150000/assets/norm_stats.json \\
        --output outputs/egocraft_robocasa365
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.ego_craft import EgoCraftConfig, EgoCraftPolicy, make_egocraft_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE


def make_config(args: argparse.Namespace) -> EgoCraftConfig:
    common = {
        "qwen_model_name": args.qwen_model,
        "dino_model_name": args.dino_model,
        "norm_stats_path": str(args.norm_stats),
        "init_checkpoint": str(args.checkpoint),
        "gradient_checkpointing": False,
        "push_to_hub": False,
    }
    if args.recipe == "base":
        config = EgoCraftConfig(embodiment="gripper", **common)
        state_dim, action_dim, image_size = 52, 52, 448
    elif args.recipe == "gr1":
        config = EgoCraftConfig(
            embodiment="gr1",
            use_goal_image_flow=False,
            n_action_steps=30,
            state_dropout_prob=0.0,
            **common,
        )
        state_dim, action_dim, image_size = 52, 52, 448
    else:
        config = EgoCraftConfig(
            embodiment="robocasa365",
            observation_history_offsets=(-6, -4, -2, 0),
            use_goal_image_flow=False,
            n_action_steps=15,
            state_dropout_prob=0.0,
            **common,
        )
        state_dim, action_dim, image_size = 16, 12, args.image_size
    config.input_features = {
        **{
            f"{OBS_IMAGES}.{camera}": PolicyFeature(
                type=FeatureType.VISUAL, shape=(3, image_size, image_size)
            )
            for camera in config.cameras
        },
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
    }
    config.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))}
    return config


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--recipe", choices=("base", "robocasa365", "gr1"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Training model.safetensors.")
    parser.add_argument("--norm-stats", type=Path, required=True, help="Canvas norm_stats.json.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qwen-model", default="/mnt/public/huangyan/models/Qwen/Qwen3.5-VL-4B-Instruct")
    parser.add_argument(
        "--dino-model", default="/mnt/public/huangyan/models/Dino/dinov3-vits16-pretrain-lvd1689m"
    )
    parser.add_argument("--image-size", type=int, default=512, help="RoboCasa env render size.")
    args = parser.parse_args()

    config = make_config(args)
    policy = EgoCraftPolicy(config)
    config.init_checkpoint = ""
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.norm_stats, args.output / "norm_stats.json")
    config.norm_stats_path = str(args.output / "norm_stats.json")
    policy.save_pretrained(args.output)
    # base needs G2 field_descriptions to build the packer; skip processors there.
    if args.recipe in ("robocasa365", "gr1"):
        preprocessor, postprocessor = make_egocraft_pre_post_processors(config)
        preprocessor.save_pretrained(args.output)
        postprocessor.save_pretrained(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
