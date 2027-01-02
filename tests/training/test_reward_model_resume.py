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

"""Tests for resuming the training of a reward model."""

import numpy as np
import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")
pytest.importorskip("accelerate", reason="accelerate is required (install lerobot[training])")
pytest.importorskip("transformers")

from transformers import ResNetConfig, ResNetModel

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets import LeRobotDataset
from lerobot.processor import DataProcessorPipeline
from lerobot.rewards.classifier.configuration_classifier import RewardClassifierConfig
from lerobot.scripts.lerobot_train import train
from lerobot.utils.constants import OBS_IMAGES, REWARD


@pytest.mark.dataset
@pytest.mark.usefixtures("restore_torch_backend_flags")
def test_resume_keeps_dataset_stats(tmp_path):
    """Reward processors are rebuilt on resume, so they need the dataset stats again."""
    backbone = tmp_path / "backbone"
    backbone_config = ResNetConfig(embedding_size=8, hidden_sizes=[8, 16], depths=[1, 1], layer_type="basic")
    ResNetModel(backbone_config).save_pretrained(backbone)

    image_key = f"{OBS_IMAGES}.top"
    root = tmp_path / "dataset"
    dataset = LeRobotDataset.create(
        repo_id="test/reward",
        fps=10,
        root=root,
        features={
            image_key: {"dtype": "image", "shape": (32, 32, 3), "names": ["height", "width", "channels"]},
            REWARD: {"dtype": "float32", "shape": (1,), "names": None},
        },
    )
    rng = np.random.default_rng(0)
    for frame in range(8):
        dataset.add_frame(
            {
                image_key: rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8),
                REWARD: np.array([frame % 2], dtype=np.float32),
                "task": "task",
            }
        )
    dataset.save_episode()
    dataset.finalize()

    def make_train_config(steps):
        cfg = TrainPipelineConfig(
            dataset=DatasetConfig(repo_id="test/reward", root=str(root)),
            reward_model=RewardClassifierConfig(
                model_name=str(backbone),
                num_cameras=1,
                input_features={image_key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32))},
                device="cpu",
                push_to_hub=False,
            ),
            output_dir=tmp_path / "run",
            steps=steps,
            batch_size=2,
            num_workers=0,
            save_freq=2,
            env_eval_freq=0,
        )
        cfg.trackio.enable = False
        cfg.optimizer = cfg.reward_model.get_optimizer_preset()
        # The config is built in-process, so skip the CLI-oriented validation.
        cfg.validate = lambda: None
        return cfg

    train(make_train_config(steps=2))
    resume_cfg = make_train_config(steps=4)
    resume_cfg.resume = True
    resume_cfg.checkpoint_path = tmp_path / "run" / "checkpoints" / "000002"
    train(resume_cfg)

    def saved_stats(step):
        preprocessor = DataProcessorPipeline.from_pretrained(
            tmp_path / "run" / "checkpoints" / step / "pretrained_model",
            config_filename="classifier_preprocessor.json",
        )
        return preprocessor.steps[0].stats[image_key]

    trained, resumed = saved_stats("000002"), saved_stats("000004")
    assert torch.equal(torch.as_tensor(resumed["mean"]), torch.as_tensor(trained["mean"]))
    assert torch.equal(torch.as_tensor(resumed["std"]), torch.as_tensor(trained["std"]))
