#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("datasets")

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_train_eval_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig

pytestmark = pytest.mark.dataset


def test_seeded_eval_split_is_reproducible_within_each_task(tmp_path: Path):
    root = tmp_path / "ordered"
    writer = LeRobotDataset.create(
        "local/ordered",
        fps=10,
        root=root,
        features={"action": {"dtype": "float32", "shape": (1,), "names": ["value"]}},
    )
    for episode in range(16):
        writer.add_frame({"task": f"task{episode % 2}", "action": np.array([episode], dtype=np.float32)})
        writer.save_episode()
    writer.finalize()

    # A user-supplied episode order and exclusions apply before the per-task split.
    selected = list(reversed(range(16)))
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id="local/ordered",
            root=str(root),
            episodes=selected,
            exclude_episodes=[0, 15],
            eval_split=0.25,
        ),
        policy=ACTConfig(device="cpu", chunk_size=1, n_action_steps=1),
    )

    def split(seed: int | None) -> tuple[list[int], list[int]]:
        cfg.dataset.eval_split_seed = seed
        train, val = make_train_eval_datasets(cfg)
        for dataset in (train, val):
            assert set(dataset.hf_dataset.unique("episode_index")) == set(dataset.episodes)
        return train.episodes, val.episodes

    default_train, default_eval = split(None)
    assert default_eval == [4, 2, 3, 1]
    train, val = split(0)
    assert (train, val) == split(0)
    assert set(val) != set(default_eval)
    assert set(val) != set(split(17)[1])
    assert set(train).isdisjoint(val)
    assert set(train + val) == set(default_train + default_eval) == set(range(1, 15))
    assert sum(i % 2 for i in val) == 2 and len(val) == 4
    for part in (train, val):
        for parity in (0, 1):
            ids = [i for i in part if i % 2 == parity]
            assert ids == sorted(ids, reverse=True)
