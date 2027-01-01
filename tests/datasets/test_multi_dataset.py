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

import json
from itertools import batched
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, default_collate

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import LeRobotDataset, make_train_eval_datasets
from lerobot.policies import ACTConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from lerobot.utils.feature_utils import dataset_to_policy_features

pytestmark = pytest.mark.dataset

CAMERA = f"{OBS_IMAGES}.top"
FEATURES = {
    CAMERA: {"dtype": "image", "shape": (16, 24, 3), "names": ["height", "width", "channels"]},
    OBS_STATE: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    ACTION: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
}
# Other names, another axis order of the camera and one more dimension, which the transforms align.
OTHER_FEATURES = {
    "top": {"dtype": "image", "shape": (3, 16, 24), "names": ["channels", "height", "width"]},
    "qpos": {"dtype": "float32", "shape": (4,), "names": ["a", "b", "c", "d"]},
    ACTION: FEATURES[ACTION],
}
TRANSFORMS = [
    {"type": "rename_features", "rename_map": {"top": CAMERA, "qpos": OBS_STATE}},
    {"type": "select_vector_dims", "keys": [OBS_STATE], "indices": [2, 1, 0]},
]


def _write_dataset(root: Path, features: dict[str, dict], fps: int) -> dict[str, str]:
    """Write two episodes of four frames, and return their entry in the configuration."""
    rng = np.random.default_rng(0)
    dataset = LeRobotDataset.create(
        f"test/{root.name}", fps=fps, features=features, root=root, use_videos=False
    )
    for _ in range(2):
        for _ in range(4):
            frame = {key: rng.random(feature["shape"], dtype=np.float32) for key, feature in features.items()}
            dataset.add_frame({**frame, "task": root.name})
        dataset.save_episode()
    dataset.finalize()
    return {"repo_id": dataset.repo_id, "root": str(root)}


@pytest.fixture
def cfg(tmp_path) -> TrainPipelineConfig:
    """The training configuration of three datasets that differ in fps, features and selected episodes."""
    # With only two datasets, offsets that are not cumulative would still be right.
    entries = [
        _write_dataset(tmp_path / "a", FEATURES, fps=10),
        {**_write_dataset(tmp_path / "b", OTHER_FEATURES, fps=20), "episodes": [1], "transforms": TRANSFORMS},
        _write_dataset(tmp_path / "c", FEATURES, fps=5),
    ]
    config_path = tmp_path / "train_config.json"
    config_path.write_text(json.dumps({"dataset": {"datasets": entries}}))
    cfg = TrainPipelineConfig.from_pretrained(config_path)
    cfg.policy = ACTConfig(chunk_size=2, n_action_steps=2)
    return cfg


def test_multi_dataset_returns_the_samples_of_its_datasets(cfg):
    dataset, eval_dataset = make_train_eval_datasets(cfg)

    expected = []
    for dataset_index, (entry, fps) in enumerate(zip(cfg.dataset.datasets, (10, 20, 5), strict=True)):
        single = LeRobotDataset(
            entry.repo_id,
            root=entry.root,
            episodes=entry.episodes,
            delta_timestamps={ACTION: [0, 1 / fps]},  # ACT predicts two steps
            return_uint8=True,
        )
        for sample in single:
            if "top" in sample:
                sample[CAMERA], sample[OBS_STATE] = sample.pop("top"), sample.pop("qpos")[[2, 1, 0]]
            expected.append({**sample, "dataset_index": torch.tensor(dataset_index)})

    assert len(dataset) == len(expected) == 20
    # The datasets have 8, 4 and 8 frames, so two of the batches mix datasets.
    loader = DataLoader(dataset, batch_size=5, num_workers=2, multiprocessing_context="spawn")
    for batch, samples in zip(loader, batched(expected, 5), strict=True):
        assert batch.keys() == samples[0].keys()
        assert all(np.array_equal(batch[key], value) for key, value in default_collate(samples).items())

    assert eval_dataset is None
    assert dataset.num_episodes == 5
    assert dataset.meta.fps == {0: 10, 1: 20, 2: 5}
    assert dataset.schema.features[OBS_STATE]["names"] is None  # the datasets name the dimensions differently
    assert dataset_to_policy_features(dataset.schema.features) == {
        CAMERA: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 16, 24)),
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(3,)),
        ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(3,)),
    }
    with pytest.raises(NotImplementedError, match="multiple datasets"):
        cfg.validate()  # lerobot-train stops here


def test_multi_dataset_rejects_datasets_that_are_not_aligned(cfg):
    entry = cfg.dataset.datasets[1]

    entry.transforms = entry.transforms[:1]  # renamed, but the state still has four dimensions
    with pytest.raises(ValueError, match=f"datasets 0 and 1 return different values for '{OBS_STATE}'"):
        make_train_eval_datasets(cfg)

    entry.transforms = []
    with pytest.raises(ValueError, match="Only one of the datasets 0 and 1 has the features .*qpos"):
        make_train_eval_datasets(cfg)
