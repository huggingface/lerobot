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
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, default_collate

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import (
    LeRobotDataset,
    LeRobotDatasetSchema,
    MultiLeRobotDataset,
    MultiLeRobotDatasetSchema,
    language_feature_info,
    make_train_eval_datasets,
)
from lerobot.datasets.dataset_reader import DatasetReader
from lerobot.policies import ACTConfig
from lerobot.transforms import DatasetTransformPipeline
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from lerobot.utils.feature_utils import dataset_to_policy_features

pytestmark = pytest.mark.dataset

CAMERA = f"{OBS_IMAGES}.top"
FEATURES = {
    CAMERA: {"dtype": "image", "shape": (16, 24, 3), "names": ["height", "width", "channels"]},
    OBS_STATE: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    ACTION: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
}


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


def test_multi_dataset_returns_the_samples_of_its_datasets(tmp_path):
    """The datasets differ in names, dimensions, axis order of the camera, fps and selected episodes."""
    other_features = {
        "top": {"dtype": "image", "shape": (3, 16, 24), "names": ["channels", "height", "width"]},
        "qpos": {"dtype": "float32", "shape": (4,), "names": ["a", "b", "c", "d"]},
        ACTION: FEATURES[ACTION],
    }
    transforms = [
        {"type": "rename_features", "rename_map": {"top": CAMERA, "qpos": OBS_STATE}},
        {"type": "select_vector_dims", "keys": [OBS_STATE], "indices": [2, 1, 0]},
    ]
    # With only two datasets, offsets that are not cumulative would still be right.
    entries = [
        _write_dataset(tmp_path / "a", FEATURES, fps=10),
        {**_write_dataset(tmp_path / "b", other_features, fps=20), "episodes": [1], "transforms": transforms},
        _write_dataset(tmp_path / "c", FEATURES, fps=5),
    ]
    config_path = tmp_path / "train_config.json"
    config_path.write_text(json.dumps({"dataset": {"datasets": entries}}))
    cfg = TrainPipelineConfig.from_pretrained(config_path)
    # ACT predicts two steps, which are 1 / fps apart in each dataset.
    cfg.policy = ACTConfig(chunk_size=2, n_action_steps=2)

    dataset, eval_dataset = make_train_eval_datasets(cfg)

    assert isinstance(dataset, MultiLeRobotDataset)
    assert eval_dataset is None
    with pytest.raises(NotImplementedError, match="multiple datasets"):
        cfg.validate()  # lerobot-train stops here

    single_a = LeRobotDataset(**entries[0], delta_timestamps={ACTION: [0, 1 / 10]}, return_uint8=True)
    single_b = LeRobotDataset(
        entries[1]["repo_id"],
        root=entries[1]["root"],
        episodes=[1],
        delta_timestamps={ACTION: [0, 1 / 20]},
        return_uint8=True,
    )
    single_c = LeRobotDataset(**entries[2], delta_timestamps={ACTION: [0, 1 / 5]}, return_uint8=True)
    expected = [{**sample, "dataset_index": torch.tensor(0)} for sample in single_a]
    for sample in single_b:
        sample[CAMERA], sample[OBS_STATE] = sample.pop("top"), sample.pop("qpos")[[2, 1, 0]]
        expected.append({**sample, "dataset_index": torch.tensor(1)})
    expected += [{**sample, "dataset_index": torch.tensor(2)} for sample in single_c]

    assert len(dataset) == dataset.num_frames == len(expected) == 20
    assert dataset.num_episodes == 5
    assert dataset.meta.total_frames == 24
    assert dataset.meta.fps == {0: 10, 1: 20, 2: 5}
    for idx, sample in enumerate(expected):
        for actual in (dataset[idx], dataset[idx - len(expected)]):
            assert actual.keys() == sample.keys()
            assert all(np.array_equal(actual[key], value) for key, value in sample.items())

    # The names of the state differ, those of the action are the same.
    assert dataset.schema.features[OBS_STATE] == {"dtype": "float32", "shape": (3,), "names": None}
    assert dataset.schema.features[ACTION] == FEATURES[ACTION]
    policy_features = dataset_to_policy_features(dataset.schema.features)
    assert policy_features[CAMERA] == PolicyFeature(type=FeatureType.VISUAL, shape=(3, 16, 24))

    seen = Counter()
    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=2, multiprocessing_context="spawn")
    for batch in loader:
        assert batch[ACTION].shape == (4, 2, 3)
        seen.update(zip(batch["dataset_index"].tolist(), batch["index"].tolist(), strict=True))
    assert seen == Counter((int(sample["dataset_index"]), int(sample["index"])) for sample in expected)


def test_multi_dataset_batches_each_source_once(tmp_path, monkeypatch):
    sources = [
        LeRobotDataset(**_write_dataset(tmp_path / name, FEATURES, fps=10), episodes=[1])
        for name in ("a", "b", "c")
    ]
    dataset = MultiLeRobotDataset(sources)
    indices = [-1, 0, -len(dataset), 8, 3, 8]
    expected = default_collate([dataset[idx] for idx in indices])
    reads = []
    for source in sources:
        read = Mock(wraps=source.__getitems__)
        monkeypatch.setattr(source, "__getitems__", read)
        reads.append(read)

    assert dataset.__getitems__([]) == []
    for invalid in (len(dataset), -len(dataset) - 1):
        with pytest.raises(IndexError):
            dataset.__getitems__([0, invalid])

    batch = next(iter(DataLoader(dataset, batch_sampler=[indices])))
    reads[0].assert_called_once_with([0, 0, 3])
    reads[1].assert_not_called()
    reads[2].assert_called_once_with([3, 0, 0])
    assert batch.keys() == expected.keys()
    assert batch["dataset_index"].dtype == torch.long
    assert all(np.array_equal(batch[key], value) for key, value in expected.items())


def test_multi_dataset_augments_in_requested_order(tmp_path, monkeypatch):
    generator = torch.Generator()

    def augment(image):
        return image + torch.rand((), generator=generator)

    sources = [
        LeRobotDataset(**_write_dataset(tmp_path / name, FEATURES, fps=10), image_transforms=augment)
        for name in ("a", "b")
    ]
    dataset = MultiLeRobotDataset(sources)
    indices = [8, 0, 8, -1, 0]
    generator.manual_seed(123)
    expected = [dataset[idx] for idx in indices]
    reads = []
    for source in sources:
        read = Mock(wraps=source.reader.iter_items)
        monkeypatch.setattr(source.reader, "iter_items", read)
        reads.append(read)
    generator.manual_seed(123)
    actual = dataset.__getitems__(indices)
    reads[0].assert_called_once_with([0, 0])
    reads[1].assert_called_once_with([0, 0, 7])
    assert not torch.equal(actual[0][CAMERA], actual[2][CAMERA])
    for sample, reference in zip(actual, expected, strict=True):
        assert torch.equal(sample[CAMERA], reference[CAMERA])


def test_multi_dataset_preserves_custom_reads(tmp_path, monkeypatch):
    class CustomDataset(LeRobotDataset):
        def __getitem__(self, idx):
            return {**super().__getitem__(idx), "task": "custom dataset"}

    class CustomMulti(MultiLeRobotDataset):
        def __getitem__(self, idx):
            return {**super().__getitem__(idx), "task": "custom multi"}

    class CustomReader(DatasetReader):
        def get_items(self, indices):
            return [{**sample, "task": "custom reader"} for sample in super().get_items(indices)]

    class CustomScalarReader(DatasetReader):
        def get_item(self, idx):
            return {**super().get_item(idx), "task": "custom scalar"}

    first = CustomDataset(**_write_dataset(tmp_path / "a", FEATURES, fps=10))
    monkeypatch.setattr("lerobot.datasets.lerobot_dataset.DatasetReader", CustomReader)
    second = LeRobotDataset(**_write_dataset(tmp_path / "b", FEATURES, fps=10), image_transforms=lambda x: x)
    monkeypatch.setattr("lerobot.datasets.lerobot_dataset.DatasetReader", CustomScalarReader)
    third = LeRobotDataset(**_write_dataset(tmp_path / "c", FEATURES, fps=10))
    sources = [first, second, third]
    loader = DataLoader(MultiLeRobotDataset(sources), batch_sampler=[[0, 8, 16]])
    assert next(iter(loader))["task"] == ["custom dataset", "custom reader", "custom scalar"]
    loader = DataLoader(CustomMulti(sources), batch_sampler=[[0, 8]])
    assert next(iter(loader))["task"] == ["custom multi", "custom multi"]


@pytest.mark.parametrize(
    ("key", "feature"),
    [
        (OBS_STATE, None),
        (OBS_STATE, {**FEATURES[OBS_STATE], "shape": (2,), "names": ["x", "y"]}),
        (CAMERA, {**FEATURES[CAMERA], "dtype": "video"}),
        ("language_events", language_feature_info()["language_events"]),
    ],
    ids=["missing", "shape", "image_and_video", "language"],
)
def test_multi_dataset_rejects_different_features(key, feature):
    other = {**FEATURES, key: feature}
    if feature is None:
        del other[key]
    schemas = [
        LeRobotDatasetSchema(SimpleNamespace(features=features, stats=None), DatasetTransformPipeline())
        for features in (FEATURES, other)
    ]

    with pytest.raises(ValueError, match=f"datasets 0 and 1 .*{key}"):
        MultiLeRobotDatasetSchema(schemas)
