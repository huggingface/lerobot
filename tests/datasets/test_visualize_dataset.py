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
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets import LeRobotDataset, add_scores
from lerobot.scripts.lerobot_dataset_viz import load_episode_scores, visualize_dataset

pytestmark = pytest.mark.dataset

PROGRESS = "robometer.progress"
SUCCESS = "robometer.success_probability"
SCORES_INFO = {
    "signals": {
        PROGRESS: {"description": "Task progress.", "greater_is_better": True},
        SUCCESS: {"description": "Success probability.", "greater_is_better": True},
    }
}


class FakeDataset(LeRobotDataset):
    _storage_root = None
    reader = SimpleNamespace()
    writer = None

    def __init__(self, root: Path, lengths: tuple[int, ...]) -> None:
        root.mkdir(parents=True, exist_ok=True)
        episodes = []
        start = 0
        for episode_index, length in enumerate(lengths):
            episodes.append(
                {
                    "episode_index": episode_index,
                    "dataset_from_index": start,
                    "dataset_to_index": start + length,
                }
            )
            start += length
        self.root = root
        self.repo_id = "test/dataset"
        self.revision = "dataset-revision"
        self.episodes = None
        self.meta = SimpleNamespace(
            episodes=episodes,
            total_episodes=len(episodes),
            total_frames=start,
            storage_format="lerobot",
        )


def scored_dataset(root: Path) -> FakeDataset:
    """Return a dataset of two episodes whose second episode is scored on frames 0 and 2 only."""
    dataset = FakeDataset(root, (3, 4))

    def function(episode_index: int):
        if episode_index == 0:
            frames = np.arange(3)
            return frames, {PROGRESS: frames / 2, SUCCESS: np.zeros(3)}
        return np.asarray([0, 2]), {PROGRESS: np.asarray([0.25, 0.75]), SUCCESS: np.asarray([0.0, 1.0])}

    add_scores(dataset, "robometer-4b", function, info=SCORES_INFO)
    return dataset


def test_load_episode_scores_reads_one_signal_or_all(tmp_path):
    dataset = scored_dataset(tmp_path / "dataset")

    one = load_episode_scores(dataset, 1, [f"robometer-4b:{PROGRESS}"])
    every = load_episode_scores(dataset, 1, ["robometer-4b"])

    assert list(one) == ["robometer-4b"] and list(one["robometer-4b"]) == [PROGRESS]
    np.testing.assert_array_equal(one["robometer-4b"][PROGRESS], [0.25, np.nan, 0.75, np.nan])
    assert list(every["robometer-4b"]) == [PROGRESS, SUCCESS]
    np.testing.assert_array_equal(every["robometer-4b"][SUCCESS], [0.0, np.nan, 1.0, np.nan])


def test_load_episode_scores_rejects_an_unknown_signal(tmp_path):
    dataset = scored_dataset(tmp_path / "dataset")

    with pytest.raises(ValueError, match="no signal"):
        load_episode_scores(dataset, 0, ["robometer-4b:robometer.missing"])


@pytest.mark.skip("TODO: add dummy videos")
def test_visualize_local_dataset(tmp_path, lerobot_dataset_factory):
    root = tmp_path / "dataset"
    output_dir = tmp_path / "outputs"
    dataset = lerobot_dataset_factory(root=root)
    rrd_path = visualize_dataset(
        dataset,
        episode_index=0,
        batch_size=32,
        save=True,
        output_dir=output_dir,
    )
    assert rrd_path.exists()
