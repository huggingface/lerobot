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

import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.rl.crop_dataset_roi import convert_lerobot_dataset_to_cropped_lerobot_dataset
from lerobot.utils.constants import ACTION, OBS_IMAGE, OBS_STATE

pytestmark = pytest.mark.dataset

# More episodes than the metadata writer buffers (10), so that a missing finalize() loses some of them.
EPISODE_LENGTHS = [3, 1, 4, 2, 3, 1, 2, 4, 1, 3, 2, 3]


def create_source_dataset(root) -> None:
    """Write a dataset whose state is [episode index, frame index]."""
    features = {
        OBS_IMAGE: {"dtype": "image", "shape": (3, 16, 20), "names": ["channels", "height", "width"]},
        OBS_STATE: {"dtype": "float32", "shape": (2,), "names": None},
        ACTION: {"dtype": "float32", "shape": (2,), "names": None},
    }
    dataset = LeRobotDataset.create("dummy/source", fps=10, root=root, features=features, use_videos=False)
    for episode_index, length in enumerate(EPISODE_LENGTHS):
        for frame_index in range(length):
            dataset.add_frame(
                {
                    OBS_IMAGE: torch.rand(3, 16, 20),
                    OBS_STATE: torch.tensor([episode_index, frame_index], dtype=torch.float32),
                    ACTION: torch.zeros(2),
                    "task": "dummy task",
                }
            )
        dataset.save_episode()
    dataset.finalize()


@pytest.mark.parametrize("episodes", [None, [0, 1], [2, 3], [1, 5, 11]])
def test_cropped_dataset_keeps_episodes(tmp_path, episodes):
    create_source_dataset(tmp_path / "source")
    source = LeRobotDataset("dummy/source", root=tmp_path / "source", episodes=episodes)

    # Keep a reference to the returned dataset: deleting it would flush its metadata.
    cropped = convert_lerobot_dataset_to_cropped_lerobot_dataset(
        source,
        {OBS_IMAGE: (2, 3, 10, 12)},
        new_repo_id="dummy/cropped",
        new_dataset_root=tmp_path / "cropped",
        resize_size=(8, 8),
        task="dummy task",
    )
    reloaded = LeRobotDataset("dummy/cropped", root=tmp_path / "cropped")

    selected = range(len(EPISODE_LENGTHS)) if episodes is None else episodes
    assert cropped.num_episodes == reloaded.num_episodes == len(selected)
    assert list(reloaded.meta.episodes["length"]) == [EPISODE_LENGTHS[i] for i in selected]
    # Episodes are renumbered from 0 and hold the same frames as in the source.
    frames = [(new, old, frame) for new, old in enumerate(selected) for frame in range(EPISODE_LENGTHS[old])]
    assert len(reloaded) == len(frames)
    for item, (new_index, old_index, frame_index) in zip(reloaded, frames, strict=True):
        assert item["episode_index"].item() == new_index
        assert item["frame_index"].item() == frame_index
        assert item[OBS_STATE].tolist() == [old_index, frame_index]
        assert item[OBS_IMAGE].shape == (3, 8, 8)
