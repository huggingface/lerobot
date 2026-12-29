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

from unittest.mock import Mock

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets import LeRobotDataset
from lerobot.scripts import lerobot_train_tokenizer
from lerobot.scripts.lerobot_train_tokenizer import TokenizerTrainingConfig, train_tokenizer
from tests.fixtures.constants import DUMMY_REPO_ID

pytestmark = pytest.mark.dataset


@pytest.mark.parametrize("use_relative_transform", [False, True])
def test_reads_only_requested_episodes_and_columns(
    tmp_path, monkeypatch, lerobot_dataset_factory, use_relative_transform
):
    root = tmp_path / "dataset"
    source = lerobot_dataset_factory(root=root, use_videos=False, camera_features={})
    loaded = []
    select_columns = LeRobotDataset.select_columns

    def record_selection(self, column_names):
        loaded.append(select_columns(self, column_names))
        return loaded[-1]

    monkeypatch.setattr(LeRobotDataset, "select_columns", record_selection)
    # Stop once the action chunks are ready: training needs a tokenizer from the Hub.
    monkeypatch.setattr(lerobot_train_tokenizer, "train_fast_tokenizer", Mock(side_effect=InterruptedError))
    cfg = TokenizerTrainingConfig(
        repo_id=DUMMY_REPO_ID,
        root=str(root),
        max_episodes=1,
        encoded_dims="0:6",
        state_key="state",
        relative_dims="0,1",
        use_relative_transform=use_relative_transform,
    )
    with pytest.raises(InterruptedError):
        train_tokenizer(cfg)

    (frames,) = loaded
    assert frames.column_names == (["action", "state"] if use_relative_transform else ["action"])
    assert len(frames) == source.meta.episodes[0]["length"]
