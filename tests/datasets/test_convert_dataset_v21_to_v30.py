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

import json

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")
pytest.importorskip("jsonlines", reason="jsonlines is required by the conversion script")

from lerobot.datasets.io_utils import load_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts.convert_dataset_v21_to_v30 import convert_episodes_metadata
from tests.fixtures.constants import DEFAULT_FPS, DUMMY_REPO_ID

pytestmark = pytest.mark.dataset


def test_convert_episodes_metadata_with_image_named_numeric_feature(tmp_path):
    """A numeric feature is not a picture just because its name contains "image"."""
    root, new_root = tmp_path / "v21", tmp_path / "v30"
    features = {"image_quality": {"dtype": "float32", "shape": (1,), "names": None}}
    LeRobotDataset.create(repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, root=root, features=features)

    stats = {key: [0.5] for key in ("min", "max", "mean", "std")} | {"count": [5]}
    episode = {"episode_index": 0, "tasks": ["t"], "length": 5}
    (root / "meta" / "episodes.jsonl").write_text(json.dumps(episode) + "\n")
    (root / "meta" / "episodes_stats.jsonl").write_text(
        json.dumps({"episode_index": 0, "stats": {"image_quality": stats}}) + "\n"
    )

    convert_episodes_metadata(root, new_root, [{"episode_index": 0}])

    assert load_stats(new_root)["image_quality"]["count"].item() == 5
