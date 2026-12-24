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

import numpy as np
import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

import lerobot.datasets.dataset_metadata as dataset_metadata_module
import lerobot.scripts.lerobot_edit_dataset as edit_dataset_module
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.scripts.lerobot_edit_dataset import (
    EditDatasetConfig,
    RecomputeStatsConfig,
    ReencodeVideosConfig,
    handle_recompute_stats,
    handle_reencode_videos,
)

pytestmark = pytest.mark.dataset


@pytest.mark.parametrize(
    "handle, operation",
    [
        (handle_recompute_stats, RecomputeStatsConfig()),
        (handle_reencode_videos, ReencodeVideosConfig()),
    ],
    ids=["recompute_stats", "reencode_videos"],
)
def test_edited_copy_of_a_hub_download_loads_by_repo_id(
    handle, operation, tmp_path, monkeypatch, empty_lerobot_dataset_factory
):
    """With the download metadata of its source, the copy would be skipped for the version on the Hub."""
    home = tmp_path / "home"
    monkeypatch.setattr(dataset_metadata_module, "HF_LEROBOT_HOME", home)
    monkeypatch.setattr(edit_dataset_module, "HF_LEROBOT_HOME", home)
    monkeypatch.setattr(
        LeRobotDatasetMetadata, "_resolve_revision", Mock(side_effect=AssertionError("Looked on the Hub"))
    )

    root = tmp_path / "downloaded"
    dataset = empty_lerobot_dataset_factory(
        root=root, features={"state": {"dtype": "float32", "shape": (2,), "names": None}}, use_videos=False
    )
    dataset.add_frame({"state": np.zeros(2, dtype=np.float32), "task": "Dummy task"})
    dataset.save_episode()
    dataset.finalize()
    # What `snapshot_download(local_dir=root)` leaves next to the dataset.
    download_metadata = root / ".cache" / "huggingface" / "download"
    download_metadata.mkdir(parents=True)

    handle(
        EditDatasetConfig(
            operation=operation, repo_id=dataset.repo_id, root=str(root), new_repo_id="dummy/edited"
        )
    )

    assert LeRobotDatasetMetadata("dummy/edited").root == home / "dummy" / "edited"
    assert download_metadata.is_dir()
