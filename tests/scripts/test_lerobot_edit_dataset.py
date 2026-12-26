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

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets import LeRobotDataset
from lerobot.scripts import lerobot_edit_dataset
from lerobot.scripts.lerobot_edit_dataset import (
    EditDatasetConfig,
    RecomputeStatsConfig,
    ReencodeVideosConfig,
    handle_recompute_stats,
    handle_reencode_videos,
)

pytestmark = pytest.mark.dataset

HANDLERS = [
    (handle_recompute_stats, RecomputeStatsConfig()),
    (handle_reencode_videos, ReencodeVideosConfig()),
]


def _make_snapshot_dataset(tmp_path, lerobot_dataset_factory, repo_id: str, total_episodes: int = 3):
    hub_cache = tmp_path / "lerobot_home" / "hub"
    snapshot_root = hub_cache / "datasets--user--hub_dataset" / "snapshots" / "abc123"
    lerobot_dataset_factory(
        root=snapshot_root, repo_id=repo_id, total_episodes=total_episodes, use_videos=False
    )
    return hub_cache, snapshot_root


@pytest.mark.parametrize(("handler", "operation"), HANDLERS)
def test_handlers_read_dataset_from_hub_snapshot_cache(
    tmp_path, monkeypatch, lerobot_dataset_factory, handler, operation
):
    """Without --root, the source is the dataset resolved by LeRobotDataset (the Hub snapshot cache)."""
    repo_id = "user/hub_dataset"
    hub_cache, snapshot_root = _make_snapshot_dataset(tmp_path, lerobot_dataset_factory, repo_id)

    real_lerobot_dataset = LeRobotDataset

    def resolve_from_snapshot(repo_id, root=None):
        return real_lerobot_dataset(repo_id, root=root or snapshot_root)

    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HOME", tmp_path / "lerobot_home")
    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HUB_CACHE", hub_cache)
    monkeypatch.setattr(lerobot_edit_dataset, "LeRobotDataset", resolve_from_snapshot)

    output_root = tmp_path / "output"
    handler(EditDatasetConfig(operation=operation, repo_id=repo_id, new_root=str(output_root)))

    assert (output_root / "meta" / "info.json").is_file()
    assert real_lerobot_dataset(repo_id, root=output_root).meta.total_episodes == 3


@pytest.mark.parametrize(("handler", "operation"), HANDLERS)
def test_handlers_reject_output_inside_hub_cache(
    tmp_path, monkeypatch, lerobot_dataset_factory, handler, operation
):
    repo_id = "user/hub_dataset"
    hub_cache, _ = _make_snapshot_dataset(tmp_path, lerobot_dataset_factory, repo_id, total_episodes=1)

    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HOME", tmp_path / "lerobot_home")
    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HUB_CACHE", hub_cache)

    output_root = hub_cache / "edited"
    with pytest.raises(ValueError, match="Hub cache"):
        handler(EditDatasetConfig(operation=operation, repo_id=repo_id, new_root=str(output_root)))

    assert not output_root.exists()


@pytest.mark.parametrize(("handler", "operation"), HANDLERS)
def test_handlers_reject_output_containing_hub_cache(
    tmp_path, monkeypatch, lerobot_dataset_factory, handler, operation
):
    repo_id = "user/hub_dataset"
    hub_cache, snapshot_root = _make_snapshot_dataset(
        tmp_path, lerobot_dataset_factory, repo_id, total_episodes=1
    )

    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HOME", tmp_path / "lerobot_home")
    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HUB_CACHE", hub_cache)

    output_root = hub_cache.parent
    with pytest.raises(ValueError, match="Hub cache"):
        handler(EditDatasetConfig(operation=operation, repo_id=repo_id, new_root=str(output_root)))

    assert snapshot_root.is_dir()
    assert (snapshot_root / "meta" / "info.json").is_file()
