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
    ConvertImageToVideoConfig,
    DeleteEpisodesConfig,
    EditDatasetConfig,
    MergeConfig,
    ModifyTasksConfig,
    RecomputeStatsConfig,
    ReencodeVideosConfig,
    SplitConfig,
    get_output_path,
    handle_convert_image_to_video,
    handle_delete_episodes,
    handle_merge,
    handle_modify_tasks,
    handle_recompute_stats,
    handle_reencode_videos,
    handle_split,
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


def test_get_output_path_rejects_cache_paths(tmp_path, monkeypatch):
    hub_cache = tmp_path / "lerobot_home" / "hub"
    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HOME", tmp_path / "lerobot_home")
    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HUB_CACHE", hub_cache)

    for new_root in (hub_cache / "edited", hub_cache.parent):
        with pytest.raises(ValueError, match="Hub cache"):
            get_output_path("user/hub_dataset", None, None, str(new_root))

    output_repo_id, output_path, backup_path = get_output_path(
        "user/hub_dataset", None, None, str(tmp_path / "local_edit")
    )
    assert output_repo_id == "user/hub_dataset"
    assert output_path == (tmp_path / "local_edit").resolve()
    assert backup_path is None


def test_split_rejects_cache_outputs(tmp_path, monkeypatch):
    hub_cache = tmp_path / "lerobot_home" / "hub"
    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HOME", tmp_path / "lerobot_home")
    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HUB_CACHE", hub_cache)

    with pytest.raises(ValueError, match="Hub cache"):
        handle_split(
            EditDatasetConfig(
                operation=SplitConfig(splits={"train": 1.0}),
                repo_id="user/hub_dataset",
                new_root=str(hub_cache / "split"),
            )
        )

    # Default split paths are $HF_LEROBOT_HOME/<repo_id>_<split>; they must not land in the Hub cache either.
    with pytest.raises(ValueError, match="Hub cache"):
        handle_split(
            EditDatasetConfig(
                operation=SplitConfig(splits={"train": 1.0}),
                repo_id="hub/dataset",
            )
        )


def test_merge_rejects_cache_output(tmp_path, monkeypatch, lerobot_dataset_factory):
    repo_id = "user/hub_dataset"
    hub_cache, snapshot_root = _make_snapshot_dataset(
        tmp_path, lerobot_dataset_factory, repo_id, total_episodes=1
    )
    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HOME", tmp_path / "lerobot_home")
    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HUB_CACHE", hub_cache)

    output_root = hub_cache / "merged"
    with pytest.raises(ValueError, match="Hub cache"):
        handle_merge(
            EditDatasetConfig(
                operation=MergeConfig(repo_ids=[repo_id], roots=[str(snapshot_root)]),
                new_repo_id="merged",
                new_root=str(output_root),
            )
        )
    assert not output_root.exists()


def test_convert_image_to_video_rejects_cache_output(tmp_path, monkeypatch, lerobot_dataset_factory):
    repo_id = "user/hub_dataset"
    hub_cache, snapshot_root = _make_snapshot_dataset(
        tmp_path, lerobot_dataset_factory, repo_id, total_episodes=1
    )
    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HOME", tmp_path / "lerobot_home")
    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HUB_CACHE", hub_cache)

    output_root = hub_cache / "video"
    with pytest.raises(ValueError, match="Hub cache"):
        handle_convert_image_to_video(
            EditDatasetConfig(
                operation=ConvertImageToVideoConfig(),
                repo_id=repo_id,
                root=str(snapshot_root),
                new_root=str(output_root),
            )
        )
    assert not output_root.exists()


def test_delete_episodes_rejects_cache_output(tmp_path, monkeypatch, lerobot_dataset_factory):
    repo_id = "user/hub_dataset"
    hub_cache, snapshot_root = _make_snapshot_dataset(
        tmp_path, lerobot_dataset_factory, repo_id, total_episodes=2
    )
    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HOME", tmp_path / "lerobot_home")
    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HUB_CACHE", hub_cache)

    output_root = hub_cache / "deleted"
    with pytest.raises(ValueError, match="Hub cache"):
        handle_delete_episodes(
            EditDatasetConfig(
                operation=DeleteEpisodesConfig(episode_indices=[0]),
                repo_id=repo_id,
                root=str(snapshot_root),
                new_root=str(output_root),
            )
        )
    assert snapshot_root.is_dir()
    assert not output_root.exists()


def test_modify_tasks_rejects_hub_snapshot_root(tmp_path, monkeypatch, lerobot_dataset_factory):
    repo_id = "user/hub_dataset"
    hub_cache, snapshot_root = _make_snapshot_dataset(
        tmp_path, lerobot_dataset_factory, repo_id, total_episodes=1
    )
    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HOME", tmp_path / "lerobot_home")
    monkeypatch.setattr(lerobot_edit_dataset, "HF_LEROBOT_HUB_CACHE", hub_cache)

    with pytest.raises(ValueError, match="modify_tasks edits in place"):
        handle_modify_tasks(
            EditDatasetConfig(
                operation=ModifyTasksConfig(new_task="changed task"),
                repo_id=repo_id,
                root=str(snapshot_root),
            )
        )
    assert (snapshot_root / "meta" / "info.json").is_file()
