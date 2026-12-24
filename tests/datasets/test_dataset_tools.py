#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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
"""Tests for dataset tools utilities."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

import pandas as pd
import pyarrow.parquet as pq

from lerobot.configs import DepthEncoderConfig, RGBEncoderConfig
from lerobot.datasets.dataset_tools import (
    _drop_stale_episode_feature_columns,
    _fractions_to_episode_indices,
    _try_keep_episodes_from_video_by_stream_copy,
    add_features,
    convert_image_to_video_dataset,
    delete_episodes,
    merge_datasets,
    modify_features,
    modify_tasks,
    reencode_dataset,
    remove_feature,
    split_dataset,
)
from lerobot.datasets.io_utils import load_episodes, load_info
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from tests.datasets.test_video_encoding import require_h264, require_hevc, require_libsvtav1
from tests.fixtures.constants import DEFAULT_FPS, DUMMY_DEPTH_FEATURES, DUMMY_DEPTH_KEY, DUMMY_REPO_ID
from tests.fixtures.dataset_factories import add_frames

pytestmark = pytest.mark.dataset


@pytest.fixture(scope="module")
def sample_dataset_template(tmp_path_factory):
    """Build the sample dataset once per module; `sample_dataset` hands each test its own copy."""
    features = {
        "action": {"dtype": "float32", "shape": (6,), "names": None},
        "observation.state": {"dtype": "float32", "shape": (4,), "names": None},
        "observation.images.top": {"dtype": "image", "shape": (224, 224, 3), "names": None},
    }
    root = tmp_path_factory.mktemp("sample_dataset_template") / "test_dataset"
    dataset = LeRobotDataset.create(repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, root=root, features=features)

    for ep_idx in range(5):
        for _ in range(10):
            frame = {
                "action": np.random.randn(6).astype(np.float32),
                "observation.state": np.random.randn(4).astype(np.float32),
                "observation.images.top": np.random.randint(0, 255, size=(224, 224, 3), dtype=np.uint8),
                "task": f"task_{ep_idx % 2}",
            }
            dataset.add_frame(frame)
        dataset.save_episode()

    dataset.finalize()
    return root


@pytest.fixture
def sample_dataset(tmp_path, sample_dataset_template):
    """A private copy of the sample dataset, so tests can modify it freely."""
    root = tmp_path / "test_dataset"
    shutil.copytree(sample_dataset_template, root)
    return LeRobotDataset(DUMMY_REPO_ID, root=root)


def _make_packed_video_dataset(root, dataset_factory):
    """Encode H.264 episodes separately, then pack them into one video file."""
    features = {
        "action": {"dtype": "float32", "shape": (6,), "names": None},
        "observation.images.top": {"dtype": "video", "shape": (64, 64, 3), "names": None},
    }

    dataset = dataset_factory(
        root=root,
        features=features,
        use_videos=True,
        # A short GOP puts several keyframes inside each episode, so a mid-GOP boundary is
        # reachable for the negative case.
        rgb_encoder=RGBEncoderConfig(vcodec="h264", pix_fmt="yuv420p", g=6, crf=30),
    )

    for _ in range(5):
        add_frames(dataset, 10)
        dataset.save_episode()

    dataset.finalize()
    dataset.meta.episodes = load_episodes(dataset.meta.root)
    return dataset


def test_delete_single_episode(sample_dataset, tmp_path):
    """Test deleting a single episode."""
    output_dir = tmp_path / "filtered"

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(output_dir)

        new_dataset = delete_episodes(
            sample_dataset,
            episode_indices=[2],
            output_dir=output_dir,
        )

    assert new_dataset.meta.total_episodes == 4
    assert new_dataset.meta.total_frames == 40

    episode_indices = {int(idx.item()) for idx in new_dataset.hf_dataset["episode_index"]}
    assert episode_indices == {0, 1, 2, 3}

    assert len(new_dataset) == 40


def test_delete_multiple_episodes(sample_dataset, tmp_path):
    """Test deleting multiple episodes."""
    output_dir = tmp_path / "filtered"

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(output_dir)

        new_dataset = delete_episodes(
            sample_dataset,
            episode_indices=[1, 3],
            output_dir=output_dir,
        )

    assert new_dataset.meta.total_episodes == 3
    assert new_dataset.meta.total_frames == 30

    episode_indices = {int(idx.item()) for idx in new_dataset.hf_dataset["episode_index"]}
    assert episode_indices == {0, 1, 2}


def test_delete_invalid_episodes(sample_dataset, tmp_path):
    """Test error handling for invalid episode indices."""
    with pytest.raises(ValueError, match="Invalid episode indices"):
        delete_episodes(
            sample_dataset,
            episode_indices=[10, 20],
            output_dir=tmp_path / "filtered",
        )


def test_delete_all_episodes(sample_dataset, tmp_path):
    """Test error when trying to delete all episodes."""
    with pytest.raises(ValueError, match="Cannot delete all episodes"):
        delete_episodes(
            sample_dataset,
            episode_indices=list(range(5)),
            output_dir=tmp_path / "filtered",
        )


def test_delete_empty_list(sample_dataset, tmp_path):
    """Test error when no episodes specified."""
    with pytest.raises(ValueError, match="No episodes to delete"):
        delete_episodes(
            sample_dataset,
            episode_indices=[],
            output_dir=tmp_path / "filtered",
        )


def test_split_by_episodes(sample_dataset, tmp_path):
    """Test splitting dataset by specific episode indices."""
    splits = {
        "train": [0, 1, 2],
        "val": [3, 4],
    }

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"

        def mock_snapshot(repo_id, **kwargs):
            if "train" in repo_id:
                return str(tmp_path / f"{sample_dataset.repo_id}_train")
            elif "val" in repo_id:
                return str(tmp_path / f"{sample_dataset.repo_id}_val")
            return str(kwargs.get("local_dir", tmp_path))

        mock_snapshot_download.side_effect = mock_snapshot

        result = split_dataset(
            sample_dataset,
            splits=splits,
            output_dir=tmp_path,
        )

    assert set(result.keys()) == {"train", "val"}

    assert result["train"].meta.total_episodes == 3
    assert result["train"].meta.total_frames == 30

    assert result["val"].meta.total_episodes == 2
    assert result["val"].meta.total_frames == 20

    train_episodes = {int(idx.item()) for idx in result["train"].hf_dataset["episode_index"]}
    assert train_episodes == {0, 1, 2}

    val_episodes = {int(idx.item()) for idx in result["val"].hf_dataset["episode_index"]}
    assert val_episodes == {0, 1}


def test_split_by_fractions(sample_dataset, tmp_path):
    """Test splitting dataset by fractions."""
    splits = {
        "train": 0.6,
        "val": 0.4,
    }

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"

        def mock_snapshot(repo_id, **kwargs):
            for split_name in splits:
                if split_name in repo_id:
                    return str(tmp_path / f"{sample_dataset.repo_id}_{split_name}")
            return str(kwargs.get("local_dir", tmp_path))

        mock_snapshot_download.side_effect = mock_snapshot

        result = split_dataset(
            sample_dataset,
            splits=splits,
            output_dir=tmp_path,
        )

    assert result["train"].meta.total_episodes == 3
    assert result["val"].meta.total_episodes == 2


def test_split_overlapping_episodes(sample_dataset, tmp_path):
    """Test error when episodes appear in multiple splits."""
    splits = {
        "train": [0, 1, 2],
        "val": [2, 3, 4],
    }

    with pytest.raises(ValueError, match="Episodes cannot appear in multiple splits"):
        split_dataset(sample_dataset, splits=splits, output_dir=tmp_path)


def test_split_duplicate_episodes(sample_dataset, tmp_path):
    """Test error when a split lists the same episode more than once."""
    splits = {
        "train": [0, 0, 1],
        "val": [2, 3],
    }

    with pytest.raises(ValueError, match=r"Split 'train' lists episodes more than once: \[0\]"):
        split_dataset(sample_dataset, splits=splits, output_dir=tmp_path)

    assert not (tmp_path / "train").exists()


def test_split_invalid_fractions(sample_dataset, tmp_path):
    """Test error when fractions sum to more than 1."""
    splits = {
        "train": 0.7,
        "val": 0.5,
    }

    with pytest.raises(ValueError, match="Split fractions must sum to <= 1.0"):
        split_dataset(sample_dataset, splits=splits, output_dir=tmp_path)


def test_split_empty(sample_dataset, tmp_path):
    """Test error with empty splits."""
    with pytest.raises(ValueError, match="No splits provided"):
        split_dataset(sample_dataset, splits={}, output_dir=tmp_path)


def test_merge_two_datasets(sample_dataset, tmp_path, empty_lerobot_dataset_factory):
    """Test merging two datasets."""
    features = {
        "action": {"dtype": "float32", "shape": (6,), "names": None},
        "observation.state": {"dtype": "float32", "shape": (4,), "names": None},
        "observation.images.top": {"dtype": "image", "shape": (224, 224, 3), "names": None},
    }

    dataset2 = empty_lerobot_dataset_factory(
        root=tmp_path / "test_dataset2",
        features=features,
    )

    for ep_idx in range(3):
        for _ in range(10):
            frame = {
                "action": np.random.randn(6).astype(np.float32),
                "observation.state": np.random.randn(4).astype(np.float32),
                "observation.images.top": np.random.randint(0, 255, size=(224, 224, 3), dtype=np.uint8),
                "task": f"task_{ep_idx % 2}",
            }
            dataset2.add_frame(frame)
        dataset2.save_episode()
    dataset2.finalize()

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(tmp_path / "merged_dataset")

        merged = merge_datasets(
            [sample_dataset, dataset2],
            output_repo_id="merged_dataset",
            output_dir=tmp_path / "merged_dataset",
        )

    assert merged.meta.total_episodes == 8  # 5 + 3
    assert merged.meta.total_frames == 80  # 50 + 30

    episode_indices = sorted({int(idx.item()) for idx in merged.hf_dataset["episode_index"]})
    assert episode_indices == list(range(8))


def test_merge_empty_list(tmp_path):
    """Test error when merging empty list."""
    with pytest.raises(ValueError, match="No datasets to merge"):
        merge_datasets([], output_repo_id="merged", output_dir=tmp_path)


@pytest.mark.parametrize(
    "values, feature_shape, expected_item_shape",
    [
        (np.random.randn(50).astype(np.float32), (1,), ()),
        (np.random.randn(50, 1).astype(np.float32), (1,), ()),
        (np.random.randn(50, 7).astype(np.float32), (7,), (7,)),
        (np.random.randn(50, 1, 4).astype(np.float32), (1, 4), (1, 4)),
    ],
    ids=["scalar_1d", "scalar_2d", "vector", "matrix"],
)
def test_add_features_with_values(sample_dataset, tmp_path, values, feature_shape, expected_item_shape):
    """Test adding a pre-computed feature across supported per-frame shapes."""
    num_frames = sample_dataset.meta.total_frames
    assert len(values) == num_frames

    feature_info = {"dtype": "float32", "shape": feature_shape, "names": None}
    features = {"new_feature": (values, feature_info)}

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(tmp_path / "with_feature")

        new_dataset = add_features(
            dataset=sample_dataset,
            features=features,
            output_dir=tmp_path / "with_feature",
        )

    assert "new_feature" in new_dataset.meta.features
    assert new_dataset.meta.features["new_feature"] == feature_info

    assert len(new_dataset) == num_frames
    sample_item = new_dataset[0]
    assert "new_feature" in sample_item
    assert isinstance(sample_item["new_feature"], torch.Tensor)
    assert tuple(sample_item["new_feature"].shape) == expected_item_shape


def test_add_features_with_callable(sample_dataset, tmp_path):
    """Test adding a feature with a callable."""

    def compute_reward(frame_dict, episode_idx, frame_idx):
        return float(episode_idx * 10 + frame_idx)

    feature_info = {
        "dtype": "float32",
        "shape": (1,),
        "names": None,
    }
    features = {
        "reward": (compute_reward, feature_info),
    }
    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(tmp_path / "with_reward")

        new_dataset = add_features(
            dataset=sample_dataset,
            features=features,
            output_dir=tmp_path / "with_reward",
        )

    assert "reward" in new_dataset.meta.features

    items = [new_dataset[i] for i in range(10)]
    first_episode_items = [item for item in items if item["episode_index"] == 0]
    assert len(first_episode_items) == 10

    first_frame = first_episode_items[0]
    assert first_frame["frame_index"] == 0
    assert float(first_frame["reward"]) == 0.0


def test_add_existing_feature(sample_dataset, tmp_path):
    """Test error when adding an existing feature."""
    feature_info = {"dtype": "float32", "shape": (1,)}
    features = {
        "action": (np.zeros(50), feature_info),
    }

    with pytest.raises(ValueError, match="Feature 'action' already exists"):
        add_features(
            dataset=sample_dataset,
            features=features,
            output_dir=tmp_path / "modified",
        )


def test_add_feature_invalid_info(sample_dataset, tmp_path):
    """Test error with invalid feature info."""
    with pytest.raises(ValueError, match="feature_info for 'reward' must contain keys"):
        add_features(
            dataset=sample_dataset,
            features={
                "reward": (np.zeros(50), {"dtype": "float32"}),
            },
            output_dir=tmp_path / "modified",
        )


def test_modify_features_add_and_remove(sample_dataset, tmp_path):
    """Test modifying features by adding and removing simultaneously."""
    feature_info = {"dtype": "float32", "shape": (1,), "names": None}

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(tmp_path / "modified")

        # First add a feature we'll later remove
        dataset_with_reward = add_features(
            sample_dataset,
            features={"reward": (np.random.randn(50, 1).astype(np.float32), feature_info)},
            output_dir=tmp_path / "with_reward",
        )

        # Now use modify_features to add "success" and remove "reward" in one pass
        modified_dataset = modify_features(
            dataset_with_reward,
            add_features={
                "success": (np.random.randn(50, 1).astype(np.float32), feature_info),
            },
            remove_features="reward",
            output_dir=tmp_path / "modified",
        )

    assert "success" in modified_dataset.meta.features
    assert "reward" not in modified_dataset.meta.features
    assert len(modified_dataset) == 50


def test_modify_features_only_add(sample_dataset, tmp_path):
    """Test that modify_features works with only add_features."""
    feature_info = {"dtype": "float32", "shape": (1,), "names": None}

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(tmp_path / "modified")

        modified_dataset = modify_features(
            sample_dataset,
            add_features={
                "reward": (np.random.randn(50, 1).astype(np.float32), feature_info),
            },
            output_dir=tmp_path / "modified",
        )

    assert "reward" in modified_dataset.meta.features
    assert len(modified_dataset) == 50


def test_modify_features_only_remove(sample_dataset, tmp_path):
    """Test that modify_features works with only remove_features."""
    feature_info = {"dtype": "float32", "shape": (1,), "names": None}

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.side_effect = lambda repo_id, **kwargs: str(kwargs.get("local_dir", tmp_path))

        dataset_with_reward = add_features(
            sample_dataset,
            features={"reward": (np.random.randn(50, 1).astype(np.float32), feature_info)},
            output_dir=tmp_path / "with_reward",
        )

        modified_dataset = modify_features(
            dataset_with_reward,
            remove_features="reward",
            output_dir=tmp_path / "modified",
        )

    assert "reward" not in modified_dataset.meta.features


def test_modify_features_no_changes(sample_dataset, tmp_path):
    """Test error when modify_features is called with no changes."""
    with pytest.raises(ValueError, match="Must specify at least one of add_features or remove_features"):
        modify_features(
            sample_dataset,
            output_dir=tmp_path / "modified",
        )


def test_remove_single_feature(sample_dataset, tmp_path):
    """Test removing a single feature."""
    feature_info = {"dtype": "float32", "shape": (1,), "names": None}
    features = {
        "reward": (np.random.randn(50, 1).astype(np.float32), feature_info),
    }
    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.side_effect = lambda repo_id, **kwargs: str(kwargs.get("local_dir", tmp_path))

        dataset_with_reward = add_features(
            dataset=sample_dataset,
            features=features,
            output_dir=tmp_path / "with_reward",
        )

        dataset_without_reward = remove_feature(
            dataset_with_reward,
            feature_names="reward",
            output_dir=tmp_path / "without_reward",
        )

    assert "reward" not in dataset_without_reward.meta.features

    sample_item = dataset_without_reward[0]
    assert "reward" not in sample_item


def test_remove_multiple_features(sample_dataset, tmp_path):
    """Test removing multiple features at once."""
    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.side_effect = lambda repo_id, **kwargs: str(kwargs.get("local_dir", tmp_path))

        dataset = sample_dataset
        features = {}
        for feature_name in ["reward", "success"]:
            feature_info = {"dtype": "float32", "shape": (1,), "names": None}
            features[feature_name] = (
                np.random.randn(dataset.meta.total_frames, 1).astype(np.float32),
                feature_info,
            )

        dataset_with_features = add_features(
            dataset, features=features, output_dir=tmp_path / "with_features"
        )
        dataset_clean = remove_feature(
            dataset_with_features, feature_names=["reward", "success"], output_dir=tmp_path / "clean"
        )

    assert "reward" not in dataset_clean.meta.features
    assert "success" not in dataset_clean.meta.features


def test_remove_nonexistent_feature(sample_dataset, tmp_path):
    """Test error when removing non-existent feature."""
    with pytest.raises(ValueError, match="Feature 'nonexistent' not found"):
        remove_feature(
            sample_dataset,
            feature_names="nonexistent",
            output_dir=tmp_path / "modified",
        )


def test_remove_required_feature(sample_dataset, tmp_path):
    """Test error when trying to remove required features."""
    with pytest.raises(ValueError, match="Cannot remove required features"):
        remove_feature(
            sample_dataset,
            feature_names="timestamp",
            output_dir=tmp_path / "modified",
        )


def test_remove_camera_feature(sample_dataset, tmp_path):
    """Test removing a camera feature."""
    camera_keys = sample_dataset.meta.camera_keys
    if not camera_keys:
        pytest.skip("No camera keys in dataset")

    camera_to_remove = camera_keys[0]

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(tmp_path / "without_camera")

        dataset_without_camera = remove_feature(
            sample_dataset,
            feature_names=camera_to_remove,
            output_dir=tmp_path / "without_camera",
        )

    assert camera_to_remove not in dataset_without_camera.meta.features
    assert camera_to_remove not in dataset_without_camera.meta.camera_keys

    sample_item = dataset_without_camera[0]
    assert camera_to_remove not in sample_item


def test_complex_workflow_integration(sample_dataset, tmp_path):
    """Test a complex workflow combining multiple operations."""
    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.side_effect = lambda repo_id, **kwargs: str(kwargs.get("local_dir", tmp_path))

        dataset = add_features(
            sample_dataset,
            features={
                "reward": (
                    np.random.randn(50, 1).astype(np.float32),
                    {"dtype": "float32", "shape": (1,), "names": None},
                )
            },
            output_dir=tmp_path / "step1",
        )

        dataset = delete_episodes(
            dataset,
            episode_indices=[2],
            output_dir=tmp_path / "step2",
        )

        splits = split_dataset(
            dataset,
            splits={"train": 0.75, "val": 0.25},
            output_dir=tmp_path / "step3",
        )

        merged = merge_datasets(
            list(splits.values()),
            output_repo_id="final_dataset",
            output_dir=tmp_path / "step4",
        )

    assert merged.meta.total_episodes == 4
    assert merged.meta.total_frames == 40
    assert "reward" in merged.meta.features

    assert len(merged) == 40
    sample_item = merged[0]
    assert "reward" in sample_item


def test_delete_episodes_preserves_stats(sample_dataset, tmp_path):
    """Test that deleting episodes preserves statistics correctly."""
    output_dir = tmp_path / "filtered"

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(output_dir)

        new_dataset = delete_episodes(
            sample_dataset,
            episode_indices=[2],
            output_dir=output_dir,
        )

    assert new_dataset.meta.stats is not None
    for feature in ["action", "observation.state"]:
        assert feature in new_dataset.meta.stats
        assert "mean" in new_dataset.meta.stats[feature]
        assert "std" in new_dataset.meta.stats[feature]


def test_delete_episodes_preserves_tasks(sample_dataset, tmp_path):
    """Test that tasks are preserved correctly after deletion."""
    output_dir = tmp_path / "filtered"

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(output_dir)

        new_dataset = delete_episodes(
            sample_dataset,
            episode_indices=[0],
            output_dir=output_dir,
        )

    assert new_dataset.meta.tasks is not None
    assert len(new_dataset.meta.tasks) == 2

    tasks_in_dataset = {str(item["task"]) for item in new_dataset}
    assert len(tasks_in_dataset) > 0


def test_split_three_ways(sample_dataset, tmp_path):
    """Test splitting dataset into three splits."""
    splits = {
        "train": 0.6,
        "val": 0.2,
        "test": 0.2,
    }

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"

        def mock_snapshot(repo_id, **kwargs):
            for split_name in splits:
                if split_name in repo_id:
                    return str(tmp_path / f"{sample_dataset.repo_id}_{split_name}")
            return str(kwargs.get("local_dir", tmp_path))

        mock_snapshot_download.side_effect = mock_snapshot

        result = split_dataset(
            sample_dataset,
            splits=splits,
            output_dir=tmp_path,
        )

    assert set(result.keys()) == {"train", "val", "test"}
    assert result["train"].meta.total_episodes == 3
    assert result["val"].meta.total_episodes == 1
    assert result["test"].meta.total_episodes == 1

    total_frames = sum(ds.meta.total_frames for ds in result.values())
    assert total_frames == sample_dataset.meta.total_frames


@pytest.mark.parametrize(
    "total_episodes, fractions",
    [
        (5, {"train": 0.9, "val": 0.1}),  # last split rounds down to 0
        (5, {"tiny": 0.1, "train": 0.9}),  # first split rounds down to 0
        (7, {"a": 0.5, "b": 0.3, "c": 0.2}),
        (3, {"train": 0.34, "val": 0.33, "test": 0.33}),
    ],
)
def test_fractions_to_episode_indices_lossless(total_episodes, fractions):
    """Fractions that sum to 1.0 must assign every episode exactly once and keep every requested split."""
    result = _fractions_to_episode_indices(total_episodes, fractions)

    assert set(result.keys()) == set(fractions.keys())
    all_indices = [idx for indices in result.values() for idx in indices]
    assert sorted(all_indices) == list(range(total_episodes))
    assert all(len(indices) > 0 for indices in result.values())


@pytest.mark.parametrize(
    "total_episodes, fractions, match",
    [
        (2, {"train": 0.4, "val": 0.4, "test": 0.2}, "Cannot split"),
        (5, {"train": 0.0}, "positive fraction"),
        (5, {"a": -0.5, "b": 0.5}, "non-negative"),
    ],
)
def test_fractions_to_episode_indices_invalid(total_episodes, fractions, match):
    """Inputs that cannot produce a valid split fail loudly instead of dropping splits."""
    with pytest.raises(ValueError, match=match):
        _fractions_to_episode_indices(total_episodes, fractions)


def test_split_preserves_stats(sample_dataset, tmp_path):
    """Test that statistics are preserved when splitting."""
    splits = {"train": [0, 1, 2], "val": [3, 4]}

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"

        def mock_snapshot(repo_id, **kwargs):
            for split_name in splits:
                if split_name in repo_id:
                    return str(tmp_path / f"{sample_dataset.repo_id}_{split_name}")
            return str(kwargs.get("local_dir", tmp_path))

        mock_snapshot_download.side_effect = mock_snapshot

        result = split_dataset(
            sample_dataset,
            splits=splits,
            output_dir=tmp_path,
        )

    for split_ds in result.values():
        assert split_ds.meta.stats is not None
        for feature in ["action", "observation.state"]:
            assert feature in split_ds.meta.stats
            assert "mean" in split_ds.meta.stats[feature]
            assert "std" in split_ds.meta.stats[feature]


def test_merge_three_datasets(sample_dataset, tmp_path, empty_lerobot_dataset_factory):
    """Test merging three datasets."""
    features = {
        "action": {"dtype": "float32", "shape": (6,), "names": None},
        "observation.state": {"dtype": "float32", "shape": (4,), "names": None},
        "observation.images.top": {"dtype": "image", "shape": (224, 224, 3), "names": None},
    }

    datasets = [sample_dataset]

    for i in range(2):
        dataset = empty_lerobot_dataset_factory(
            root=tmp_path / f"test_dataset{i + 2}",
            features=features,
        )

        for ep_idx in range(2):
            for _ in range(10):
                frame = {
                    "action": np.random.randn(6).astype(np.float32),
                    "observation.state": np.random.randn(4).astype(np.float32),
                    "observation.images.top": np.random.randint(0, 255, size=(224, 224, 3), dtype=np.uint8),
                    "task": f"task_{ep_idx}",
                }
                dataset.add_frame(frame)
            dataset.save_episode()
        dataset.finalize()

        datasets.append(dataset)

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(tmp_path / "merged_dataset")

        merged = merge_datasets(
            datasets,
            output_repo_id="merged_dataset",
            output_dir=tmp_path / "merged_dataset",
        )

    assert merged.meta.total_episodes == 9
    assert merged.meta.total_frames == 90


def test_merge_preserves_stats(sample_dataset, tmp_path, empty_lerobot_dataset_factory):
    """Test that statistics are computed for merged datasets."""
    features = {
        "action": {"dtype": "float32", "shape": (6,), "names": None},
        "observation.state": {"dtype": "float32", "shape": (4,), "names": None},
        "observation.images.top": {"dtype": "image", "shape": (224, 224, 3), "names": None},
    }

    dataset2 = empty_lerobot_dataset_factory(
        root=tmp_path / "test_dataset2",
        features=features,
    )

    for ep_idx in range(3):
        for _ in range(10):
            frame = {
                "action": np.random.randn(6).astype(np.float32),
                "observation.state": np.random.randn(4).astype(np.float32),
                "observation.images.top": np.random.randint(0, 255, size=(224, 224, 3), dtype=np.uint8),
                "task": f"task_{ep_idx % 2}",
            }
            dataset2.add_frame(frame)
        dataset2.save_episode()
    dataset2.finalize()

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(tmp_path / "merged_dataset")

        merged = merge_datasets(
            [sample_dataset, dataset2],
            output_repo_id="merged_dataset",
            output_dir=tmp_path / "merged_dataset",
        )

    assert merged.meta.stats is not None
    for feature in ["action", "observation.state"]:
        assert feature in merged.meta.stats
        assert "mean" in merged.meta.stats[feature]
        assert "std" in merged.meta.stats[feature]


def test_add_features_preserves_existing_stats(sample_dataset, tmp_path):
    """Test that adding a feature preserves existing stats."""
    num_frames = sample_dataset.meta.total_frames
    reward_values = np.random.randn(num_frames, 1).astype(np.float32)

    feature_info = {
        "dtype": "float32",
        "shape": (1,),
        "names": None,
    }
    features = {
        "reward": (reward_values, feature_info),
    }

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(tmp_path / "with_reward")

        new_dataset = add_features(
            dataset=sample_dataset,
            features=features,
            output_dir=tmp_path / "with_reward",
        )

    assert new_dataset.meta.stats is not None
    for feature in ["action", "observation.state"]:
        assert feature in new_dataset.meta.stats
        assert "mean" in new_dataset.meta.stats[feature]
        assert "std" in new_dataset.meta.stats[feature]


def test_remove_feature_updates_stats(sample_dataset, tmp_path):
    """Test that removing a feature removes it from stats."""
    feature_info = {"dtype": "float32", "shape": (1,), "names": None}

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.side_effect = lambda repo_id, **kwargs: str(kwargs.get("local_dir", tmp_path))

        dataset_with_reward = add_features(
            sample_dataset,
            features={
                "reward": (np.random.randn(50, 1).astype(np.float32), feature_info),
            },
            output_dir=tmp_path / "with_reward",
        )

        dataset_without_reward = remove_feature(
            dataset_with_reward,
            feature_names="reward",
            output_dir=tmp_path / "without_reward",
        )

    if dataset_without_reward.meta.stats:
        assert "reward" not in dataset_without_reward.meta.stats


def test_drop_stale_episode_feature_columns_matches_full_feature_name(tmp_path):
    """Feature names containing slashes must be matched exactly."""
    episodes_dir = tmp_path / "meta" / "episodes" / "chunk-000"
    episodes_dir.mkdir(parents=True)
    columns = {
        "episode_index": [0],
        "stats/old/feature/max": [1.0],
        "stats/old/feature_suffix/max": [2.0],
        "stats/old/feature/nested/max": [3.0],
        "videos/old/feature/chunk_index": [0],
        "videos/old/feature_suffix/chunk_index": [0],
    }
    path = episodes_dir / "episode-00000.parquet"
    pd.DataFrame(columns).to_parquet(path)

    stale_features = _drop_stale_episode_feature_columns(
        episodes_dir.parent, active_features={"old/feature_suffix"}
    )

    output_columns = pq.read_schema(path).names
    assert stale_features == {"old/feature", "old/feature/nested"}
    assert "stats/old/feature/max" not in output_columns
    assert "videos/old/feature/chunk_index" not in output_columns
    assert "stats/old/feature_suffix/max" in output_columns
    assert "videos/old/feature_suffix/chunk_index" in output_columns


def test_drop_stale_episode_feature_columns_rewrites_only_dirty_files(tmp_path):
    """Only episode metadata files containing stale feature columns are decoded and rewritten."""
    episodes_dir = tmp_path / "meta" / "episodes" / "chunk-000"
    episodes_dir.mkdir(parents=True)
    clean_path = episodes_dir / "episode-00000.parquet"
    dirty_path = episodes_dir / "episode-00001.parquet"

    pd.DataFrame({"stats/action/max": [1.0]}).to_parquet(clean_path)
    pd.DataFrame({"stats/action/max": [1.0], "stats/removed_feature/max": [2.0]}).to_parquet(dirty_path)

    with (
        patch("lerobot.datasets.dataset_tools.pq.read_table", wraps=pq.read_table) as mock_read_table,
        patch("lerobot.datasets.dataset_tools.pq.write_table", wraps=pq.write_table) as mock_write_table,
    ):
        stale_features = _drop_stale_episode_feature_columns(episodes_dir.parent, active_features={"action"})

    assert stale_features == {"removed_feature"}
    assert [call.args[-1] for call in mock_read_table.call_args_list] == [dirty_path]
    assert [call.args[-1] for call in mock_write_table.call_args_list] == [dirty_path]
    assert pq.read_schema(clean_path).names == ["stats/action/max"]
    assert "stats/removed_feature/max" not in pq.read_schema(dirty_path).names


def test_remove_feature_cleans_stale_episode_metadata(sample_dataset, tmp_path):
    """Removing a feature also removes its episode metadata and video artifacts."""
    camera_key = "observation.images.top"
    source_episode_path = sample_dataset.root / "meta/episodes/chunk-000/file-000.parquet"
    episode_df = pd.read_parquet(source_episode_path)
    episode_df[f"stats/{camera_key}/max"] = episode_df["stats/action/max"].tolist()
    episode_df[f"videos/{camera_key}/chunk_index"] = 0
    episode_df.to_parquet(source_episode_path, index=False)

    output_dir = tmp_path / "without_camera"
    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(output_dir)

        dataset_without_camera = remove_feature(
            sample_dataset,
            feature_names=camera_key,
            output_dir=output_dir,
        )

    assert camera_key not in dataset_without_camera.meta.features
    assert camera_key not in dataset_without_camera.meta.stats
    assert camera_key not in dataset_without_camera.hf_dataset.column_names

    info = json.loads((output_dir / "meta/info.json").read_text())
    stats = json.loads((output_dir / "meta/stats.json").read_text())
    assert camera_key not in info["features"]
    assert camera_key not in stats

    episode_files = list((output_dir / "meta/episodes").glob("*/*.parquet"))
    assert episode_files
    for episode_file in episode_files:
        metadata_columns = pq.read_schema(episode_file).names
        assert not any(column.startswith(f"stats/{camera_key}/") for column in metadata_columns)
        assert not any(column.startswith(f"videos/{camera_key}/") for column in metadata_columns)

    assert not (output_dir / "videos" / camera_key).exists()


def test_delete_episodes_ignores_stale_episode_stats(sample_dataset, tmp_path, caplog):
    """Old datasets with stale per-episode stats are cleaned when reindexing."""
    source_episode_path = sample_dataset.root / "meta/episodes/chunk-000/file-000.parquet"
    source_episode = pd.read_parquet(source_episode_path)
    source_episode["stats/removed_feature/max"] = 1.0
    source_episode["stats/nested/removed_feature/max"] = 2.0
    source_episode["videos/removed_feature/chunk_index"] = 0
    source_episode.to_parquet(source_episode_path, index=False)

    output_dir = tmp_path / "filtered"
    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(output_dir)

        filtered_dataset = delete_episodes(
            sample_dataset,
            episode_indices=[1],
            output_dir=output_dir,
        )

    assert filtered_dataset.meta.total_episodes == 4
    assert "removed_feature" in caplog.text
    assert "nested/removed_feature" in caplog.text

    output_episode = pd.read_parquet(output_dir / "meta/episodes/chunk-000/file-000.parquet")
    assert "stats/removed_feature/max" not in output_episode.columns
    assert "stats/nested/removed_feature/max" not in output_episode.columns
    assert "videos/removed_feature/chunk_index" not in output_episode.columns

    # Active image statistics keep their channel-first shape and values.
    source_stats = source_episode.iloc[0]["stats/observation.images.top/max"]
    output_stats = output_episode.iloc[0]["stats/observation.images.top/max"]
    stats_field = pq.read_schema(source_episode_path).field("stats/observation.images.top/max")
    assert (
        pq.read_schema(output_dir / "meta/episodes/chunk-000/file-000.parquet")
        .field(stats_field.name)
        .type.equals(stats_field.type)
    )
    np.testing.assert_array_equal(np.asarray(output_stats).ravel(), np.asarray(source_stats).ravel())


def test_delete_consecutive_episodes(sample_dataset, tmp_path):
    """Test deleting consecutive episodes."""
    output_dir = tmp_path / "filtered"

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(output_dir)

        new_dataset = delete_episodes(
            sample_dataset,
            episode_indices=[1, 2, 3],
            output_dir=output_dir,
        )

    assert new_dataset.meta.total_episodes == 2
    assert new_dataset.meta.total_frames == 20

    episode_indices = sorted({int(idx.item()) for idx in new_dataset.hf_dataset["episode_index"]})
    assert episode_indices == [0, 1]


def test_delete_first_and_last_episodes(sample_dataset, tmp_path):
    """Test deleting first and last episodes."""
    output_dir = tmp_path / "filtered"

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(output_dir)

        new_dataset = delete_episodes(
            sample_dataset,
            episode_indices=[0, 4],
            output_dir=output_dir,
        )

    assert new_dataset.meta.total_episodes == 3
    assert new_dataset.meta.total_frames == 30

    episode_indices = sorted({int(idx.item()) for idx in new_dataset.hf_dataset["episode_index"]})
    assert episode_indices == [0, 1, 2]


@require_h264
@pytest.mark.parametrize("stream_copy", [True, False], ids=["stream-copy", "reencode"])
def test_delete_episodes_packed_videos(stream_copy, tmp_path, empty_lerobot_dataset_factory):
    """Both video paths retain the selected episodes and a continuous output timeline."""
    import av

    src_dataset = _make_packed_video_dataset(tmp_path / "src", empty_lerobot_dataset_factory)
    output_dir = tmp_path / "filtered"
    video_key = src_dataset.meta.video_keys[0]

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
        patch(
            "lerobot.datasets.dataset_tools._try_keep_episodes_from_video_by_stream_copy",
            wraps=_try_keep_episodes_from_video_by_stream_copy,
        ) as mock_stream_copy,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(output_dir)
        if not stream_copy:
            mock_stream_copy.return_value = False

        new_dataset = delete_episodes(src_dataset, [1, 3], output_dir=output_dir)

    mock_stream_copy.assert_called_once()

    assert new_dataset.meta.total_episodes == 3
    assert new_dataset.meta.total_frames == 30

    video_path = new_dataset.root / new_dataset.meta.get_video_file_path(0, video_key)
    with av.open(str(video_path)) as container:
        pts = [frame.pts for frame in container.decode(video=0)]
        ticks_per_frame = round(1 / (src_dataset.meta.fps * container.streams.video[0].time_base))
    assert len(pts) == 30
    assert [p - pts[0] for p in pts] == [i * ticks_per_frame for i in range(30)]

    source_frames = torch.stack([src_dataset[i][video_key] for i in range(src_dataset.meta.total_frames)])
    for new_ep, old_ep in enumerate([0, 2, 4]):
        for offset in range(10):
            source_index = old_ep * 10 + offset
            expected = source_frames[source_index]
            actual = new_dataset[new_ep * 10 + offset][video_key]
            if stream_copy:
                assert torch.equal(actual, expected)
            else:
                # Allow lossy pixel changes, but require the correct source frame, in order.
                errors = (source_frames - actual).abs().mean(dim=(1, 2, 3))
                assert errors.argmin().item() == source_index


@require_h264
def test_stream_copy_declines_when_boundaries_are_not_gop_aligned(tmp_path, empty_lerobot_dataset_factory):
    """A range starting mid-GOP is refused so the caller can re-encode instead."""
    src_dataset = _make_packed_video_dataset(tmp_path / "src", empty_lerobot_dataset_factory)
    video_key = src_dataset.meta.video_keys[0]
    src_video_path = src_dataset.root / src_dataset.meta.get_video_file_path(0, video_key)
    output_path = tmp_path / "declined.mp4"

    # Frame 3 sits inside the first episode's GOP rather than on its boundary.
    assert not _try_keep_episodes_from_video_by_stream_copy(
        src_video_path, output_path, [(3, 10)], src_dataset.meta.fps
    )
    assert not output_path.exists(), "declining must not leave a partial file behind"


@require_h264
def test_stream_copy_declines_open_gop_keyframes(tmp_path):
    """Keyframes followed by leading pictures are not clean cut points.

    In an open GOP the pictures after a keyframe in decode order can be presented before it and
    reference the previous GOP, so the keyframe's packet index is not its frame index.
    """
    import av

    fps = 30
    # 64 frames, 64x64, x264: keyint=16:min-keyint=16:open-gop=1:bframes=3:b-adapt=0:scenecut=0.
    src_video_path = Path(__file__).parent.parent / "artifacts" / "encoded_videos" / "open_gop_h264.mp4"

    with av.open(str(src_video_path)) as container:
        keyframe_indices = [
            i
            for i, packet in enumerate(p for p in container.demux(video=0) if p.size > 0)
            if packet.is_keyframe
        ]
    assert len(keyframe_indices) > 2, "fixture must contain mid-stream keyframes"

    output_path = tmp_path / "declined.mp4"
    assert not _try_keep_episodes_from_video_by_stream_copy(
        src_video_path, output_path, [(keyframe_indices[1], keyframe_indices[2])], fps
    )
    assert not output_path.exists()


def test_split_all_episodes_assigned(sample_dataset, tmp_path):
    """Test that all episodes can be explicitly assigned to splits."""
    splits = {
        "split1": [0, 1],
        "split2": [2, 3],
        "split3": [4],
    }

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"

        def mock_snapshot(repo_id, **kwargs):
            for split_name in splits:
                if split_name in repo_id:
                    return str(tmp_path / f"{sample_dataset.repo_id}_{split_name}")
            return str(kwargs.get("local_dir", tmp_path))

        mock_snapshot_download.side_effect = mock_snapshot

        result = split_dataset(
            sample_dataset,
            splits=splits,
            output_dir=tmp_path,
        )

    total_episodes = sum(ds.meta.total_episodes for ds in result.values())
    assert total_episodes == sample_dataset.meta.total_episodes


def test_modify_features_preserves_file_structure(sample_dataset, tmp_path):
    """Test that modifying features preserves chunk_idx and file_idx from source dataset."""
    feature_info = {"dtype": "float32", "shape": (1,), "names": None}

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"

        def mock_snapshot(repo_id, **kwargs):
            return str(kwargs.get("local_dir", tmp_path / repo_id.split("/")[-1]))

        mock_snapshot_download.side_effect = mock_snapshot

        # First split the dataset to create a non-zero starting chunk/file structure
        splits = split_dataset(
            sample_dataset,
            splits={"train": [0, 1, 2], "val": [3, 4]},
            output_dir=tmp_path / "splits",
        )

        train_dataset = splits["train"]

        # Get original chunk/file indices from first episode
        if train_dataset.meta.episodes is None:
            from lerobot.datasets.io_utils import load_episodes

            train_dataset.meta.episodes = load_episodes(train_dataset.meta.root)
        original_chunk_indices = [ep["data/chunk_index"] for ep in train_dataset.meta.episodes]
        original_file_indices = [ep["data/file_index"] for ep in train_dataset.meta.episodes]

        # Now add a feature to the split dataset
        modified_dataset = add_features(
            train_dataset,
            features={
                "reward": (
                    np.random.randn(train_dataset.meta.total_frames, 1).astype(np.float32),
                    feature_info,
                ),
            },
            output_dir=tmp_path / "modified",
        )

        # Check that chunk/file indices are preserved
        if modified_dataset.meta.episodes is None:
            from lerobot.datasets.io_utils import load_episodes

            modified_dataset.meta.episodes = load_episodes(modified_dataset.meta.root)
        new_chunk_indices = [ep["data/chunk_index"] for ep in modified_dataset.meta.episodes]
        new_file_indices = [ep["data/file_index"] for ep in modified_dataset.meta.episodes]

        assert new_chunk_indices == original_chunk_indices, "Chunk indices should be preserved"
        assert new_file_indices == original_file_indices, "File indices should be preserved"
        assert "reward" in modified_dataset.meta.features


@pytest.fixture
def mixed_task_dataset(
    tmp_path: Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> LeRobotDataset:
    """Finalize a tiny local numeric dataset with shared or separate physical data files."""
    multiple_files = getattr(request, "param", False)
    if multiple_files:
        # Exercise real file rotation without generating megabytes of frame values and statistics.
        monkeypatch.setattr("lerobot.datasets.dataset_writer.get_file_size_in_mb", lambda _path: 1)
    return _record_task_dataset(
        tmp_path, [["pick", "place", "pick"], ["wait", "carry", "wait"], ["inspect"]], multiple_files
    )


def _record_task_dataset(
    tmp_path: Path, episode_tasks: list[list[str]], multiple_files: bool = False
) -> LeRobotDataset:
    dataset = LeRobotDataset.create(
        DUMMY_REPO_ID,
        fps=DEFAULT_FPS,
        root=tmp_path / "mixed_tasks",
        features={
            "action": {"dtype": "float32", "shape": (2,), "names": None},
            "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
        },
        use_videos=False,
        video_backend="pyav",
        data_files_size_in_mb=1 if multiple_files else None,
    )
    for ep_idx, tasks in enumerate(episode_tasks):
        for frame_idx, task in enumerate(tasks):
            dataset.add_frame(
                {
                    "action": np.array([ep_idx * 10, frame_idx], dtype=np.float32),
                    "observation.state": np.array([ep_idx, frame_idx], dtype=np.float32),
                    "task": task,
                }
            )
        dataset.save_episode()
    dataset.finalize()
    return dataset


def _snapshot_non_task_data(root: Path) -> dict:
    """Capture physical file membership and values without task-related fields or reader caches."""
    snapshot = {}
    for directory, column in [(root / "data", "task_index"), (root / "meta" / "episodes", "tasks")]:
        for path in directory.rglob("*.parquet"):
            snapshot[str(path.relative_to(root))] = pq.read_table(path).drop([column]).to_pylist()
    for path in (root / "meta").iterdir():
        if path.is_file() and path.name != "tasks.parquet":
            if path.name == "info.json":
                info = json.loads(path.read_text())
                info.pop("total_tasks")
                snapshot[path.name] = info
            else:
                snapshot[path.name] = path.read_bytes()
    return snapshot


def _assert_modified_task_labels(dataset: LeRobotDataset, expected: list[list[str]], snapshot: dict) -> None:
    """Check physical metadata, every frame, the returned view, and a fresh full-root reader."""
    root = dataset.root
    assert _snapshot_non_task_data(root) == snapshot
    tasks = sorted({task for episode in expected for task in episode})
    task_table = pd.read_parquet(root / "meta" / "tasks.parquet")
    assert task_table.index.name == "task"
    assert task_table.index.tolist() == tasks
    assert task_table["task_index"].tolist() == list(range(len(tasks)))
    assert json.loads((root / "meta" / "info.json").read_text())["total_tasks"] == len(tasks)

    physical_frames = [
        row for path in sorted((root / "data").rglob("*.parquet")) for row in pq.read_table(path).to_pylist()
    ]
    flat_expected = [task for episode in expected for task in episode]
    assert [tasks[row["task_index"]] for row in physical_frames] == flat_expected
    physical_episodes = [
        row
        for path in sorted((root / "meta" / "episodes").rglob("*.parquet"))
        for row in pq.read_table(path).to_pylist()
    ]
    assert len(physical_episodes) == len(expected)
    for row in physical_episodes:
        assert set(row["tasks"]) == set(expected[row["episode_index"]])
        assert len(row["tasks"]) == len(set(row["tasks"]))

    for view in (dataset, LeRobotDataset(DUMMY_REPO_ID, root=root, video_backend="pyav")):
        pd.testing.assert_frame_equal(view.meta.tasks, task_table)
        assert view.meta.total_tasks == len(tasks)
        for ep_idx, episode in enumerate(expected):
            assert set(view.meta.episodes[ep_idx]["tasks"]) == set(episode)
        visible_episodes = view.episodes if view.episodes is not None else range(len(expected))
        visible_tasks = [task for ep_idx in visible_episodes for task in expected[ep_idx]]
        assert len(view) == len(visible_tasks)
        for idx, task in enumerate(visible_tasks):
            item = view[idx]
            assert item["task"] == task
            assert item["task_index"].item() == tasks.index(task)


def _reopen_with_first_episode_tasks(root: Path, metadata_tasks: list[str]) -> LeRobotDataset:
    for path in (root / "meta" / "episodes").rglob("*.parquet"):
        table = pd.read_parquet(path)
        table["tasks"] = table.apply(
            lambda row: metadata_tasks if row["episode_index"] == 0 else row["tasks"], axis=1
        )
        table.to_parquet(path, index=False)
    return LeRobotDataset(DUMMY_REPO_ID, root=root, video_backend="pyav")


@pytest.mark.parametrize("metadata_tasks", [["pick", "place"], ["place", "pick"]])
@pytest.mark.parametrize(
    "operations, expected",
    [
        (
            {"task_replacements": {"place": "drop"}},
            [["pick", "drop", "pick"], ["wait", "carry", "wait"], ["inspect"]],
        ),
        (
            {"task_replacements": {"pick": "lift"}},
            [["lift", "place", "lift"], ["wait", "carry", "wait"], ["inspect"]],
        ),
        (
            {"task_replacements": {"inspect": "review"}},
            [["pick", "place", "pick"], ["wait", "carry", "wait"], ["review"]],
        ),
        (
            {"episode_tasks": {2: "review"}},
            [["pick", "place", "pick"], ["wait", "carry", "wait"], ["review"]],
        ),
        ({"new_task": "idle"}, [["idle"] * 3, ["idle"] * 3, ["idle"]]),
        ({"new_task": "idle", "episode_tasks": {0: "special"}}, [["special"] * 3, ["idle"] * 3, ["idle"]]),
        (
            {"new_task": "idle", "task_replacements": {"place": "drop"}},
            [["pick", "drop", "pick"], ["idle"] * 3, ["idle"]],
        ),
        (
            {"new_task": "idle", "task_replacements": {"place": "drop"}, "episode_tasks": {0: "place"}},
            [["place"] * 3, ["idle"] * 3, ["idle"]],
        ),
        (
            {"task_replacements": {"pick": "unused"}, "episode_tasks": {0: "place"}},
            [["place"] * 3, ["wait", "carry", "wait"], ["inspect"]],
        ),
        (
            {"task_replacements": {"pick": "done", "place": "done"}},
            [["done"] * 3, ["wait", "carry", "wait"], ["inspect"]],
        ),
        ({"task_replacements": {"pick": "place"}}, [["place"] * 3, ["wait", "carry", "wait"], ["inspect"]]),
        (
            {"task_replacements": {"pick": "place", "place": "pick"}},
            [["place", "pick", "place"], ["wait", "carry", "wait"], ["inspect"]],
        ),
        (
            {"task_replacements": {"pick": "place", "place": "drop"}},
            [["place", "drop", "place"], ["wait", "carry", "wait"], ["inspect"]],
        ),
        (
            {"new_task": "idle", "task_replacements": {"pick": "pick"}},
            [["pick", "place", "pick"], ["idle"] * 3, ["idle"]],
        ),
        (
            {"new_task": "", "episode_tasks": {}, "task_replacements": {"inspect": "review"}},
            [["pick", "place", "pick"], ["wait", "carry", "wait"], ["review"]],
        ),
        ({"episode_tasks": {0: ""}}, [[""] * 3, ["wait", "carry", "wait"], ["inspect"]]),
    ],
    ids=[
        "replace-place",
        "replace-pick",
        "replace-other-episode",
        "override-other-episode",
        "default",
        "default-override",
        "replacement-default",
        "all-modes",
        "suppressed-target",
        "many-to-one",
        "existing-target",
        "swap",
        "chain",
        "identity",
        "empty-default",
        "empty-override",
    ],
)
def test_modify_tasks_mixed_frames(
    mixed_task_dataset: LeRobotDataset, metadata_tasks: list[str], operations: dict, expected: list[list[str]]
) -> None:
    """Episode metadata order must not choose frame labels or change episode-level precedence."""
    root = mixed_task_dataset.root
    dataset = _reopen_with_first_episode_tasks(root, metadata_tasks)
    assert dataset[1]["task"] == "place"  # Preload the reader before modifying disk.
    reader = dataset.reader
    snapshot = _snapshot_non_task_data(root)

    assert modify_tasks(dataset, **operations) is dataset

    assert dataset.reader is reader
    assert dataset.root == root
    assert dataset.repo_id == DUMMY_REPO_ID
    expected_metadata = list(dict.fromkeys(expected[0]))
    if metadata_tasks == ["place", "pick"]:
        expected_metadata.reverse()
    assert dataset.meta.episodes[0]["tasks"] == expected_metadata
    _assert_modified_task_labels(dataset, expected, snapshot)


@pytest.mark.parametrize(
    "mixed_task_dataset", [False, True], indirect=True, ids=["shared-file", "multiple-files"]
)
def test_modify_tasks_mixed_lifecycle(mixed_task_dataset: LeRobotDataset) -> None:
    """Editing a lazy finalized object and then a selected reader preserves the whole-root contract."""
    dataset = mixed_task_dataset
    root = dataset.root
    data_files = list((root / "data").rglob("*.parquet"))
    assert len(data_files) == (3 if dataset.meta.data_files_size_in_mb == 1 else 1)
    assert dataset.reader is None
    snapshot = _snapshot_non_task_data(root)
    assert modify_tasks(dataset, task_replacements={"place": "drop", "inspect": "pick up"}) is dataset
    assert dataset.reader is None
    _assert_modified_task_labels(
        dataset, [["pick", "drop", "pick"], ["wait", "carry", "wait"], ["pick up"]], snapshot
    )

    selected = LeRobotDataset(
        DUMMY_REPO_ID, root=root, episodes=[1], video_backend="pyav", delta_timestamps={"action": [0.0]}
    )
    assert selected[1]["task"] == "carry"
    reader = selected.reader
    assert modify_tasks(selected, task_replacements={"carry": "move", "pick": "lift"}) is selected
    assert selected.reader is reader
    assert selected.episodes == [1]
    assert selected[0]["action"].shape[0] == 1  # Temporal settings survive reader refresh.
    _assert_modified_task_labels(
        selected, [["lift", "drop", "lift"], ["wait", "move", "wait"], ["pick up"]], snapshot
    )


@pytest.mark.parametrize(
    "operations, error",
    [
        ({}, "Must specify at least one"),
        ({"new_task": "", "episode_tasks": {}, "task_replacements": {}}, "Must specify at least one"),
        ({"episode_tasks": {-1: "bad"}}, "Invalid episode indices"),
        ({"episode_tasks": {3: "bad"}}, "Invalid episode indices"),
        ({"task_replacements": {"unknown": "bad"}, "episode_tasks": {0: "override"}}, "unknown tasks"),
    ],
)
def test_modify_tasks_rejects_before_writing(
    mixed_task_dataset: LeRobotDataset, operations: dict, error: str
) -> None:
    """Invalid arguments leave all physical dataset files unchanged."""
    _assert_task_edit_rejected(mixed_task_dataset, operations, error)


def _assert_task_edit_rejected(dataset: LeRobotDataset, operations: dict, error: str) -> None:
    """Require a validation error without any physical dataset changes."""
    root = dataset.root
    before = {
        path: path.read_bytes()
        for directory in [root / "data", root / "meta"]
        for path in directory.rglob("*")
        if path.is_file()
    }
    with pytest.raises(ValueError, match=error):
        modify_tasks(dataset, **operations)
    assert {
        path: path.read_bytes()
        for directory in [root / "data", root / "meta"]
        for path in directory.rglob("*")
        if path.is_file()
    } == before


def test_modify_tasks_empty_episode_metadata(mixed_task_dataset: LeRobotDataset) -> None:
    """Retain the no-task error for unresolved empty metadata before any write."""
    from lerobot.datasets.io_utils import load_episodes

    dataset = mixed_task_dataset
    for path in (dataset.root / "meta" / "episodes").rglob("*.parquet"):
        table = pd.read_parquet(path)
        table["tasks"] = table.apply(lambda row: [] if row["episode_index"] == 0 else row["tasks"], axis=1)
        table.to_parquet(path, index=False)
    dataset.meta.episodes = load_episodes(dataset.root)
    _assert_task_edit_rejected(dataset, {"episode_tasks": {2: "review"}}, "Episode 0 has no task")


@pytest.fixture
def empty_label_dataset(tmp_path: Path) -> LeRobotDataset:
    root = _record_task_dataset(tmp_path, [[""], ["wait"]]).root
    dataset = LeRobotDataset(DUMMY_REPO_ID, root=root, video_backend="pyav")
    assert dataset.meta.episodes[0]["tasks"] == [""]
    return dataset


@pytest.mark.parametrize(
    "operations", [{"episode_tasks": {1: "stop"}}, {"task_replacements": {"wait": "stop"}}]
)
def test_modify_tasks_unresolved_empty_label(empty_label_dataset: LeRobotDataset, operations: dict) -> None:
    _assert_task_edit_rejected(empty_label_dataset, operations, "Episode 0 has no task")


@pytest.mark.parametrize(
    "operations, expected",
    [
        ({"task_replacements": {"": "pick"}}, [["pick"], ["wait"]]),
        ({"episode_tasks": {0: "pick"}}, [["pick"], ["wait"]]),
        ({"new_task": "pick"}, [["pick"], ["pick"]]),
        ({"task_replacements": {"": "pick", "wait": ""}}, [["pick"], [""]]),
    ],
)
def test_modify_tasks_repair_empty_label(
    empty_label_dataset: LeRobotDataset, operations: dict, expected: list[list[str]]
) -> None:
    snapshot = _snapshot_non_task_data(empty_label_dataset.root)
    _assert_modified_task_labels(modify_tasks(empty_label_dataset, **operations), expected, snapshot)


@pytest.mark.parametrize("metadata_tasks", [["", "pick"], ["pick", ""]])
@pytest.mark.parametrize(
    "operations, expected",
    [
        ({"episode_tasks": {1: "stop"}}, [["", "pick"], ["stop"]]),
        ({"task_replacements": {"pick": "lift"}, "new_task": "idle"}, [["", "lift"], ["idle"]]),
    ],
)
def test_modify_tasks_mixed_empty_label(
    tmp_path: Path, metadata_tasks: list[str], operations: dict, expected: list[list[str]]
) -> None:
    root = _record_task_dataset(tmp_path, [["", "pick"], ["wait"]]).root
    dataset = _reopen_with_first_episode_tasks(root, metadata_tasks)
    snapshot = _snapshot_non_task_data(root)
    _assert_modified_task_labels(modify_tasks(dataset, **operations), expected, snapshot)


def test_modify_tasks_mixed_cli(mixed_task_dataset: LeRobotDataset) -> None:
    """Run real CLI parsing and dispatch offline against a disposable mixed-task dataset."""
    root = mixed_task_dataset.root
    snapshot = _snapshot_non_task_data(root)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "lerobot.scripts.lerobot_edit_dataset",
            "--repo_id",
            DUMMY_REPO_ID,
            "--root",
            str(root),
            "--operation.type",
            "modify_tasks",
            "--operation.task_replacements",
            '{"place": "drop"}',
            "--push_to_hub",
            "false",
        ],
        env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    reopened = LeRobotDataset(DUMMY_REPO_ID, root=root, video_backend="pyav")
    _assert_modified_task_labels(
        reopened, [["pick", "drop", "pick"], ["wait", "carry", "wait"], ["inspect"]], snapshot
    )


def test_modify_tasks_single_task_for_all(sample_dataset):
    """Test setting a single task for all episodes."""
    new_task = "Pick up the cube and place it"

    modified_dataset = modify_tasks(sample_dataset, new_task=new_task)

    # Verify all episodes have the new task
    assert len(modified_dataset.meta.tasks) == 1
    assert new_task in modified_dataset.meta.tasks.index

    # Verify task_index is 0 for all frames (only one task)
    for i in range(len(modified_dataset)):
        item = modified_dataset[i]
        assert item["task_index"].item() == 0
        assert item["task"] == new_task


def test_modify_tasks_episode_specific(sample_dataset):
    """Test setting different tasks for specific episodes."""
    episode_tasks = {
        0: "Task A",
        1: "Task B",
        2: "Task A",
        3: "Task C",
        4: "Task B",
    }

    modified_dataset = modify_tasks(sample_dataset, episode_tasks=episode_tasks)

    # Verify correct number of unique tasks
    unique_tasks = set(episode_tasks.values())
    assert len(modified_dataset.meta.tasks) == len(unique_tasks)

    # Verify each episode has the correct task
    for ep_idx, expected_task in episode_tasks.items():
        ep_data = modified_dataset.meta.episodes[ep_idx]
        assert ep_data["tasks"][0] == expected_task


def test_modify_tasks_default_with_overrides(sample_dataset):
    """Test setting a default task with specific overrides."""
    default_task = "Default task"
    override_task = "Special task"
    episode_tasks = {2: override_task, 4: override_task}

    modified_dataset = modify_tasks(
        sample_dataset,
        new_task=default_task,
        episode_tasks=episode_tasks,
    )

    # Verify correct number of unique tasks
    assert len(modified_dataset.meta.tasks) == 2
    assert default_task in modified_dataset.meta.tasks.index
    assert override_task in modified_dataset.meta.tasks.index

    # Verify episodes have correct tasks
    for ep_idx in range(5):
        ep_data = modified_dataset.meta.episodes[ep_idx]
        if ep_idx in episode_tasks:
            assert ep_data["tasks"][0] == override_task
        else:
            assert ep_data["tasks"][0] == default_task


def test_modify_tasks_replacements(sample_dataset):
    """Test replacing task strings based on their current values."""
    modified_dataset = modify_tasks(
        sample_dataset,
        task_replacements={
            "task_0": "Pick the cube",
            "task_1": "Place the cube",
        },
    )

    assert len(modified_dataset.meta.tasks) == 2
    assert "Pick the cube" in modified_dataset.meta.tasks.index
    assert "Place the cube" in modified_dataset.meta.tasks.index

    for ep_idx in range(5):
        expected_task = "Pick the cube" if ep_idx % 2 == 0 else "Place the cube"
        assert modified_dataset.meta.episodes[ep_idx]["tasks"][0] == expected_task


def test_modify_tasks_replacements_with_episode_overrides(sample_dataset):
    """Test that explicit episode overrides take precedence over replacements."""
    modified_dataset = modify_tasks(
        sample_dataset,
        task_replacements={
            "task_0": "Pick the cube",
            "task_1": "Place the cube",
        },
        episode_tasks={1: "Inspect the cube"},
    )

    assert modified_dataset.meta.episodes[0]["tasks"][0] == "Pick the cube"
    assert modified_dataset.meta.episodes[1]["tasks"][0] == "Inspect the cube"
    assert modified_dataset.meta.episodes[3]["tasks"][0] == "Place the cube"
    assert len(modified_dataset.meta.tasks) == 3


def test_modify_tasks_default_task_and_replacements(sample_dataset):
    """Test that new_task acts as the default for episodes not matched by task_replacements."""
    modified_dataset = modify_tasks(
        sample_dataset,
        new_task="Default task",
        task_replacements={"task_0": "Pick the cube"},
    )

    for ep_idx in range(5):
        expected_task = "Pick the cube" if ep_idx % 2 == 0 else "Default task"
        assert modified_dataset.meta.episodes[ep_idx]["tasks"][0] == expected_task
    assert len(modified_dataset.meta.tasks) == 2


def test_modify_tasks_no_task_specified(sample_dataset):
    """Test error when no task is specified."""
    with pytest.raises(
        ValueError, match="Must specify at least one of new_task, episode_tasks, or task_replacements"
    ):
        modify_tasks(sample_dataset)


def test_modify_tasks_invalid_episode_indices(sample_dataset):
    """Test error with invalid episode indices."""
    with pytest.raises(ValueError, match="Invalid episode indices"):
        modify_tasks(sample_dataset, episode_tasks={10: "Task", 20: "Task"})


def test_modify_tasks_invalid_task_replacements(sample_dataset):
    """Test error when task replacements refer to unknown task strings."""
    with pytest.raises(ValueError, match="Task replacements reference unknown tasks"):
        modify_tasks(sample_dataset, task_replacements={"missing_task": "New task"})


def test_modify_tasks_updates_info_json(sample_dataset):
    """Test that total_tasks is updated in info.json."""
    episode_tasks = {0: "Task A", 1: "Task B", 2: "Task C", 3: "Task A", 4: "Task B"}

    modified_dataset = modify_tasks(sample_dataset, episode_tasks=episode_tasks)

    # Verify total_tasks is updated
    assert modified_dataset.meta.total_tasks == 3


def test_modify_tasks_preserves_other_metadata(sample_dataset):
    """Test that modifying tasks preserves other metadata."""
    original_frames = sample_dataset.meta.total_frames
    original_episodes = sample_dataset.meta.total_episodes
    original_fps = sample_dataset.meta.fps

    modified_dataset = modify_tasks(sample_dataset, new_task="New task")

    # Verify other metadata is preserved
    assert modified_dataset.meta.total_frames == original_frames
    assert modified_dataset.meta.total_episodes == original_episodes
    assert modified_dataset.meta.fps == original_fps


def test_modify_tasks_task_index_correct(sample_dataset):
    """Test that task_index values are correct in data files."""
    # Create tasks that will have predictable indices (sorted alphabetically)
    episode_tasks = {
        0: "Alpha task",  # Will be index 0
        1: "Beta task",  # Will be index 1
        2: "Alpha task",  # Will be index 0
        3: "Gamma task",  # Will be index 2
        4: "Beta task",  # Will be index 1
    }

    modified_dataset = modify_tasks(sample_dataset, episode_tasks=episode_tasks)

    # Verify task indices are correct
    task_to_expected_idx = {
        "Alpha task": 0,
        "Beta task": 1,
        "Gamma task": 2,
    }

    for i in range(len(modified_dataset)):
        item = modified_dataset[i]
        ep_idx = item["episode_index"].item()
        expected_task = episode_tasks[ep_idx]
        expected_idx = task_to_expected_idx[expected_task]
        assert item["task_index"].item() == expected_idx
        assert item["task"] == expected_task


def test_modify_tasks_in_place(sample_dataset):
    """Test that modify_tasks modifies the dataset in-place."""
    original_root = sample_dataset.root

    modified_dataset = modify_tasks(sample_dataset, new_task="New task")

    # Verify same instance is returned and root is unchanged
    assert modified_dataset is sample_dataset
    assert modified_dataset.root == original_root


def test_modify_tasks_keeps_original_when_not_overridden(sample_dataset):
    """Test that original tasks are kept when using episode_tasks without new_task."""
    from lerobot.datasets.io_utils import load_episodes

    # Ensure episodes metadata is loaded
    if sample_dataset.meta.episodes is None:
        sample_dataset.meta.episodes = load_episodes(sample_dataset.meta.root)

    # Get original tasks for episodes not being overridden
    original_task_ep0 = sample_dataset.meta.episodes[0]["tasks"][0]
    original_task_ep1 = sample_dataset.meta.episodes[1]["tasks"][0]

    # Only override episodes 2, 3, 4
    episode_tasks = {2: "New Task A", 3: "New Task B", 4: "New Task A"}

    modified_dataset = modify_tasks(sample_dataset, episode_tasks=episode_tasks)

    # Verify original tasks are kept for episodes 0 and 1
    assert modified_dataset.meta.episodes[0]["tasks"][0] == original_task_ep0
    assert modified_dataset.meta.episodes[1]["tasks"][0] == original_task_ep1

    # Verify new tasks for overridden episodes
    assert modified_dataset.meta.episodes[2]["tasks"][0] == "New Task A"
    assert modified_dataset.meta.episodes[3]["tasks"][0] == "New Task B"
    assert modified_dataset.meta.episodes[4]["tasks"][0] == "New Task A"


def test_convert_image_to_video_dataset(tmp_path):
    """Test converting lerobot/pusht_image dataset to video format."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    # Load the actual lerobot/pusht_image dataset (only first 2 episodes for speed)
    source_dataset = LeRobotDataset("lerobot/pusht_image", episodes=[0, 1])

    output_dir = tmp_path / "pusht_video"

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(output_dir)

        # Verify source dataset has images, not videos
        assert len(source_dataset.meta.video_keys) == 0
        assert "observation.image" in source_dataset.meta.features

        # Convert to video dataset (only first 2 episodes for speed)
        video_dataset = convert_image_to_video_dataset(
            dataset=source_dataset,
            output_dir=output_dir,
            repo_id="lerobot/pusht_video",
            rgb_encoder=RGBEncoderConfig(
                vcodec="libsvtav1",
                pix_fmt="yuv420p",
                g=2,
                crf=30,
            ),
            episode_indices=[0, 1],
            num_workers=2,
        )

        # Verify new dataset has videos
        assert len(video_dataset.meta.video_keys) > 0
        assert "observation.image" in video_dataset.meta.video_keys

        # Verify correct number of episodes and frames (2 episodes)
        assert video_dataset.meta.total_episodes == 2
        # Compare against the actual number of frames in the loaded episodes, not metadata total
        assert len(video_dataset) == len(source_dataset)

        # Verify video files exist
        for ep_idx in range(video_dataset.meta.total_episodes):
            for video_key in video_dataset.meta.video_keys:
                video_path = video_dataset.root / video_dataset.meta.get_video_file_path(ep_idx, video_key)
                assert video_path.exists(), f"Video file should exist: {video_path}"

        # Verify we can load the dataset and access it
        assert len(video_dataset) == video_dataset.meta.total_frames

        # Test that we can actually get an item from the video dataset
        item = video_dataset[0]
        assert "observation.image" in item
        assert "action" in item

        # Cleanup
        import shutil

        if output_dir.exists():
            shutil.rmtree(output_dir)


def test_convert_image_to_video_dataset_subset_episodes(tmp_path):
    """Test converting only specific episodes from lerobot/pusht_image to video format."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    # Load the actual lerobot/pusht_image dataset (only first 3 episodes)
    source_dataset = LeRobotDataset("lerobot/pusht_image", episodes=[0, 1, 2])

    output_dir = tmp_path / "pusht_video_subset"

    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(output_dir)

        # Convert only episode 0 to video (subset of loaded episodes)
        episode_indices = [0]

        video_dataset = convert_image_to_video_dataset(
            dataset=source_dataset,
            output_dir=output_dir,
            repo_id="lerobot/pusht_video_subset",
            episode_indices=episode_indices,
            num_workers=2,
        )

        # Verify correct number of episodes
        assert video_dataset.meta.total_episodes == len(episode_indices)

        # Verify video files exist for selected episodes
        assert len(video_dataset.meta.video_keys) > 0
        assert "observation.image" in video_dataset.meta.video_keys

        # Cleanup
        import shutil

        if output_dir.exists():
            shutil.rmtree(output_dir)


@require_libsvtav1
@require_hevc
def test_convert_image_to_video_dataset_depth(tmp_path, empty_lerobot_dataset_factory):
    """Depth image features convert to depth videos using the depth encoder.

    Mirrors :func:`test_convert_image_to_video_dataset` but with a small local
    image dataset that mixes an RGB camera with a depth camera, so the
    ``depth_keys`` → ``depth_encoder`` routing and ``is_depth_map`` preservation
    are exercised end-to-end.
    """
    features = {
        "action": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
        "observation.images.cam": {
            "dtype": "image",
            "shape": (64, 96, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.depth": {
            "dtype": "image",
            "shape": (64, 96, 1),
            "names": ["height", "width", "channels"],
            "info": {"is_depth_map": True},
        },
    }
    source_dataset = empty_lerobot_dataset_factory(
        root=tmp_path / "img_ds",
        features=features,
        use_videos=False,
    )

    add_frames(source_dataset, num_frames=4)
    source_dataset.save_episode()
    source_dataset.finalize()

    # Source is an image dataset with the depth marker on the depth camera.
    assert len(source_dataset.meta.video_keys) == 0
    assert "observation.images.depth" in source_dataset.meta.depth_keys

    output_dir = tmp_path / "video_ds"
    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(output_dir)

        # Use non-default quantization params so the persisted metadata must
        # come from the depth encoder (not RGB encoder defaults).
        depth_encoder = DepthEncoderConfig(
            vcodec="hevc",
            pix_fmt="gray12le",
            g=2,
            crf=30,
            depth_min=0.05,
            depth_max=8.0,
            shift=2.0,
            use_log=False,
        )
        video_dataset = convert_image_to_video_dataset(
            dataset=source_dataset,
            output_dir=output_dir,
            repo_id="dummy/depth_video",
            rgb_encoder=RGBEncoderConfig(vcodec="libsvtav1", pix_fmt="yuv420p", g=2, crf=30),
            depth_encoder=depth_encoder,
            num_workers=1,
        )

    # Both cameras are now videos, and the depth marker survived the conversion.
    assert "observation.images.cam" in video_dataset.meta.video_keys
    assert "observation.images.depth" in video_dataset.meta.video_keys
    assert "observation.images.depth" in video_dataset.meta.depth_keys
    assert "observation.images.cam" not in video_dataset.meta.depth_keys

    depth_path = video_dataset.root / video_dataset.meta.get_video_file_path(0, "observation.images.depth")
    assert depth_path.exists(), f"Depth video file should exist: {depth_path}"

    # The persisted depth-video metadata must carry the depth quantization params
    # from the depth encoder (so frames dequantize correctly on read), and the RGB
    # camera must not be marked as a depth map.
    persisted_info = load_info(video_dataset.root)
    depth_info = persisted_info.features["observation.images.depth"]["info"]
    assert depth_info["is_depth_map"] is True
    assert DepthEncoderConfig.from_video_info(depth_info) == depth_encoder

    cam_info = persisted_info.features["observation.images.cam"]["info"]
    assert cam_info.get("is_depth_map") is False
    assert "video.codec" in cam_info


# ─── reencode_dataset ─────────────────────────────────────────────────


@require_hevc
def test_reencode_dataset_depth_uses_depth_encoder(tmp_path, empty_lerobot_dataset_factory):
    """Depth videos are re-encoded with the depth encoder and keep their depth metadata.

    Depth-focused companion to :func:`test_reencode_dataset_multi_key_multiprocessing`.
    """
    initial_cfg = DepthEncoderConfig(vcodec="hevc", pix_fmt="gray12le", g=2, crf=30)
    dataset = empty_lerobot_dataset_factory(
        root=tmp_path / "ds",
        features=DUMMY_DEPTH_FEATURES,
        use_videos=True,
        depth_encoder=initial_cfg,
    )

    add_frames(dataset, num_frames=4)
    dataset.save_episode()
    dataset.finalize()

    assert DUMMY_DEPTH_KEY in dataset.meta.depth_keys

    target_cfg = DepthEncoderConfig(vcodec="hevc", pix_fmt="gray12le", g=6, crf=23)
    result = reencode_dataset(dataset, depth_encoder=target_cfg, num_workers=0)

    assert result is dataset

    persisted_info = load_info(dataset.root)
    depth_info = persisted_info.features[DUMMY_DEPTH_KEY].get("info", {})
    # Re-encode applied the new codec parameters to the depth video ...
    assert DepthEncoderConfig.from_video_info(depth_info) == target_cfg
    # ... while preserving the depth marker.
    assert depth_info["is_depth_map"] is True


@require_libsvtav1
@require_h264
def test_reencode_dataset_multi_key_multiprocessing(
    tmp_path, empty_lerobot_dataset_factory, features_factory
):
    """Re-encode a two-camera dataset with num_workers=2 and verify metadata refresh."""
    features = features_factory(use_videos=True)
    initial_cfg = RGBEncoderConfig(vcodec="libsvtav1", g=2, crf=30, preset=12)
    dataset = empty_lerobot_dataset_factory(
        root=tmp_path / "ds",
        features=features,
        use_videos=True,
        rgb_encoder=initial_cfg,
    )

    add_frames(dataset, num_frames=4)
    dataset.save_episode()
    add_frames(dataset, num_frames=4)
    dataset.save_episode()
    dataset.finalize()

    assert len(dataset.meta.video_keys) == 2

    target_cfg = RGBEncoderConfig(vcodec="h264", g=6, crf=23, pix_fmt="yuv420p")

    result = reencode_dataset(dataset, rgb_encoder=target_cfg, num_workers=2)

    assert result is dataset

    persisted_info = load_info(dataset.root)
    for vk in dataset.meta.video_keys:
        persisted_encoder = RGBEncoderConfig.from_video_info(persisted_info.features[vk].get("info", {}))
        assert persisted_encoder == target_cfg


def test_remove_camera_then_split_dataset(sample_dataset, tmp_path):
    """A removed camera must not leave stats that break a later split."""
    camera = "observation.images.top"
    clean = remove_feature(sample_dataset, feature_names=camera, output_dir=tmp_path / "clean")
    for path in (clean.root / "meta/episodes").glob("*/*.parquet"):
        assert not any(column.startswith(f"stats/{camera}/") for column in pq.read_schema(path).names)
    outputs = split_dataset(clean, splits={"train": [0, 2, 4], "val": [1, 3]}, output_dir=tmp_path / "splits")
    for name, expected in (("train", 3), ("val", 2)):
        output = outputs[name]
        assert output.num_episodes == expected
        assert output.num_frames == expected * 10
        assert camera not in output.meta.features
        assert camera not in output.meta.stats
        assert output[0]["action"].shape == (6,)
        for path in (output.root / "meta/episodes").glob("*/*.parquet"):
            assert not any(column.startswith(f"stats/{camera}/") for column in pq.read_schema(path).names)
    assert camera in sample_dataset.meta.features
    assert camera in sample_dataset.meta.stats
