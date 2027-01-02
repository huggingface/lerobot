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
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from lerobot.configs import DEPTH_MILLIMETER_UNIT
from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import LeRobotDataset, StreamingLeRobotDataset, make_train_eval_datasets
from lerobot.datasets.io_utils import load_stats, write_stats
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.processor.rename_processor import rename_stats
from lerobot.utils.constants import IMAGENET_STATS

pytestmark = pytest.mark.dataset

REPO_ID = "local/subset_stats_test"


def _create_vector_dataset(
    root: Path,
    episode_values: list[float],
    frames_per_episode: int = 10,
    with_image: bool = False,
    with_depth: bool = False,
) -> Path:
    features: dict[str, dict] = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
        "observation.environment_state": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
        "action": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
    }
    if with_image:
        features["observation.images.top"] = {
            "dtype": "image",
            "shape": (8, 8, 3),
            "names": ["height", "width", "channels"],
        }
    if with_depth:
        features["observation.images.depth"] = {
            "dtype": "image",
            "shape": (8, 8, 1),
            "names": ["height", "width", "channels"],
            "info": {"is_depth_map": True},
        }

    ds = LeRobotDataset.create(
        repo_id=REPO_ID,
        fps=10,
        root=root,
        features=features,
        use_videos=False,
    )
    for ep_idx, val in enumerate(episode_values):
        vec = np.array([val, val], dtype=np.float32)
        for _ in range(frames_per_episode):
            frame: dict = {
                "observation.state": vec,
                "observation.environment_state": vec,
                "action": vec,
                "task": "pick",
            }
            if with_image:
                pixel = int(min(255, max(0, round(val))))
                frame["observation.images.top"] = np.full((8, 8, 3), pixel, dtype=np.uint8)
            if with_depth:
                frame["observation.images.depth"] = np.full((8, 8, 1), float(ep_idx + 1), dtype=np.float32)
            ds.add_frame(frame)
        ds.save_episode()
    ds.finalize()
    return root


def test_eval_split_excludes_eval_episodes_from_train_stats_and_normalizer(tmp_path):
    """Held-out eval episodes must not leak into train_dataset.meta.stats or policy normalizers."""
    root = _create_vector_dataset(tmp_path / "ds", [0.0, 0.0, 0.0, 100.0], frames_per_episode=10)

    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id=REPO_ID,
            root=str(root),
            eval_split=0.25,
            use_imagenet_stats=False,
        ),
        policy=ACTConfig(device="cpu", push_to_hub=False),
        output_dir=tmp_path / "out",
    )

    train_ds, eval_ds = make_train_eval_datasets(cfg)
    assert train_ds.episodes == [0, 1, 2]
    assert eval_ds is not None and eval_ds.episodes == [3]

    for key in ("observation.state", "action"):
        stats = train_ds.meta.stats[key]
        np.testing.assert_allclose(stats["mean"], [0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(stats["std"], [0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(stats["min"], [0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(stats["max"], [0.0, 0.0], atol=1e-6)
        np.testing.assert_array_equal(stats["count"], np.array([30]))

    policy = make_policy(cfg=cfg.policy, ds_meta=train_ds.meta, rename_map=cfg.rename_map)
    processor_stats = rename_stats(train_ds.meta.stats, cfg.rename_map)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        dataset_stats=processor_stats,
    )

    norm_step = next(s for s in preprocessor.steps if s.__class__.__name__ == "NormalizerProcessorStep")
    unnorm_step = next(s for s in postprocessor.steps if s.__class__.__name__ == "UnnormalizerProcessorStep")
    np.testing.assert_allclose(norm_step.stats["observation.state"]["mean"], [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(norm_step.stats["observation.state"]["max"], [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(unnorm_step.stats["action"]["mean"], [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(unnorm_step.stats["action"]["max"], [0.0, 0.0], atol=1e-6)


def test_lerobot_dataset_episodes_and_filter_recompute_stats(tmp_path):
    """Subsetting via episodes, duplicate episode indices, or episode_filter recomputes exact stats."""
    root = _create_vector_dataset(tmp_path / "ds", [10.0, 20.0, 100.0, 200.0], frames_per_episode=10)

    by_episodes = LeRobotDataset(REPO_ID, root=root, episodes=[0, 1])
    by_duplicates = LeRobotDataset(REPO_ID, root=root, episodes=[0, 0, 1])
    by_filter = LeRobotDataset(REPO_ID, root=root, episode_filter=lambda ep: ep["episode_index"] < 2)

    for ds in (by_episodes, by_duplicates, by_filter):
        stats = ds.meta.stats["observation.state"]
        np.testing.assert_allclose(stats["mean"], [15.0, 15.0], atol=1e-6)
        np.testing.assert_allclose(stats["std"], [5.0, 5.0], atol=1e-6)
        np.testing.assert_allclose(stats["min"], [10.0, 10.0], atol=1e-6)
        np.testing.assert_allclose(stats["max"], [20.0, 20.0], atol=1e-6)
        np.testing.assert_array_equal(stats["count"], np.array([20]))


def test_full_episodes_list_keeps_global_stats_without_recomputing(tmp_path):
    """Selecting all episodes or None uses meta/stats.json directly without reading episode parquet shards."""
    root = _create_vector_dataset(tmp_path / "ds", [0.0, 0.0, 0.0, 100.0], frames_per_episode=10)

    with patch("lerobot.datasets.dataset_metadata.pq.read_table", wraps=pq.read_table) as spy_read_table:
        full_none = LeRobotDataset(REPO_ID, root=root)
        full_explicit = LeRobotDataset(REPO_ID, root=root, episodes=[0, 1, 2, 3])
        episode_reads = [
            call for call in spy_read_table.call_args_list if "meta/episodes" in Path(call.args[0]).as_posix()
        ]
        assert episode_reads == []

    for ds in (full_none, full_explicit):
        stats = ds.meta.stats["observation.state"]
        np.testing.assert_allclose(stats["mean"], [25.0, 25.0], atol=1e-6)
        np.testing.assert_array_equal(stats["count"], np.array([40]))


def test_image_feature_stats_keep_channel_first_shape(tmp_path):
    """Image stats keep (C, 1, 1) shape after subset recomputation, and use_imagenet_stats still overrides them."""
    root = _create_vector_dataset(
        tmp_path / "ds", [0.0, 0.0, 0.0, 255.0], frames_per_episode=5, with_image=True
    )

    subset = LeRobotDataset(REPO_ID, root=root, episodes=[0, 1, 2])
    img_stats = subset.meta.stats["observation.images.top"]
    for stat_name in ("mean", "std", "min", "max"):
        assert img_stats[stat_name].shape == (3, 1, 1)
    np.testing.assert_allclose(img_stats["mean"], np.zeros((3, 1, 1)), atol=1e-6)
    np.testing.assert_allclose(img_stats["max"], np.zeros((3, 1, 1)), atol=1e-6)

    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id=REPO_ID,
            root=str(root),
            eval_split=0.25,
            use_imagenet_stats=True,
        ),
        policy=ACTConfig(device="cpu", push_to_hub=False),
        output_dir=tmp_path / "out",
    )
    train_ds, _ = make_train_eval_datasets(cfg)
    for stat_type, expected in IMAGENET_STATS.items():
        assert torch.allclose(
            train_ds.meta.stats["observation.images.top"][stat_type],
            torch.tensor(expected, dtype=torch.float32),
        )


def test_depth_stats_rescaled_after_subset_recomputation(tmp_path):
    """Depth feature stats are rescaled once from recorded meters to requested millimeters after subsetting."""
    # Episode 0 has depth=1.0m, episode 1 has depth=2.0m, episode 2 has depth=3.0m
    root = _create_vector_dataset(tmp_path / "ds", [0.0, 0.0, 0.0], frames_per_episode=5, with_depth=True)

    subset = LeRobotDataset(REPO_ID, root=root, episodes=[0], depth_output_unit=DEPTH_MILLIMETER_UNIT)
    depth_stats = subset.meta.stats["observation.images.depth"]
    np.testing.assert_allclose(float(np.asarray(depth_stats["mean"]).reshape(-1)[0]), 1000.0, rtol=0.05)
    np.testing.assert_allclose(float(np.asarray(depth_stats["max"]).reshape(-1)[0]), 1000.0, rtol=0.05)


def test_missing_episode_stats_columns_falls_back_with_warning(tmp_path, caplog):
    """If episode metadata parquet has no stats/* columns, warn and keep global meta.stats."""
    root = _create_vector_dataset(tmp_path / "ds", [0.0, 0.0, 0.0, 100.0], frames_per_episode=5)

    for parquet_path in (root / "meta" / "episodes").glob("**/*.parquet"):
        table = pq.read_table(parquet_path)
        keep_cols = [col for col in table.column_names if not col.startswith("stats/")]
        pq.write_table(table.select(keep_cols), parquet_path)

    with caplog.at_level("WARNING"):
        subset = LeRobotDataset(REPO_ID, root=root, episodes=[0, 1, 2])

    assert any("stats" in rec.message.lower() for rec in caplog.records)
    np.testing.assert_allclose(subset.meta.stats["observation.state"]["mean"], [25.0, 25.0], atol=1e-6)
    np.testing.assert_array_equal(subset.meta.stats["observation.state"]["count"], np.array([20]))


def test_streaming_dataset_subset_recomputes_stats(tmp_path):
    """StreamingLeRobotDataset with an episode subset recomputes meta.stats for selected episodes only."""
    root = _create_vector_dataset(tmp_path / "ds", [0.0, 0.0, 0.0, 100.0], frames_per_episode=5)

    stream_ds = StreamingLeRobotDataset(REPO_ID, root=root, episodes=[0, 1, 2])
    stats = stream_ds.meta.stats["observation.state"]
    np.testing.assert_allclose(stats["mean"], [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(stats["max"], [0.0, 0.0], atol=1e-6)
    np.testing.assert_array_equal(stats["count"], np.array([15]))


def test_partial_null_episode_stats_falls_back_with_warning(tmp_path, caplog):
    """If an episode row has a null required stat key, warn and keep global meta.stats instead of KeyError."""
    root = _create_vector_dataset(tmp_path / "ds", [0.0, 0.0, 0.0, 100.0], frames_per_episode=5)

    for parquet_path in (root / "meta" / "episodes").glob("**/*.parquet"):
        table = pq.read_table(parquet_path)
        col_name = "stats/observation.state/mean"
        col_idx = table.schema.get_field_index(col_name)
        null_col = pa.array([None] * table.num_rows, type=table.schema.field(col_idx).type)
        pq.write_table(table.set_column(col_idx, col_name, null_col), parquet_path)

    with caplog.at_level("WARNING"):
        subset = LeRobotDataset(REPO_ID, root=root, episodes=[0, 1, 2])

    assert any("stats" in rec.message.lower() for rec in caplog.records)
    np.testing.assert_allclose(subset.meta.stats["observation.state"]["mean"], [25.0, 25.0], atol=1e-6)
    np.testing.assert_array_equal(subset.meta.stats["observation.state"]["count"], np.array([20]))


def test_preserves_quantile_keys_and_missing_features_from_global_stats(tmp_path, caplog):
    """Stat keys (e.g. q01..q99) or features absent from episode parquets are preserved from global stats with a warning."""
    root = _create_vector_dataset(tmp_path / "ds", [0.0, 0.0, 0.0, 100.0], frames_per_episode=5)

    # Simulate augment_dataset_quantile_stats.py: quantiles exist only in meta/stats.json.
    global_stats = load_stats(root)
    assert global_stats is not None
    for q_key, val in (("q01", 0.0), ("q10", 0.0), ("q50", 0.0), ("q90", 90.0), ("q99", 99.0)):
        global_stats["observation.state"][q_key] = np.array([val, val], dtype=np.float64)
    write_stats(global_stats, root)

    # Also drop one feature's stats/* columns from episode parquets to simulate partial coverage.
    for parquet_path in (root / "meta" / "episodes").glob("**/*.parquet"):
        table = pq.read_table(parquet_path)
        keep_cols = [
            col
            for col in table.column_names
            if not col.startswith("stats/observation.environment_state/")
            and not col.startswith("stats/observation.state/q")
        ]
        pq.write_table(table.select(keep_cols), parquet_path)

    with caplog.at_level("WARNING"):
        subset = LeRobotDataset(REPO_ID, root=root, episodes=[0, 1, 2])

    state_stats = subset.meta.stats["observation.state"]
    np.testing.assert_allclose(state_stats["mean"], [0.0, 0.0], atol=1e-6)
    np.testing.assert_array_equal(state_stats["count"], np.array([15]))
    np.testing.assert_allclose(state_stats["q01"], [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(state_stats["q99"], [99.0, 99.0], atol=1e-6)

    assert "observation.environment_state" in subset.meta.stats
    np.testing.assert_allclose(
        subset.meta.stats["observation.environment_state"]["mean"], [25.0, 25.0], atol=1e-6
    )
    assert any("global" in rec.message.lower() for rec in caplog.records)
