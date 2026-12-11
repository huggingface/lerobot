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

import numpy as np
import pytest

pytest.importorskip("datasets")

import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_train_eval_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig

pytestmark = pytest.mark.dataset


def _write_action_episodes(root: Path, episodes: list[list[float]]) -> None:
    writer = LeRobotDataset.create(
        repo_id="local/split",
        fps=10,
        root=root,
        features={"action": {"dtype": "float32", "shape": (1,), "names": ["value"]}},
    )
    for episode in episodes:
        for value in episode:
            writer.add_frame({"task": "pick", "action": np.array([value], dtype=np.float32)})
        writer.save_episode()
    writer.finalize()


@pytest.mark.parametrize("storage_format", ["parquet", "lance"])
@pytest.mark.parametrize("held_out", [4.0, 100.0])
def test_training_split_stats_use_only_selected_frames(tmp_path: Path, held_out: float, storage_format: str):
    root = tmp_path / "recordings"
    # Unequal lengths distinguish the frame-weighted and episode-weighted means.
    _write_action_episodes(root, [[0.0], [2.0, 2.0, 2.0], [held_out, held_out]])
    if storage_format == "lance":
        convert = pytest.importorskip("lerobot_lancedb.convert").convert
        lance_root = tmp_path / "lance"
        convert(lance_root, root=root)
        root = lance_root
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="local/split", root=str(root), eval_split=1 / 3),
        policy=ACTConfig(device="cpu", chunk_size=1, n_action_steps=1),
    )
    default, _ = make_train_eval_datasets(cfg)
    stored_mean = (6 + 2 * held_out) / 6
    np.testing.assert_allclose(default.meta.stats["action"]["mean"], [stored_mean])
    cfg.dataset.use_train_split_stats = True
    train, val = make_train_eval_datasets(cfg)
    assert train.episodes == [0, 1]
    assert val.episodes == [2]
    for ds in (train, val):
        stats = ds.meta.stats["action"]
        for key, expected in {"mean": 1.5, "std": np.sqrt(0.75), "min": 0.0, "max": 2.0, "count": 4}.items():
            np.testing.assert_allclose(stats[key], [expected])
    # A new reader still sees the published dataset statistics.
    reloaded = LeRobotDataset("local/split", root=root)
    np.testing.assert_allclose(reloaded.meta.stats["action"]["mean"], [stored_mean])


def test_split_stats_require_recorded_episode_summaries(tmp_path: Path):
    root = tmp_path / "global-only"
    _write_action_episodes(root, [[0.0], [1.0]])
    path = next((root / "meta/episodes").glob("*/*.parquet"))
    table = pq.read_table(path)
    pq.write_table(table.drop_columns([k for k in table.column_names if k.startswith("stats/")]), path)

    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id="local/split", root=str(root), eval_split=0.5, use_train_split_stats=True
        ),
        policy=ACTConfig(device="cpu", chunk_size=1, n_action_steps=1),
    )
    with pytest.raises(ValueError, match="per-episode statistics"):
        make_train_eval_datasets(cfg)
    cfg.dataset.use_train_split_stats = False
    train, _ = make_train_eval_datasets(cfg)
    np.testing.assert_allclose(train.meta.stats["action"]["mean"], [0.5])


def test_split_stats_with_incomplete_episode_quantiles(tmp_path: Path):
    root = tmp_path / "quantiles"
    _write_action_episodes(root, [[0.0], [2.0], [100.0]])
    path = next((root / "meta/episodes").glob("*/*.parquet"))
    table = pq.read_table(path)
    # A global stats update can add a quantile missing from all or some episode summaries.
    table = table.drop_columns(["stats/action/q01"])
    column = "stats/action/q99"
    values = table[column].to_pylist()
    values[1] = None
    table = table.set_column(
        table.schema.get_field_index(column), column, pa.array(values, type=table[column].type)
    )
    pq.write_table(table, path)

    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id="local/split", root=str(root), eval_split=1 / 3, use_train_split_stats=True
        ),
        policy=ACTConfig(device="cpu", chunk_size=1, n_action_steps=1),
    )
    train, val = make_train_eval_datasets(cfg)
    for ds in (train, val):
        stats = ds.meta.stats["action"]
        np.testing.assert_allclose(stats["mean"], [1.0])
        np.testing.assert_allclose(stats["std"], [1.0])
        assert "q01" not in stats and "q99" not in stats
        np.testing.assert_allclose(stats["q90"], [2.0])


@pytest.mark.parametrize("missing_episode", [0, 128])
def test_split_stats_across_aggregation_batches(tmp_path: Path, missing_episode: int) -> None:
    root = tmp_path / "batched"
    # The last training episode starts a second 128-episode batch.
    episodes = [[float(i)] * (1 + i % 3) for i in range(129)]
    _write_action_episodes(root, episodes + [[100_000.0]])

    for path in (root / "meta/episodes").glob("*/*.parquet"):
        table = pq.read_table(path)
        episode_ids = table["episode_index"].to_pylist()
        if missing_episode not in episode_ids:
            continue
        column = "stats/action/q99"
        values = table[column].to_pylist()
        values[episode_ids.index(missing_episode)] = None
        table = table.set_column(
            table.schema.get_field_index(column), column, pa.array(values, type=table[column].type)
        )
        pq.write_table(table, path)
        break
    else:
        pytest.fail(f"Episode {missing_episode} was not found in the Parquet metadata")

    meta = LeRobotDataset("local/split", root=root).meta
    stats = meta.get_stats_for_episodes(list(range(len(episodes))))["action"]
    frames = np.concatenate(episodes)
    np.testing.assert_array_equal(stats["count"], [frames.size])
    expected = {"mean": frames.mean(), "std": frames.std(), "min": frames.min(), "max": frames.max()}
    for key, value in expected.items():
        np.testing.assert_allclose(stats[key], [value], rtol=1e-6)
    assert "q99" not in stats
    np.testing.assert_allclose(stats["q90"], [128.0])
