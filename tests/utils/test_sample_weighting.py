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

"""Tests for the sample weighting infrastructure."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

import datasets

from lerobot.datasets.multi_dataset import MultiLeRobotDataset
from lerobot.rewards.scoring import SignalDescriptor
from lerobot.utils.sample_weighting import (
    SampleWeighter,
    SampleWeightingConfig,
    UniformWeighter,
    make_sample_weighter,
)

pytestmark = pytest.mark.dataset

# =============================================================================
# Fixtures
# =============================================================================


class FakeScoreDataset:
    def __init__(self, scores: datasets.Dataset, descriptors: dict[str, SignalDescriptor]) -> None:
        self.scores = scores
        self.descriptors = descriptors
        episode_indices = scores["episode_index"]
        episodes = []
        for episode_index in range(max(episode_indices) + 1):
            indices = [
                index
                for index, episode in zip(scores["index"], episode_indices, strict=True)
                if episode == episode_index
            ]
            episodes.append({"dataset_from_index": min(indices), "dataset_to_index": max(indices) + 1})
        self.episodes = None
        self.meta = SimpleNamespace(
            total_frames=max(scores["index"]) + 1,
            total_episodes=max(episode_indices) + 1,
            episodes=episodes,
        )


@pytest.fixture(autouse=True)
def score_loaders(monkeypatch):
    from lerobot.rewards.sarm import rabc

    descriptors = Mock(side_effect=lambda dataset, name: dataset.descriptors)
    scores = Mock(side_effect=lambda dataset, name, columns: dataset.scores.select_columns(columns))
    monkeypatch.setattr(rabc, "load_signal_descriptors", descriptors)
    monkeypatch.setattr(rabc, "load_scores", scores)
    return descriptors, scores


@pytest.fixture
def sample_score_dataset():
    return FakeScoreDataset(
        datasets.Dataset.from_dict(
            {
                "index": list(range(20)),
                "episode_index": [0] * 10 + [1] * 10,
                "frame_index": list(range(10)) * 2,
                "progress_sparse": [i / 10.0 for i in range(10)] * 2,
            }
        ),
        {
            "progress_sparse": SignalDescriptor(
                description="Legacy sparse progress.",
                greater_is_better=True,
            )
        },
    )


# =============================================================================
# SampleWeightingConfig Tests
# =============================================================================


def test_config_default_values():
    """Test default configuration values."""
    config = SampleWeightingConfig()
    assert config.type == "rabc"
    assert config.score_name is None
    assert config.signal_name is None
    assert config.kappa == 0.01
    assert config.epsilon == 1e-6
    assert config.extra_params == {}


def test_config_custom_values():
    """Test configuration with custom values."""
    config = SampleWeightingConfig(
        type="rabc",
        score_name="robometer",
        signal_name="robometer.progress",
        kappa=0.05,
        epsilon=1e-8,
        extra_params={"fallback_weight": 0.5},
    )
    assert config.type == "rabc"
    assert config.score_name == "robometer"
    assert config.signal_name == "robometer.progress"
    assert config.kappa == 0.05
    assert config.epsilon == 1e-8
    assert config.extra_params == {"fallback_weight": 0.5}


def test_config_uniform_type():
    """Test configuration for uniform weighting."""
    config = SampleWeightingConfig(type="uniform")
    assert config.type == "uniform"


# =============================================================================
# UniformWeighter Tests
# =============================================================================


def test_uniform_weighter_inherits_from_sample_weighter():
    """Test that UniformWeighter is a SampleWeighter."""
    weighter = UniformWeighter(device=torch.device("cpu"))
    assert isinstance(weighter, SampleWeighter)


def test_uniform_weighter_compute_batch_weights_with_action_key():
    """Test weight computation with 'action' key in batch."""
    weighter = UniformWeighter(device=torch.device("cpu"))
    batch = {"action": torch.randn(8, 10)}

    weights, stats = weighter.compute_batch_weights(batch)

    assert weights.shape == (8,)
    assert torch.allclose(weights, torch.ones(8))
    assert stats["mean_weight"] == 1.0
    assert stats["type"] == "uniform"


def test_uniform_weighter_compute_batch_weights_with_index_key():
    """Test weight computation with 'index' key in batch."""
    weighter = UniformWeighter(device=torch.device("cpu"))
    batch = {"index": torch.arange(16)}

    weights, stats = weighter.compute_batch_weights(batch)

    assert weights.shape == (16,)
    assert torch.allclose(weights, torch.ones(16))


def test_uniform_weighter_compute_batch_weights_no_tensor_keys():
    """Test weight computation with no tensor keys (fallback to size 1)."""
    weighter = UniformWeighter(device=torch.device("cpu"))
    batch = {"other_key": "some_value"}

    weights, stats = weighter.compute_batch_weights(batch)

    assert weights.shape == (1,)
    assert torch.allclose(weights, torch.ones(1))


def test_uniform_weighter_compute_batch_weights_empty_batch_raises():
    """Test that empty batch raises ValueError."""
    weighter = UniformWeighter(device=torch.device("cpu"))
    batch = {}

    with pytest.raises(ValueError, match="empty batch"):
        weighter.compute_batch_weights(batch)


def test_uniform_weighter_compute_batch_weights_scans_all_keys():
    """Test that batch size is determined by scanning all tensor values."""
    weighter = UniformWeighter(device=torch.device("cpu"))
    # Batch with non-standard key containing a tensor
    batch = {"custom_tensor": torch.randn(7, 3)}

    weights, stats = weighter.compute_batch_weights(batch)

    assert weights.shape == (7,)
    assert torch.allclose(weights, torch.ones(7))


@pytest.mark.gpu
def test_uniform_weighter_compute_batch_weights_on_cuda():
    """Test that weights are placed on the correct device."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    weighter = UniformWeighter(device=torch.device("cuda"))
    batch = {"action": torch.randn(4, 10)}

    weights, _ = weighter.compute_batch_weights(batch)

    assert weights.device.type == "cuda"


def test_uniform_weighter_get_stats():
    """Test get_stats returns expected structure."""
    weighter = UniformWeighter(device=torch.device("cpu"))
    stats = weighter.get_stats()

    assert stats == {"type": "uniform"}


# =============================================================================
# make_sample_weighter Factory Tests
# =============================================================================


def test_factory_returns_none_for_none_config():
    """Test that None config returns None weighter."""
    policy = Mock()
    device = torch.device("cpu")

    result = make_sample_weighter(None, policy, device)

    assert result is None


def test_factory_creates_uniform_weighter():
    """Test creation of UniformWeighter."""
    config = SampleWeightingConfig(type="uniform")
    policy = Mock()
    device = torch.device("cpu")

    weighter = make_sample_weighter(config, policy, device)

    assert isinstance(weighter, UniformWeighter)
    assert isinstance(weighter, SampleWeighter)


def test_factory_raises_for_unknown_type():
    """Test that unknown type raises ValueError."""
    config = SampleWeightingConfig(type="unknown_type")
    policy = Mock()
    device = torch.device("cpu")

    with pytest.raises(ValueError, match="Unknown sample weighting type"):
        make_sample_weighter(config, policy, device)


def test_factory_rabc_requires_chunk_size():
    """Test that RABC weighter requires chunk_size in policy config."""
    config = SampleWeightingConfig(
        type="rabc",
        score_name="sarm",
        signal_name="progress_sparse",
    )
    policy = Mock()
    policy.config = Mock()
    policy.config.chunk_size = None  # No chunk_size
    device = torch.device("cpu")

    with pytest.raises(ValueError, match="chunk_size"):
        make_sample_weighter(config, policy, device)


def test_factory_rabc_requires_dataset():
    config = SampleWeightingConfig(
        type="rabc",
        score_name="sarm",
        signal_name="progress_sparse",
    )
    policy = Mock()
    policy.config = Mock()
    policy.config.chunk_size = 50
    device = torch.device("cpu")

    with pytest.raises(ValueError, match="requires a dataset"):
        make_sample_weighter(config, policy, device)


def test_factory_rabc_rejects_multi_dataset_before_loading_scores(score_loaders):
    dataset = MultiLeRobotDataset.__new__(MultiLeRobotDataset)
    config = SampleWeightingConfig(score_name="sarm", signal_name="progress")
    policy = Mock()
    policy.config.chunk_size = 5

    with pytest.raises(ValueError, match="does not support MultiLeRobotDataset"):
        make_sample_weighter(config, policy, torch.device("cpu"), dataset=dataset)

    for loader in score_loaders:
        loader.assert_not_called()


def test_factory_rabc_requires_score_and_signal_names(sample_score_dataset):
    config = SampleWeightingConfig(type="rabc")
    policy = Mock()
    policy.config = Mock()
    policy.config.chunk_size = 5

    with pytest.raises(ValueError, match="score_name.*signal_name"):
        make_sample_weighter(
            config,
            policy,
            torch.device("cpu"),
            dataset=sample_score_dataset,
        )


# =============================================================================
# Integration Tests with RABCWeights
# =============================================================================


def test_rabc_weights_is_sample_weighter(sample_score_dataset):
    """Test that RABCWeights inherits from SampleWeighter."""
    from lerobot.rewards.sarm.rabc import RABCWeights

    weighter = RABCWeights(
        dataset=sample_score_dataset,
        score_name="sarm",
        signal_name="progress_sparse",
        chunk_size=5,
    )
    assert isinstance(weighter, SampleWeighter)


def test_rabc_compute_batch_weights(sample_score_dataset, score_loaders):
    """Test RABCWeights.compute_batch_weights returns correct structure."""
    from lerobot.rewards.sarm.rabc import RABCWeights

    weighter = RABCWeights(
        dataset=sample_score_dataset,
        score_name="sarm",
        signal_name="progress_sparse",
        chunk_size=5,
        device=torch.device("cpu"),
    )

    batch = {"index": torch.tensor([0, 1, 2, 3])}
    weights, stats = weighter.compute_batch_weights(batch)

    assert isinstance(weights, torch.Tensor)
    assert weights.shape == (4,)
    assert isinstance(stats, dict)
    assert "mean_weight" in stats
    descriptors, scores = score_loaders
    descriptors.assert_called_once_with(sample_score_dataset, "sarm")
    scores.assert_called_once_with(
        sample_score_dataset,
        "sarm",
        columns=["index", "episode_index", "progress_sparse"],
    )


def test_rabc_deltas_stop_at_episode_boundaries(sample_score_dataset):
    from lerobot.rewards.sarm.rabc import RABCWeights

    weighter = RABCWeights(
        dataset=sample_score_dataset,
        score_name="sarm",
        signal_name="progress_sparse",
        chunk_size=5,
        device=torch.device("cpu"),
    )

    assert weighter._compute_delta(8) == pytest.approx(0.1)
    assert weighter._compute_delta(9) == pytest.approx(0.0)
    assert weighter._compute_delta(10) == pytest.approx(0.5)


def test_rabc_get_stats(sample_score_dataset):
    """Test RABCWeights.get_stats returns expected structure."""
    from lerobot.rewards.sarm.rabc import RABCWeights

    weighter = RABCWeights(
        dataset=sample_score_dataset,
        score_name="sarm",
        signal_name="progress_sparse",
        chunk_size=5,
    )

    stats = weighter.get_stats()

    assert stats["type"] == "rabc"
    assert "num_frames" in stats
    assert "chunk_size" in stats
    assert stats["chunk_size"] == 5
    assert stats["score_name"] == "sarm"
    assert "delta_mean" in stats
    assert "delta_std" in stats


def test_rabc_accepts_namespaced_signal():
    """Parquet files written by `score_dataset` can select a progress signal explicitly."""
    from lerobot.rewards.sarm.rabc import RABCWeights

    scores = datasets.Dataset.from_dict(
        {
            "index": [0, 1],
            "episode_index": [0, 0],
            "frame_index": [0, 1],
            "robometer.progress": [0.0, 1.0],
        }
    )
    dataset = FakeScoreDataset(
        scores,
        {"robometer.progress": SignalDescriptor(description="RoboMeter progress.", greater_is_better=True)},
    )
    weighter = RABCWeights(
        dataset=dataset,
        score_name="robometer",
        signal_name="robometer.progress",
        chunk_size=1,
        device=torch.device("cpu"),
    )

    assert weighter.signal_name == "robometer.progress"
    assert weighter.get_stats()["signal_name"] == "robometer.progress"


def test_rabc_rejects_a_signal_missing_from_the_scores(sample_score_dataset):
    from lerobot.rewards.sarm.rabc import RABCWeights

    with pytest.raises(ValueError, match="not found in score 'sarm'"):
        RABCWeights(
            dataset=sample_score_dataset,
            score_name="sarm",
            signal_name="sarm.dense_progress",
            chunk_size=1,
            device=torch.device("cpu"),
        )


@pytest.mark.parametrize("greater_is_better", [False, None])
def test_rabc_rejects_signals_without_higher_is_better(greater_is_better, score_loaders):
    from lerobot.rewards.sarm.rabc import RABCWeights

    signal_name = "reward.example.remaining_time_s"
    scores = datasets.Dataset.from_dict(
        {
            "index": [0, 1],
            "episode_index": [0, 0],
            "frame_index": [0, 1],
            signal_name: [2.0, 1.0],
        }
    )

    dataset = FakeScoreDataset(
        scores,
        {
            signal_name: SignalDescriptor(
                description="Predicted remaining time.", greater_is_better=greater_is_better
            )
        },
    )
    with pytest.raises(ValueError, match="higher values indicate better progress"):
        RABCWeights(
            dataset=dataset,
            score_name="remaining-time",
            signal_name=signal_name,
            chunk_size=1,
        )
    score_loaders[1].assert_not_called()


def test_rabc_warns_about_episodes_without_scores(sample_score_dataset, caplog):
    from lerobot.rewards.sarm.rabc import RABCWeights

    # Two episodes are scored; episode 2 was appended to the dataset but not scored.
    sample_score_dataset.meta.total_episodes = 3

    RABCWeights(dataset=sample_score_dataset, score_name="sarm", signal_name="progress_sparse", chunk_size=1)

    assert "no values for 1 episode(s) [2]" in caplog.text


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_rabc_rejects_infinite_progress(value):
    from lerobot.rewards.sarm.rabc import RABCWeights

    scores = datasets.Dataset.from_dict(
        {
            "index": [0, 1, 2],
            "episode_index": [0, 0, 0],
            "frame_index": [0, 1, 2],
            "progress": [0.0, value, 1.0],
        }
    )
    dataset = FakeScoreDataset(
        scores, {"progress": SignalDescriptor(description="Task progress.", greater_is_better=True)}
    )

    with pytest.raises(ValueError, match="infinite values"):
        RABCWeights(dataset=dataset, score_name="sarm", signal_name="progress", chunk_size=1)


def test_factory_creates_rabc_weighter(sample_score_dataset):
    """Test factory creates RABCWeights with valid config."""
    from lerobot.rewards.sarm.rabc import RABCWeights

    config = SampleWeightingConfig(
        type="rabc",
        score_name="sarm",
        signal_name="progress_sparse",
        kappa=0.01,
    )
    policy = Mock()
    policy.config = Mock()
    policy.config.chunk_size = 5
    device = torch.device("cpu")

    weighter = make_sample_weighter(config, policy, device, dataset=sample_score_dataset)

    assert isinstance(weighter, RABCWeights)
    assert isinstance(weighter, SampleWeighter)
    assert weighter.signal_name == "progress_sparse"


def test_factory_rejects_signal_name_in_extra_params(sample_score_dataset):
    config = SampleWeightingConfig(
        score_name="sarm",
        signal_name="progress_sparse",
        extra_params={"signal_name": "progress_sparse"},
    )
    policy = Mock()
    policy.config.chunk_size = 5

    with pytest.raises(TypeError, match="signal_name"):
        make_sample_weighter(
            config,
            policy,
            torch.device("cpu"),
            dataset=sample_score_dataset,
        )


def test_rabc_weights_normalization(sample_score_dataset):
    """Test that RABCWeights divides weights by their dataset mean, whatever the batch."""
    from lerobot.rewards.sarm.rabc import RABCWeights

    weighter = RABCWeights(
        dataset=sample_score_dataset,
        score_name="sarm",
        signal_name="progress_sparse",
        chunk_size=5,
        device=torch.device("cpu"),
    )

    # Frame 9 ends its episode, so its delta is 0 and it gets a soft weight below the others.
    weights, _ = weighter.compute_batch_weights({"index": torch.tensor([0, 1, 2, 9])})
    all_weights, _ = weighter.compute_batch_weights({"index": torch.arange(20)})

    assert all_weights.mean().item() == pytest.approx(1.0, abs=1e-5)
    # The weight of a frame does not depend on the rest of its batch
    torch.testing.assert_close(weights, all_weights[[0, 1, 2, 9]])
    assert 0 < weights[3] < weights[0]


# =============================================================================
# StaticWeights Tests
# =============================================================================


@pytest.fixture
def sample_weights_parquet(tmp_path):
    """Create a sample static-weights parquet file for testing."""
    import pandas as pd

    # Frames 0..9: even frames weighted 1.0, odd frames 0.0, frame 4 boosted.
    data = {
        "index": list(range(10)),
        "weight": [1.0, 0.0, 1.0, 0.0, 3.0, 0.0, 1.0, 0.0, 1.0, 0.0],
    }
    parquet_path = tmp_path / "sample_weights.parquet"
    pd.DataFrame(data).to_parquet(parquet_path)
    return parquet_path


def test_static_weights_is_sample_weighter(sample_weights_parquet):
    from lerobot.utils.sample_weighting import StaticWeights

    weighter = StaticWeights(weights_path=str(sample_weights_parquet), device=torch.device("cpu"))
    assert isinstance(weighter, SampleWeighter)


def test_factory_creates_static_weighter(sample_weights_parquet):
    from lerobot.utils.sample_weighting import StaticWeights

    config = SampleWeightingConfig(type="static", weights_path=str(sample_weights_parquet))
    weighter = make_sample_weighter(config, Mock(), torch.device("cpu"))
    assert isinstance(weighter, StaticWeights)


def test_factory_static_requires_weights_path():
    config = SampleWeightingConfig(type="static")
    with pytest.raises(ValueError, match="weights_path"):
        make_sample_weighter(config, Mock(), torch.device("cpu"))


def test_static_weights_requires_columns(tmp_path):
    import pandas as pd

    from lerobot.utils.sample_weighting import StaticWeights

    path = tmp_path / "bad.parquet"
    pd.DataFrame({"index": [0], "value": [1.0]}).to_parquet(path)
    with pytest.raises(ValueError, match="Column 'weight' not found"):
        StaticWeights(weights_path=str(path), device=torch.device("cpu"))


def test_static_weights_rejects_negative_weights(tmp_path):
    import pandas as pd

    from lerobot.utils.sample_weighting import StaticWeights

    path = tmp_path / "neg.parquet"
    pd.DataFrame({"index": [0], "weight": [-0.5]}).to_parquet(path)
    with pytest.raises(ValueError, match="Negative weight"):
        StaticWeights(weights_path=str(path), device=torch.device("cpu"))


def test_static_weights_lookup_normalization_and_stats(sample_weights_parquet):
    from lerobot.utils.sample_weighting import StaticWeights

    weighter = StaticWeights(weights_path=str(sample_weights_parquet), device=torch.device("cpu"))
    # Frames 2 (w=1), 3 (w=0), 4 (w=3): zero-weight samples shift their share
    # to the rest; weights normalize to sum to batch_size.
    batch = {"index": torch.tensor([2, 3, 4])}
    weights, stats = weighter.compute_batch_weights(batch)

    assert weights.shape == (3,)
    torch.testing.assert_close(weights.sum(), torch.tensor(3.0), atol=1e-4, rtol=0)
    assert weights[1] == 0.0
    # Frame 4 carries 3x frame 2's weight, before and after normalization.
    torch.testing.assert_close(weights[2] / weights[0], torch.tensor(3.0))
    assert stats["num_zero_weight"] == 1
    assert stats["num_missing"] == 0


def test_static_weights_missing_indices_use_fallback(sample_weights_parquet):
    from lerobot.utils.sample_weighting import StaticWeights

    weighter = StaticWeights(
        weights_path=str(sample_weights_parquet),
        device=torch.device("cpu"),
        fallback_weight=1.0,
    )
    # Frame 999 is absent from the file → fallback weight, counted in stats.
    batch = {"index": torch.tensor([0, 999])}
    weights, stats = weighter.compute_batch_weights(batch)
    assert stats["num_missing"] == 1
    # Both effective raw weights are 1.0 → equal after normalization.
    torch.testing.assert_close(weights[0], weights[1])


def test_static_weights_batch_without_index_degrades_to_uniform(sample_weights_parquet):
    from lerobot.utils.sample_weighting import StaticWeights

    weighter = StaticWeights(weights_path=str(sample_weights_parquet), device=torch.device("cpu"))
    batch = {"action": torch.zeros(4, 2)}
    weights, stats = weighter.compute_batch_weights(batch)
    assert weights.shape == (4,)
    assert torch.all(weights == 1.0)
    assert stats["num_missing"] == 4


def test_static_weights_get_stats(sample_weights_parquet):
    from lerobot.utils.sample_weighting import StaticWeights

    weighter = StaticWeights(weights_path=str(sample_weights_parquet), device=torch.device("cpu"))
    stats = weighter.get_stats()
    assert stats["type"] == "static"
    assert stats["num_frames"] == 10
    assert stats["num_zero_weight"] == 5
