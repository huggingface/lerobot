#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

import json
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import draccus
import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.configs import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import factory
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.storage import is_bucket_root
from lerobot.datasets.streaming_dataset import DEFAULT_STREAMING_SEED, StreamingLeRobotDataset
from lerobot.policies import PI05Config, make_policy, make_pre_post_processors
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from lerobot.transforms import ImageTransformsConfig
from lerobot.utils.constants import ACTION, IMAGENET_STATS, OBS_STATE, PAD_DIM, PAD_KEY, PAD_SIZE
from tests.fixtures.constants import DUMMY_REPO_ID

pytestmark = pytest.mark.dataset


@pytest.mark.parametrize(
    ("repo_type", "root", "subfolder", "metadata_repo_type", "metadata_root"),
    [
        ("dataset", None, None, "dataset", None),
        ("bucket", None, None, "bucket", None),
        ("bucket", None, "datasets/dataset-a", "bucket", None),
        ("dataset", "hf://buckets/owner/dataset", None, "bucket", None),
        ("dataset", "hf://buckets/owner/dataset", "datasets/dataset-a", "bucket", None),
        ("bucket", "/tmp/cache", "datasets/dataset-a", "bucket", "/tmp/cache"),
    ],
)
def test_factory_wires_production_streaming_settings(
    monkeypatch: pytest.MonkeyPatch,
    repo_type: str,
    root: str | None,
    subfolder: str | None,
    metadata_repo_type: str,
    metadata_root: str | None,
) -> None:
    captured = {}

    class DummyStreamingDataset:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            self.meta = SimpleNamespace(camera_keys=[], depth_keys=[], stats={})

    def load_metadata(repo_id: str, **kwargs: object) -> SimpleNamespace:
        captured["metadata_repo_id"] = repo_id
        captured["metadata_kwargs"] = kwargs
        return SimpleNamespace(storage_format="lerobot", total_episodes=1)

    monkeypatch.setattr(factory, "load_dataset_metadata", load_metadata)
    monkeypatch.setattr(factory, "resolve_delta_timestamps", lambda *args, **kwargs: {"action": [0.0]})
    monkeypatch.setattr(factory, "StreamingLeRobotDataset", DummyStreamingDataset)
    dataset_config = DatasetConfig(
        repo_id="owner/dataset",
        repo_type=repo_type,
        root=root,
        subfolder=subfolder,
        streaming=True,
        video_backend="pyav",
        streaming_episode_pool_size=7,
        streaming_sampling_strategy="round_robin",
        streaming_prefetch_episodes=3,
        streaming_byte_budget_gb=2.5,
        streaming_decode_threads=2,
        streaming_decoded_queue_size=5,
        video_decoder_cache_size=17,
        streaming_native_http_connections=9,
        streaming_native_http_subranges=3,
        streaming_sidecar_lock_timeout_s=60,
    )
    cfg = SimpleNamespace(
        dataset=dataset_config,
        trainable_config=object(),
        seed=123,
        num_workers=0,
        rename_map={},
    )

    dataset, eval_dataset = factory.make_train_eval_datasets(cfg)

    assert isinstance(dataset, DummyStreamingDataset)
    assert eval_dataset is None
    assert captured["args"] == ("owner/dataset",)
    # StreamingLeRobotDataset resolves the URI of a bucket itself.
    assert captured["kwargs"]["repo_type"] == repo_type
    assert captured["kwargs"]["root"] == root
    assert captured["kwargs"]["subfolder"] == subfolder
    assert "data_root" not in captured["kwargs"]
    assert captured["metadata_repo_id"] == "owner/dataset"
    assert captured["metadata_kwargs"]["repo_type"] == metadata_repo_type
    assert captured["metadata_kwargs"]["root"] == metadata_root
    assert captured["metadata_kwargs"]["subfolder"] == subfolder
    assert captured["kwargs"]["episode_pool_size"] == 7
    assert captured["kwargs"]["sampling_strategy"] == "round_robin"
    assert captured["kwargs"]["prefetch_episodes"] == 3
    assert captured["kwargs"]["byte_budget_gb"] == 2.5
    assert captured["kwargs"]["decode_threads"] == 2
    assert captured["kwargs"]["decoded_queue_size"] == 5
    assert captured["kwargs"]["video_decoder_cache_size"] == 17
    assert captured["kwargs"]["native_http_connections"] == 9
    assert captured["kwargs"]["native_http_subranges"] == 3
    assert captured["kwargs"]["sidecar_lock_timeout_s"] == 60
    assert captured["kwargs"]["max_num_shards"] == 1
    assert captured["kwargs"]["video_backend"] == "pyav"
    assert captured["kwargs"]["return_uint8"] is True
    assert captured["kwargs"]["repeat"] is True
    assert captured["kwargs"]["seed"] == 123


def _streaming_cfg(root: Path | None, seed: int | None) -> SimpleNamespace:
    return SimpleNamespace(
        dataset=DatasetConfig(
            repo_id=DUMMY_REPO_ID,
            root=str(root) if root is not None else None,
            streaming=True,
            video_backend="pyav",
            streaming_episode_pool_size=3,
        ),
        trainable_config=object(),
        seed=seed,
        num_workers=0,
        rename_map={},
    )


def _anchor_order(dataset: StreamingLeRobotDataset, count: int) -> list[int]:
    return [int(sample["index"]) for sample in islice(iter(dataset), count)]


@pytest.mark.parametrize(
    ("cfg_seed", "expected_seed"), [(0, 0), (7, 7), (1000, 1000), (None, DEFAULT_STREAMING_SEED)]
)
def test_factory_passes_train_seed_to_streaming_dataset(
    monkeypatch: pytest.MonkeyPatch, cfg_seed: int | None, expected_seed: int
) -> None:
    captured = {}

    class DummyStreamingDataset:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            captured["kwargs"] = kwargs
            self.meta = SimpleNamespace(camera_keys=[], depth_keys=[], stats={})

    monkeypatch.setattr(
        factory,
        "load_dataset_metadata",
        lambda *args, **kwargs: SimpleNamespace(storage_format="lerobot", total_episodes=1),
    )
    monkeypatch.setattr(factory, "resolve_delta_timestamps", lambda *args, **kwargs: None)
    monkeypatch.setattr(factory, "StreamingLeRobotDataset", DummyStreamingDataset)

    _, eval_dataset = factory.make_train_eval_datasets(_streaming_cfg(None, cfg_seed))

    assert eval_dataset is None
    assert captured["kwargs"]["seed"] == expected_seed


def test_make_dataset_streaming_order_follows_train_seed(
    tmp_path: Path, lerobot_dataset_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Different `--seed` values give different orders; the same value repeats the order."""
    root = tmp_path / "dataset"
    lerobot_dataset_factory(
        root=root, repo_id=DUMMY_REPO_ID, total_episodes=6, total_frames=120, use_videos=False
    )
    monkeypatch.setattr(factory, "resolve_delta_timestamps", lambda *args, **kwargs: None)

    def order(seed: int | None) -> list[int]:
        dataset, eval_dataset = factory.make_train_eval_datasets(_streaming_cfg(root, seed))
        assert eval_dataset is None
        return _anchor_order(dataset, 60)

    assert order(1) == order(1)
    assert order(1) != order(2)
    assert order(None) == order(DEFAULT_STREAMING_SEED)


def test_make_dataset_streaming_resume_continues_same_seed_order(
    tmp_path: Path, lerobot_dataset_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resumed run with the saved seed continues the order of the original run."""
    root = tmp_path / "dataset"
    lerobot_dataset_factory(
        root=root, repo_id=DUMMY_REPO_ID, total_episodes=6, total_frames=120, use_videos=False
    )
    monkeypatch.setattr(factory, "resolve_delta_timestamps", lambda *args, **kwargs: None)
    offset = 25

    full_dataset, _ = factory.make_train_eval_datasets(_streaming_cfg(root, 5))
    full = _anchor_order(full_dataset, 60)
    resumed_dataset, _ = factory.make_train_eval_datasets(_streaming_cfg(root, 5))
    resumed_dataset.load_state_dict({"epoch": 0, "offset": offset, "batch_size": 1})

    assert _anchor_order(resumed_dataset, 60 - offset) == full[offset:]


def test_train_eval_datasets_sample_feature_windows(tmp_path: Path, lerobot_dataset_factory) -> None:
    root = tmp_path / "dataset"
    lerobot_dataset_factory(
        root=root, total_episodes=2, total_frames=60, use_videos=False, camera_features={}
    )
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id=DUMMY_REPO_ID, root=str(root), eval_split=0.5, delta_indices={"state": [-1, 0]}
        ),
        policy=PI05Config(
            device="cpu",
            use_proprioceptive_memory=True,
            memory_frames=2,
            chunk_size=2,
            n_action_steps=2,
        ),
        rename_map={"state": "observation.state"},
    )

    train, evaluation = factory.make_train_eval_datasets(cfg)

    assert evaluation is not None
    for dataset in (train, evaluation):
        first, second = dataset[0], dataset[1]
        assert first["pad.time.state"].tolist() == [True, False]
        assert second["pad.time.state"].tolist() == [False, False]
        assert second["state"][0].equal(first["state"][1])
        assert first["pad.time.action"].tolist() == [False, False]
        assert first["action"][1].equal(second["action"][0])


def test_streaming_delta_indices_from_cli(tmp_path: Path, lerobot_dataset_factory) -> None:
    root = tmp_path / "dataset"
    source = lerobot_dataset_factory(
        root=root, total_episodes=1, total_frames=10, use_videos=False, camera_features={}
    )
    cfg = draccus.parse(
        TrainPipelineConfig,
        args=[
            f"--dataset.repo_id={DUMMY_REPO_ID}",
            f"--dataset.root={root}",
            "--dataset.streaming=true",
            '--dataset.delta_indices={"state":[0],"action":null}',
            "--policy.type=act",
            "--policy.device=cpu",
        ],
    )

    train, _ = factory.make_train_eval_datasets(cfg)
    assert isinstance(train, StreamingLeRobotDataset)
    sample = next(iter(train))
    frame = source[int(sample["index"])]

    assert sample["state"][0].equal(frame["state"])
    assert sample["pad.time.state"].tolist() == [False]
    assert sample["action"].equal(frame["action"])
    assert "pad.time.action" not in sample


def test_is_bucket_root() -> None:
    assert not is_bucket_root("owner/data", None)
    assert not is_bucket_root("owner/data", "local/dir")
    assert is_bucket_root("owner/data", "hf://buckets/owner/data/")
    with pytest.raises(ValueError, match="subfolder='a/b'"):
        is_bucket_root("owner/data", "hf://buckets/owner/data/a/b")
    with pytest.raises(ValueError, match="does not match repo_id"):
        is_bucket_root("owner/data", "hf://buckets/owner/other")


def test_make_train_eval_datasets_splits_without_building_full_dataset(
    tmp_path: Path, lerobot_dataset_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "dataset"
    lerobot_dataset_factory(
        root=root,
        repo_id=DUMMY_REPO_ID,
        total_episodes=6,
        total_frames=120,
        total_tasks=1,
        use_videos=False,
    )
    monkeypatch.setattr(factory, "resolve_delta_timestamps", lambda *args, **kwargs: None)

    calls = 0
    real_cls = LeRobotDataset

    def spy_dataset(*args: Any, **kwargs: Any) -> LeRobotDataset:
        nonlocal calls
        calls += 1
        return real_cls(*args, **kwargs)

    monkeypatch.setattr(factory, "LeRobotDataset", spy_dataset)

    cfg = SimpleNamespace(
        dataset=DatasetConfig(
            repo_id=DUMMY_REPO_ID,
            root=str(root),
            exclude_episodes=[0],
            eval_split=0.3,
            image_transforms=ImageTransformsConfig(enable=True),
        ),
        trainable_config=object(),
        seed=0,
        num_workers=0,
        rename_map={},
    )

    train_dataset, eval_dataset = factory.make_train_eval_datasets(cfg)

    assert calls == 2
    assert isinstance(train_dataset, LeRobotDataset)
    assert isinstance(eval_dataset, LeRobotDataset)
    assert train_dataset.episodes == [1, 2, 3]
    assert eval_dataset.episodes == [4, 5]
    assert train_dataset.image_transforms is not None
    assert eval_dataset.image_transforms is None


@pytest.mark.parametrize(("streaming", "num_workers"), [(False, 0), (True, 0), (True, 1)])
def test_policy_trains_on_the_transformed_samples(
    tmp_path: Path, lerobot_dataset_factory, streaming: bool, num_workers: int
) -> None:
    root = tmp_path / "dataset"
    source = lerobot_dataset_factory(root=root, total_episodes=2, total_frames=40, use_videos=False)
    top, wrist = "observation.images.top", "observation.images.wrist"
    transforms = [
        {"type": "rename_features", "rename_map": {"state": OBS_STATE, "laptop": top}},
        {"type": "remove_features", "keys": ["phone"]},
        {"type": "select_vector_dims", "keys": [OBS_STATE, ACTION], "indices": [5, 0]},
        {"type": "resize_images", "keys": [top], "size": [32, 48]},
        {"type": "fill_missing_feature_like", "key": wrist, "like": top},
        {"type": "fill_missing_feature_with_shape", "key": "observation.gripper", "shape": [1]},
        {"type": "pad_vectors", "keys": [OBS_STATE, ACTION], "size": 3},
        {"type": "pad_images", "keys": [top, wrist], "size": [40, 48]},
        {"type": "use_imagenet_stats"},
    ]
    cfg = draccus.parse(
        TrainPipelineConfig,
        args=[
            f"--dataset.repo_id={DUMMY_REPO_ID}",
            f"--dataset.root={root}",
            f"--dataset.streaming={streaming}",
            f"--dataset.transforms={json.dumps(transforms)}",
            "--dataset.image_transforms.enable=true",
            "--policy.type=act",
            "--policy.device=cpu",
            "--policy.chunk_size=4",
            "--policy.n_action_steps=4",
            "--policy.dim_model=32",
            "--policy.pretrained_backbone_weights=null",
        ],
    )

    dataset, _ = factory.make_train_eval_datasets(cfg)
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=2, num_workers=num_workers)))
    frame, images = source[int(batch["index"][0])], batch[top]
    assert batch[OBS_STATE][0, :2].equal(frame["state"][[5, 0]])
    assert batch[ACTION][0, 0, :2].equal(frame[ACTION][[5, 0]])
    assert batch[f"{PAD_DIM}.{ACTION}"].tolist() == [[False, False, True]] * 2
    assert images.shape == (2, 3, 40, 48)
    assert batch[f"{PAD_SIZE}.{top}"].tolist() == [[32, 48]] * 2
    assert batch[f"{PAD_KEY}.{wrist}"].tolist() == [True] * 2
    assert "phone" not in batch
    # The schema describes these samples, and the metadata still describes the stored files.
    assert batch.keys() == dataset.schema.features.keys() | dataset.schema.indicators.keys()
    assert dataset.schema.camera_keys == [top, wrist]
    assert dataset.meta.camera_keys == ["laptop", "phone"]

    policy = make_policy(cfg.policy, ds_schema=dataset.schema, ds_meta=dataset.meta)
    preprocessor, _ = make_pre_post_processors(cfg.policy, dataset_stats=dataset.schema.stats)
    batch = _preprocess_dataset_batch(batch, dataset.schema.camera_keys, cfg.rename_map, preprocessor)
    assert batch.keys() >= dataset.schema.indicators.keys()
    mean, std = (torch.tensor(IMAGENET_STATS[name]) for name in ("mean", "std"))
    torch.testing.assert_close(batch[top], (images - mean) / std)
    loss, _ = policy.forward(batch)
    assert loss.isfinite()
