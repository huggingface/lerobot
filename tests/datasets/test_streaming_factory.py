#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import draccus
import numpy as np
import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.configs import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import factory
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.storage import is_bucket_root
from lerobot.datasets.streaming_dataset import DEFAULT_STREAMING_SEED, StreamingLeRobotDataset
from lerobot.policies import PI05Config
from lerobot.transforms import (
    CropImageTransform,
    DatasetTransformPipeline,
    FillMissingFeatureLikeTransform,
    ImageTransformsConfig,
    PadImageTransform,
    PadVectorTransform,
    RenameFeaturesTransform,
    ScaleVectorTransform,
    SliceVectorTransform,
)
from lerobot.utils.constants import IMAGENET_STATS, PAD_DIM, PAD_KEY, PAD_SIZE, PAD_TIME
from tests.fixtures.constants import DUMMY_REPO_ID

pytestmark = pytest.mark.dataset


class _FillValueImageTransform:
    """Picklable deterministic image transform for T3-B ordering verification."""

    def __init__(self, fill_value: float = 0.25) -> None:
        self.fill_value = fill_value

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if img.dtype == torch.uint8:
            return torch.full_like(img, int(round(self.fill_value * 255)))
        return torch.full_like(img, self.fill_value)


@pytest.mark.parametrize(
    ("repo_type", "root", "subfolder", "expected_repo_type", "expected_root", "expected_subfolder"),
    [
        ("dataset", None, None, "dataset", None, None),
        ("bucket", None, None, "bucket", None, None),
        ("bucket", None, "datasets/dataset-a", "bucket", None, "datasets/dataset-a"),
        ("dataset", "hf://buckets/owner/dataset", None, "bucket", None, None),
        ("dataset", "hf://buckets/owner/dataset", "datasets/dataset-a", "bucket", None, "datasets/dataset-a"),
        ("bucket", "/tmp/cache", "datasets/dataset-a", "bucket", "/tmp/cache", "datasets/dataset-a"),
    ],
)
def test_factory_wires_production_streaming_settings(
    monkeypatch: pytest.MonkeyPatch,
    repo_type: str,
    root: str | None,
    subfolder: str | None,
    expected_repo_type: str,
    expected_root: str | None,
    expected_subfolder: str | None,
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
    monkeypatch.setattr(factory, "resolve_transforms", lambda *args: DatasetTransformPipeline())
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
    assert captured["kwargs"]["repo_type"] == expected_repo_type
    assert captured["kwargs"]["root"] == expected_root
    assert captured["kwargs"]["subfolder"] == expected_subfolder
    assert "data_root" not in captured["kwargs"]
    assert captured["metadata_repo_id"] == "owner/dataset"
    assert captured["metadata_kwargs"]["repo_type"] == expected_repo_type
    assert captured["metadata_kwargs"]["root"] == expected_root
    assert captured["metadata_kwargs"]["subfolder"] == expected_subfolder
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
    monkeypatch.setattr(factory, "resolve_transforms", lambda *args: DatasetTransformPipeline())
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


@pytest.mark.parametrize("streaming", [False, True])
def test_single_dataset_uses_configured_transforms(tmp_path, lerobot_dataset_factory, streaming):
    root = tmp_path / "dataset"
    lerobot_dataset_factory(root=root, total_frames=30, use_videos=False, camera_features={})
    cfg = DatasetConfig(
        repo_id=DUMMY_REPO_ID,
        root=str(root),
        streaming=streaming,
        transforms=[PadVectorTransform(key="state", size=8)],
    )

    transforms = DatasetTransformPipeline(cfg.transforms)
    dataset = factory._make_single_dataset(cfg, None, transforms, episodes=None, image_transforms=None)
    sample = next(iter(dataset)) if streaming else dataset[0]
    assert dataset.schema.features["state"]["shape"] == sample["state"].shape == (8,)
    assert sample["pad.dim.state"].tolist() == [False] * 6 + [True] * 2


def test_map_dataset_transforms_end_to_end_and_spawn_dataloader(
    tmp_path: Path, lerobot_dataset_factory
) -> None:
    root = tmp_path / "dataset"
    lerobot_dataset_factory(
        root=root,
        repo_id=DUMMY_REPO_ID,
        total_episodes=4,
        total_frames=40,
        total_tasks=1,
        use_videos=False,
    )
    transforms = [
        RenameFeaturesTransform(
            rename_map={
                "state": "observation.state",
                "laptop": "observation.images.main",
                "phone": "observation.images.wrist",
            }
        ),
        SliceVectorTransform(key="observation.state", indices=[0, 2, 4]),
        ScaleVectorTransform(key="observation.state", scale=[-2.0, 1.0, 0.5]),
        PadVectorTransform(key="observation.state", size=5),
        CropImageTransform(keys=["observation.images.main"], top=4, left=8, height=32, width=48),
        PadImageTransform(keys=["observation.images.main"], size=(40, 64)),
        FillMissingFeatureLikeTransform(key="observation.images.aux", like="observation.images.wrist"),
    ]

    cfg = SimpleNamespace(
        dataset=DatasetConfig(
            repo_id=DUMMY_REPO_ID,
            root=str(root),
            eval_split=0.25,
            use_imagenet_stats=True,
            transforms=transforms,
            delta_indices={"state": [-1, 0], "laptop": [-1, 0], "phone": [-1, 0]},
        ),
        trainable_config=PI05Config(
            device="cpu",
            chunk_size=2,
            n_action_steps=2,
            use_visual_memory=True,
            use_proprioceptive_memory=True,
            memory_frames=2,
            memory_stride=1,
        ),
        seed=0,
        num_workers=0,
        rename_map={},
    )

    train_dataset, eval_dataset = factory.make_train_eval_datasets(cfg)
    assert isinstance(train_dataset, LeRobotDataset)
    assert isinstance(eval_dataset, LeRobotDataset)

    # Both train and eval receive the deterministic transforms, while eval skips image_transforms.
    assert train_dataset.transforms.steps == transforms
    assert eval_dataset.transforms.steps == transforms
    assert train_dataset.schema.features == eval_dataset.schema.features
    assert (
        train_dataset.schema.features["observation.state"]
        is not eval_dataset.schema.features["observation.state"]
    )
    assert eval_dataset.image_transforms is None

    # Raw metadata on disk remains completely untouched.
    assert "state" in train_dataset.meta.features and "observation.state" not in train_dataset.meta.features
    assert "laptop" in train_dataset.meta.camera_keys
    assert "observation.images.main" not in train_dataset.meta.stats
    assert not torch.equal(
        torch.as_tensor(train_dataset.meta.stats["laptop"]["mean"], dtype=torch.float32),
        torch.tensor(IMAGENET_STATS["mean"], dtype=torch.float32),
    )

    # The schema describes the transformed samples.
    assert "observation.state" in train_dataset.schema.features
    assert train_dataset.schema.features["observation.state"]["shape"] == (5,)
    assert train_dataset.schema.features["observation.images.main"]["shape"] == (40, 64, 3)
    assert set(train_dataset.schema.camera_keys) == {
        "observation.images.main",
        "observation.images.wrist",
        "observation.images.aux",
    }
    assert train_dataset.schema.depth_keys == []
    assert train_dataset.schema.has_language_columns is False
    assert train_dataset.schema.stats is not None
    assert train_dataset.schema.stats["observation.state"]["mean"].shape == (5,)
    np.testing.assert_allclose(train_dataset.schema.stats["observation.state"]["mean"][3:], [0.0, 0.0])
    np.testing.assert_allclose(train_dataset.schema.stats["observation.state"]["std"][3:], [1.0, 1.0])
    # The ImageNet statistics are chosen by the caller and change neither the dataset nor its metadata.
    imagenet = train_dataset.schema.with_imagenet_stats()
    assert imagenet.stats is not None
    torch.testing.assert_close(
        imagenet.stats["observation.images.main"]["mean"],
        torch.tensor(IMAGENET_STATS["mean"], dtype=torch.float32),
    )
    np.testing.assert_array_equal(
        train_dataset.schema.stats["observation.images.main"]["mean"],
        train_dataset.meta.stats["laptop"]["mean"],
    )

    # __getitem__ and __getitems__ produce identical transformed samples and pad markers.
    single = train_dataset[0]
    batched = train_dataset.__getitems__([0, 1])
    assert single["observation.state"].shape == (2, 5)
    assert single["action"].shape == (2, 6)
    assert single["observation.images.main"].shape == (2, 3, 40, 64)
    assert single["pad.time.observation.state"].tolist() == [True, False]
    assert single["pad.time.observation.images.main"].tolist() == [True, False]
    assert "pad.time.state" not in single and "pad.time.laptop" not in single
    assert single["observation.images.aux"].shape == single["observation.images.wrist"].shape
    assert (single["observation.images.aux"] == 0).all()
    assert f"{PAD_TIME}.action" in single
    torch.testing.assert_close(
        single[f"{PAD_DIM}.observation.state"], torch.tensor([False, False, False, True, True])
    )
    torch.testing.assert_close(single[f"{PAD_SIZE}.observation.images.main"], torch.tensor([32, 48]))
    assert single[f"{PAD_KEY}.observation.images.aux"].item() is True
    for key in single:
        if isinstance(single[key], torch.Tensor):
            assert torch.equal(single[key], batched[0][key])

    # Direct LeRobotDataset with native delta_timestamps propagates pad.time across renamed keys.
    windowed = LeRobotDataset(
        DUMMY_REPO_ID,
        root=root,
        delta_timestamps={"state": [-0.1, 0.0]},
        transforms=DatasetTransformPipeline(transforms),
    )
    windowed_sample = windowed[0]
    assert windowed_sample["observation.state"].shape == (2, 5)
    assert f"{PAD_TIME}.observation.state" in windowed_sample

    # Spawn DataLoader pickling works with transforms enabled.
    loader = torch.utils.data.DataLoader(
        eval_dataset,
        batch_size=2,
        num_workers=1,
        multiprocessing_context="spawn",
    )
    batch = next(iter(loader))
    assert batch["observation.state"].shape == (2, 2, 5)
    assert batch["action"].shape == (2, 2, 6)
    assert batch["observation.images.main"].shape == (2, 2, 3, 40, 64)
    assert batch[f"{PAD_DIM}.observation.state"].shape == (2, 5)
    assert batch[f"{PAD_SIZE}.observation.images.main"].shape == (2, 2)
    assert batch[f"{PAD_KEY}.observation.images.aux"].shape == (2,)

    for write_params in ({"batch_encoding_size": 2}, {"streaming_encoding": True}):
        with pytest.raises(ValueError, match="only supported when reading"):
            LeRobotDataset(
                DUMMY_REPO_ID, root=root, transforms=DatasetTransformPipeline(transforms), **write_params
            )


def test_create_and_resume_initialize_empty_transform_state(tmp_path: Path) -> None:
    root = tmp_path / "created"
    created = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID,
        fps=10,
        features={
            "observation.state": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
            "action": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
        },
        root=root,
        use_videos=False,
    )
    assert created.transforms.steps == []
    assert created.schema.stats is None
    assert created.schema.camera_keys == []
    assert created.schema.depth_keys == []
    assert created.schema.has_language_columns is False
    created.add_frame(
        {
            "observation.state": np.zeros(2, dtype=np.float32),
            "action": np.ones(2, dtype=np.float32),
            "task": "test",
        }
    )
    created.save_episode()
    created.finalize()
    assert created.schema.stats is not None and created.schema.stats.keys() == created.meta.stats.keys()

    resumed = LeRobotDataset.resume(repo_id=DUMMY_REPO_ID, root=root)
    assert resumed.transforms.steps == []
    assert resumed.schema.camera_keys == []
    assert resumed.schema.depth_keys == []
    assert resumed.schema.has_language_columns is False
    resumed.finalize()


@pytest.mark.parametrize("num_workers", [0, 1])
def test_streaming_dataset_transforms_run_after_image_transforms(
    tmp_path: Path, lerobot_dataset_factory, num_workers: int
) -> None:
    """Verify T3-B ordering (image_transforms before transforms) for both num_workers=0 and spawn workers."""
    root = tmp_path / "dataset"
    lerobot_dataset_factory(
        root=root,
        repo_id=DUMMY_REPO_ID,
        total_episodes=4,
        total_frames=40,
        total_tasks=1,
        use_videos=False,
    )
    transforms = [
        RenameFeaturesTransform(
            rename_map={"laptop": "observation.images.main", "state": "observation.state"}
        ),
        CropImageTransform(keys=["observation.images.main"], top=0, left=0, height=20, width=30),
        PadVectorTransform(key="observation.state", size=8),
    ]
    dataset = StreamingLeRobotDataset(
        DUMMY_REPO_ID,
        root=root,
        image_transforms=_FillValueImageTransform(fill_value=0.5),
        transforms=DatasetTransformPipeline(transforms),
        video_backend="pyav",
        episode_pool_size=2,
        shuffle=False,
    )

    # `meta` describes the stored columns, `schema` the transformed samples.
    assert "laptop" in dataset.meta.camera_keys
    assert "observation.images.main" in dataset.schema.camera_keys
    assert dataset.schema.features["observation.images.main"]["shape"] == (20, 30, 3)
    assert dataset.schema.stats is not None and dataset.schema.stats["observation.state"]["mean"].shape == (
        8,
    )
    assert dataset.meta.stats["state"]["mean"].shape == (6,)

    if num_workers == 0:
        sample = next(iter(dataset))
        img = sample["observation.images.main"]
        state = sample["observation.state"]
        pad_dim = sample[f"{PAD_DIM}.observation.state"]
    else:
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            num_workers=num_workers,
            multiprocessing_context="spawn",
        )
        batch = next(iter(loader))
        img = batch["observation.images.main"][0]
        state = batch["observation.state"][0]
        pad_dim = batch[f"{PAD_DIM}.observation.state"][0]

    assert img.shape == (3, 20, 30)
    # _FillValueImageTransform wrote 0.5 on raw "laptop" before RenameFeaturesTransform + CropImageTransform.
    torch.testing.assert_close(img, torch.full((3, 20, 30), 0.5))
    assert state.shape == (8,)
    torch.testing.assert_close(pad_dim, torch.tensor([False, False, False, False, False, False, True, True]))
