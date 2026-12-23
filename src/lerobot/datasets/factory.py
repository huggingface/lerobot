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
import logging
import math
from typing import TYPE_CHECKING, cast

from lerobot.configs import DatasetConfig, PreTrainedConfig, RewardModelConfig
from lerobot.transforms import (
    ConvertDepthUnitTransform,
    DatasetTransform,
    DatasetTransformPipeline,
    ImageTransforms,
    UseImagenetStatsTransform,
)

from .dataset_metadata import LeRobotDatasetMetadata
from .lerobot_dataset import LeRobotDataset
from .schema import LeRobotDatasetSchema
from .storage import DEFAULT_STORAGE_FORMAT, is_bucket_root, load_dataset_metadata
from .streaming_dataset import DEFAULT_STREAMING_SEED, StreamingLeRobotDataset
from .utils import resolve_episode_indices

if TYPE_CHECKING:
    from lerobot.configs.train import TrainPipelineConfig

logger = logging.getLogger(__name__)


def resolve_delta_timestamps(
    model_cfg: PreTrainedConfig | RewardModelConfig,
    dataset_cfg: DatasetConfig,
    ds_meta: LeRobotDatasetMetadata,
) -> dict[str, list[float]] | None:
    """Apply dataset overrides to the model's default frame offsets.

    Args:
        model_cfg (`PreTrainedConfig | RewardModelConfig`):
            Policy or reward model configuration that supplies the defaults.
        dataset_cfg (`DatasetConfig`):
            In `delta_indices`, set a feature key to a list of offsets or `None` to cancel its window.
        ds_meta (`LeRobotDatasetMetadata`):
            Dataset feature definitions and frame rate.

    Returns:
        `dict[str, list[float]] | None`: Offsets in seconds by feature key, or `None` for no windows.
    """
    features = ds_meta.features
    overrides = dataset_cfg.delta_indices

    if unknown := overrides.keys() - features.keys():
        raise ValueError(f"Unknown dataset keys in delta_indices: {sorted(unknown)}")

    defaults = model_cfg.get_delta_indices(features)
    timestamps = {}

    for key, feature in features.items():
        indices = overrides[key] if key in overrides else defaults.get(key)
        if indices is None:
            continue

        if not isinstance(indices, list) or not indices or any(type(i) is not int for i in indices):
            raise ValueError(f"delta_indices for {key!r} must be a nonempty list of integers or None.")
        if key in ("timestamp", "task_index") or feature.get("dtype") in ("language", "string"):
            raise ValueError(f"delta_indices cannot request a time window for column {key!r}.")

        timestamps[key] = [i / ds_meta.fps for i in indices]

    return timestamps or None


def split_train_eval_episodes(
    ds_meta: LeRobotDatasetMetadata,
    eval_split: float,
    episodes: list[int] | None = None,
) -> tuple[list[int] | None, list[int]]:
    """Split episodes into train and eval sets.

    Returns `(episodes, [])` when `eval_split == 0.0`.
    """
    if eval_split == 0.0:
        return episodes, []

    base_episodes = list(range(ds_meta.total_episodes)) if episodes is None else episodes
    train_episodes: list[int] = []
    eval_episodes: list[int] = []
    if base_episodes and ds_meta.episodes is not None:
        episode_tasks = ds_meta.episodes["tasks"]
        task_to_episodes: dict[str, list[int]] = {}
        for ep_idx in base_episodes:
            task_key = episode_tasks[ep_idx][0] if episode_tasks[ep_idx] else ""
            task_to_episodes.setdefault(task_key, []).append(ep_idx)
        for eps in task_to_episodes.values():
            n_eval = math.ceil(len(eps) * eval_split)
            train_episodes.extend(eps[: len(eps) - n_eval])
            eval_episodes.extend(eps[len(eps) - n_eval :])

    if not train_episodes:
        raise ValueError(
            f"eval_split={eval_split} leaves 0 training episodes from {len(base_episodes)} total."
        )

    return train_episodes, eval_episodes


def _load_metadata(dataset_cfg: DatasetConfig) -> LeRobotDatasetMetadata:
    """Load dataset metadata and validate storage mode compatibility."""
    root = dataset_cfg.root
    repo_type = dataset_cfg.repo_type
    if dataset_cfg.streaming and is_bucket_root(dataset_cfg.repo_id, root):
        root, repo_type = None, "bucket"
    # Storage-aware loader: same as LeRobotDatasetMetadata(...), plus support
    # for datasets whose root is an object-store URI (e.g. ``hf://``).
    ds_meta = load_dataset_metadata(
        dataset_cfg.repo_id,
        root=root,
        revision=dataset_cfg.revision,
        repo_type=repo_type,
        storage_options=dataset_cfg.storage_options,
        subfolder=dataset_cfg.subfolder,
    )
    if dataset_cfg.streaming and ds_meta.storage_format != DEFAULT_STORAGE_FORMAT:
        raise ValueError(
            f"dataset.streaming=True is not supported for storage_format="
            f"{ds_meta.storage_format!r}: StreamingLeRobotDataset only reads the default "
            f"{DEFAULT_STORAGE_FORMAT!r} layout. Note that some formats (e.g. 'lance') "
            "support remote map-style access without streaming mode."
        )
    if (
        not dataset_cfg.streaming
        and repo_type == "bucket"
        and ds_meta.storage_format == DEFAULT_STORAGE_FORMAT
    ):
        raise ValueError(
            f"repo_type='bucket' is streaming-only for the default {DEFAULT_STORAGE_FORMAT!r} "
            "storage format: set dataset.streaming=true to train from an HF Storage Bucket."
        )
    return ds_meta


def resolve_transforms(
    dataset_cfg: DatasetConfig, ds_meta: LeRobotDatasetMetadata
) -> DatasetTransformPipeline:
    """Build the transform pipeline of one dataset.

    The configured `transforms` run between two steps that depend on the dataset. `depth_output_unit`
    first converts the depth cameras recorded in another unit. `use_imagenet_stats` comes last, so that
    it covers every RGB camera of the transformed samples.

    Args:
        dataset_cfg (`DatasetConfig`):
            Dataset configuration that supplies `transforms`, `depth_output_unit` and `use_imagenet_stats`.
        ds_meta (`LeRobotDatasetMetadata`):
            Metadata of the stored dataset.

    Returns:
        `DatasetTransformPipeline`: The steps applied to each sample, its features and its statistics.
    """
    steps: list[DatasetTransform] = []
    for key in ds_meta.depth_keys:
        unit = (ds_meta.features[key].get("info") or {}).get("depth_unit")
        if unit is None:
            logger.warning(
                f"Depth feature {key!r} has no 'depth_unit' in its info (meta/info.json). Its frames and "
                f"stats are not converted to {dataset_cfg.depth_output_unit!r}."
            )
        elif unit != dataset_cfg.depth_output_unit:
            steps.append(
                ConvertDepthUnitTransform([key], from_unit=unit, to_unit=dataset_cfg.depth_output_unit)
            )
    steps.extend(dataset_cfg.transforms)
    if dataset_cfg.use_imagenet_stats:
        schema = LeRobotDatasetSchema(ds_meta, DatasetTransformPipeline(steps))
        rgb_keys = [key for key in schema.camera_keys if key not in schema.depth_keys]
        if rgb_keys:
            steps.append(UseImagenetStatsTransform(rgb_keys))
    return DatasetTransformPipeline(steps)


def _make_single_dataset(
    dataset_cfg: DatasetConfig,
    delta_timestamps: dict[str, list[float]] | None,
    transforms: DatasetTransformPipeline,
    *,
    episodes: list[int] | None,
    image_transforms: ImageTransforms | None,
    seed: int = DEFAULT_STREAMING_SEED,
    num_workers: int = 0,
) -> LeRobotDataset | StreamingLeRobotDataset:
    """Build a map-style or streaming dataset from `dataset_cfg`."""
    dataset: LeRobotDataset | StreamingLeRobotDataset
    if not dataset_cfg.streaming:
        dataset = LeRobotDataset(
            dataset_cfg.repo_id,
            root=dataset_cfg.root,
            episodes=episodes,
            delta_timestamps=delta_timestamps,
            image_transforms=image_transforms,
            revision=dataset_cfg.revision,
            video_backend=dataset_cfg.video_backend,
            return_uint8=True,
            tolerance_s=dataset_cfg.tolerance_s,
            transforms=transforms,
            repo_type=dataset_cfg.repo_type,
            video_decoder_cache_size=dataset_cfg.video_decoder_cache_size,
            storage_options=dataset_cfg.storage_options,
            subfolder=dataset_cfg.subfolder,
        )
    else:
        root = dataset_cfg.root
        repo_type = dataset_cfg.repo_type
        if is_bucket_root(dataset_cfg.repo_id, root):
            root, repo_type = None, "bucket"
        dataset = StreamingLeRobotDataset(
            dataset_cfg.repo_id,
            root=root,
            episodes=episodes,
            delta_timestamps=delta_timestamps,
            image_transforms=image_transforms,
            revision=dataset_cfg.revision,
            seed=seed,
            max_num_shards=max(1, num_workers),
            tolerance_s=dataset_cfg.tolerance_s,
            return_uint8=True,
            video_backend=dataset_cfg.video_backend,
            episode_pool_size=dataset_cfg.streaming_episode_pool_size,
            sampling_strategy=dataset_cfg.streaming_sampling_strategy,
            prefetch_episodes=dataset_cfg.streaming_prefetch_episodes,
            byte_budget_gb=dataset_cfg.streaming_byte_budget_gb,
            decode_threads=dataset_cfg.streaming_decode_threads,
            decoded_queue_size=dataset_cfg.streaming_decoded_queue_size,
            video_decoder_cache_size=dataset_cfg.video_decoder_cache_size,
            native_http_connections=dataset_cfg.streaming_native_http_connections,
            native_http_subranges=dataset_cfg.streaming_native_http_subranges,
            sidecar_lock_timeout_s=dataset_cfg.streaming_sidecar_lock_timeout_s,
            repeat=True,
            transforms=transforms,
            repo_type=repo_type,
            subfolder=dataset_cfg.subfolder,
        )

    return dataset


def make_train_eval_datasets(
    cfg: "TrainPipelineConfig",
) -> tuple[LeRobotDataset | StreamingLeRobotDataset, LeRobotDataset | None]:
    """Build the training dataset and an optional eval dataset from TrainPipelineConfig.

    Returns `(train_dataset, None)` when `cfg.dataset.eval_split == 0.0`, or splits episodes
    per task from metadata and builds train and eval datasets separately when `eval_split > 0.0`.
    """
    seed = cfg.seed if cfg.seed is not None else DEFAULT_STREAMING_SEED
    model_cfg = cfg.trainable_config
    dataset_cfg = cfg.dataset
    ds_meta = _load_metadata(dataset_cfg)
    delta_timestamps = resolve_delta_timestamps(model_cfg, dataset_cfg, ds_meta)
    transforms = resolve_transforms(dataset_cfg, ds_meta)
    episodes = resolve_episode_indices(
        dataset_cfg.episodes, ds_meta.total_episodes, dataset_cfg.exclude_episodes
    )
    train_episodes, eval_episodes = split_train_eval_episodes(ds_meta, dataset_cfg.eval_split, episodes)

    # On the "gpu" backend the workers only decode. lerobot-train augments each batch on the policy device.
    image_transforms_cfg = dataset_cfg.image_transforms
    train_image_transforms = (
        ImageTransforms(image_transforms_cfg)
        if image_transforms_cfg.enable and image_transforms_cfg.backend == "dataloader"
        else None
    )

    train_dataset = _make_single_dataset(
        dataset_cfg,
        delta_timestamps,
        transforms,
        episodes=train_episodes,
        image_transforms=train_image_transforms,
        seed=seed,
        num_workers=cfg.num_workers,
    )
    if not eval_episodes:
        return train_dataset, None

    n_train = len(train_episodes) if train_episodes is not None else ds_meta.total_episodes
    logger.info(
        f"Train/eval split: {n_train} train, {len(eval_episodes)} eval (eval_split={dataset_cfg.eval_split})"
    )
    eval_dataset = _make_single_dataset(
        dataset_cfg,
        delta_timestamps,
        transforms,
        episodes=eval_episodes,
        image_transforms=None,
    )
    return train_dataset, cast(LeRobotDataset, eval_dataset)
