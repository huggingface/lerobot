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
from typing import TYPE_CHECKING, Any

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


def _resolve_train_eval_episodes(
    dataset_cfg: DatasetConfig, ds_meta: LeRobotDatasetMetadata
) -> tuple[list[int] | None, list[int]]:
    """Select the episodes to train on, and hold out the last `eval_split` of them per task for evaluation.

    The train episodes are `None` when the dataset is read as a whole.
    """
    episodes = resolve_episode_indices(
        dataset_cfg.episodes, ds_meta.total_episodes, dataset_cfg.exclude_episodes
    )
    if dataset_cfg.eval_split == 0.0:
        return episodes, []

    if episodes is None:
        episodes = list(range(ds_meta.total_episodes))
    # `ds_meta.episodes` is None for an empty dataset.
    episode_tasks = ds_meta.episodes["tasks"] if episodes else []
    task_to_episodes: dict[str, list[int]] = {}
    for ep_idx in episodes:
        task_key = episode_tasks[ep_idx][0] if episode_tasks[ep_idx] else ""
        task_to_episodes.setdefault(task_key, []).append(ep_idx)

    train_episodes: list[int] = []
    eval_episodes: list[int] = []
    for eps in task_to_episodes.values():
        n_eval = math.ceil(len(eps) * dataset_cfg.eval_split)
        train_episodes.extend(eps[: len(eps) - n_eval])
        eval_episodes.extend(eps[len(eps) - n_eval :])

    if not train_episodes:
        raise ValueError(
            f"eval_split={dataset_cfg.eval_split} leaves 0 training episodes from {len(episodes)} total."
        )
    logger.info(
        f"Train/eval split: {len(train_episodes)} train, {len(eval_episodes)} eval "
        f"(eval_split={dataset_cfg.eval_split})"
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


def _make_image_transforms(dataset_cfg: DatasetConfig) -> ImageTransforms | None:
    """Create the augmentations that run in the DataLoader workers.

    On the "gpu" backend the workers only decode, and lerobot-train augments each batch on the policy device.
    """
    cfg = dataset_cfg.image_transforms
    return ImageTransforms(cfg) if cfg.enable and cfg.backend == "dataloader" else None


def _make_single_dataset(
    dataset_cfg: DatasetConfig,
    model_cfg: PreTrainedConfig | RewardModelConfig,
    *,
    seed: int | None,
    num_workers: int,
) -> tuple[LeRobotDataset | StreamingLeRobotDataset, LeRobotDataset | None]:
    """Build the training dataset of `dataset_cfg`, and the eval dataset when `eval_split > 0.0`."""
    ds_meta = _load_metadata(dataset_cfg)
    delta_timestamps = resolve_delta_timestamps(model_cfg, dataset_cfg, ds_meta)
    train_episodes, eval_episodes = _resolve_train_eval_episodes(dataset_cfg, ds_meta)
    image_transforms = _make_image_transforms(dataset_cfg)

    # The same for both dataset classes, and for the train and eval datasets.
    shared_kwargs: dict[str, Any] = {
        "root": dataset_cfg.root,
        "revision": dataset_cfg.revision,
        "repo_type": dataset_cfg.repo_type,
        "subfolder": dataset_cfg.subfolder,
        "delta_timestamps": delta_timestamps,
        "tolerance_s": dataset_cfg.tolerance_s,
        "transforms": resolve_transforms(dataset_cfg, ds_meta),
        "video_backend": dataset_cfg.video_backend,
        "video_decoder_cache_size": dataset_cfg.video_decoder_cache_size,
        "return_uint8": True,
    }
    if dataset_cfg.streaming:
        streaming_dataset = StreamingLeRobotDataset(
            dataset_cfg.repo_id,
            episodes=train_episodes,
            image_transforms=image_transforms,
            seed=seed if seed is not None else DEFAULT_STREAMING_SEED,
            max_num_shards=max(1, num_workers),
            episode_pool_size=dataset_cfg.streaming_episode_pool_size,
            sampling_strategy=dataset_cfg.streaming_sampling_strategy,
            prefetch_episodes=dataset_cfg.streaming_prefetch_episodes,
            byte_budget_gb=dataset_cfg.streaming_byte_budget_gb,
            decode_threads=dataset_cfg.streaming_decode_threads,
            decoded_queue_size=dataset_cfg.streaming_decoded_queue_size,
            native_http_connections=dataset_cfg.streaming_native_http_connections,
            native_http_subranges=dataset_cfg.streaming_native_http_subranges,
            sidecar_lock_timeout_s=dataset_cfg.streaming_sidecar_lock_timeout_s,
            repeat=True,
            **shared_kwargs,
        )
        return streaming_dataset, None  # `DatasetConfig` rejects `eval_split` with streaming

    train_dataset = LeRobotDataset(
        dataset_cfg.repo_id,
        episodes=train_episodes,
        image_transforms=image_transforms,
        storage_options=dataset_cfg.storage_options,
        **shared_kwargs,
    )
    if not eval_episodes:
        return train_dataset, None
    eval_dataset = LeRobotDataset(
        dataset_cfg.repo_id,
        episodes=eval_episodes,
        image_transforms=None,
        storage_options=dataset_cfg.storage_options,
        **shared_kwargs,
    )
    return train_dataset, eval_dataset


def make_train_eval_datasets(
    cfg: "TrainPipelineConfig",
) -> tuple[LeRobotDataset | StreamingLeRobotDataset, LeRobotDataset | None]:
    """Build the training dataset of `cfg.dataset`, and the eval dataset when `eval_split > 0.0`."""
    return _make_single_dataset(cfg.dataset, cfg.trainable_config, seed=cfg.seed, num_workers=cfg.num_workers)
