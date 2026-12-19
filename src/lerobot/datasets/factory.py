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
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch

from lerobot.configs import DatasetConfig, PreTrainedConfig, RewardModelConfig
from lerobot.transforms import DatasetTransform, DatasetTransformPipeline, ImageTransforms
from lerobot.utils.constants import ACTION, IMAGENET_STATS, OBS_IMAGE, OBS_PREFIX, OBS_STATE, REWARD

from .dataset_metadata import LeRobotDatasetMetadata
from .lerobot_dataset import LeRobotDataset
from .storage import DEFAULT_STORAGE_FORMAT, is_bucket_root, load_dataset_metadata
from .streaming_dataset import DEFAULT_STREAMING_SEED, StreamingLeRobotDataset
from .utils import resolve_episode_indices

if TYPE_CHECKING:
    from lerobot.configs.train import TrainPipelineConfig

logger = logging.getLogger(__name__)


def resolve_delta_timestamps(
    cfg: PreTrainedConfig | RewardModelConfig,
    ds_meta: LeRobotDatasetMetadata,
    rename_map: dict[str, str] | None = None,
) -> dict[str, list[float]] | None:
    """Resolves delta_timestamps by reading from the 'delta_indices' properties of the config.

    Args:
        cfg (PreTrainedConfig | RewardModelConfig): The config to read delta_indices from. Both
            ``PreTrainedConfig`` and concrete ``RewardModelConfig`` subclasses expose the
            ``{observation,action,reward}_delta_indices`` properties used below.
        ds_meta (LeRobotDatasetMetadata): The dataset from which features and fps are used to build
            delta_timestamps against.

    Returns:
        dict[str, list[float]] | None: A dictionary of delta_timestamps, e.g.:
            {
                "observation.state": [-0.04, -0.02, 0]
                "observation.action": [-0.02, 0, 0.02]
            }
            returns `None` if the resulting dict is empty.
    """
    # Only policies that opt into modality-specific history (currently Pi05 with MEM)
    # define these; everything else falls back to the shared observation indices.
    explicit_image_indices = getattr(cfg, "image_observation_delta_indices", None)
    image_indices = (
        explicit_image_indices if explicit_image_indices is not None else cfg.observation_delta_indices
    )
    explicit_state_indices = getattr(cfg, "state_observation_delta_indices", None)
    state_indices = (
        explicit_state_indices if explicit_state_indices is not None else cfg.observation_delta_indices
    )

    delta_timestamps: dict[str, list[float]] = {}
    matched_image_keys: list[str] = []
    for key in ds_meta.features:
        policy_key = (rename_map or {}).get(key, key)
        if policy_key == REWARD and cfg.reward_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.reward_delta_indices]
        if policy_key == ACTION and cfg.action_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.action_delta_indices]
        # `OBS_IMAGE` matches both the `observation.image` and `observation.images.<cam>`
        # conventions; matching `OBS_IMAGES` alone would silently give singular-key
        # datasets no image history at all.
        if policy_key.startswith(OBS_IMAGE):
            indices = image_indices
            matched_image_keys.append(key)
        elif policy_key == OBS_STATE:
            indices = state_indices
        else:
            indices = cfg.observation_delta_indices if policy_key.startswith(OBS_PREFIX) else None
        if indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in indices]

    # A policy asking for an image history that no dataset key can supply would train
    # on single frames without any error, so fail instead of degrading silently.
    if explicit_image_indices is not None and len(explicit_image_indices) > 1 and not matched_image_keys:
        raise ValueError(
            f"{type(cfg).__name__} requests {len(explicit_image_indices)} history frames per camera, but no "
            f"dataset feature maps to an image key. Dataset features: {sorted(ds_meta.features)}. "
            "Image keys must be named `observation.image*` after applying `--rename_map`."
        )

    if len(delta_timestamps) == 0:
        return None

    return delta_timestamps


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


def _make_single_dataset(
    dataset_cfg: DatasetConfig,
    delta_timestamps: dict[str, list[float]] | None,
    *,
    episodes: list[int] | None,
    image_transforms: ImageTransforms | None,
    transforms: Sequence[DatasetTransform] | DatasetTransformPipeline | None = None,
    seed: int = DEFAULT_STREAMING_SEED,
    num_workers: int = 0,
) -> LeRobotDataset | StreamingLeRobotDataset:
    """Build a map-style or streaming dataset from `dataset_cfg` and apply ImageNet stats if enabled."""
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
            depth_output_unit=dataset_cfg.depth_output_unit,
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
            depth_output_unit=dataset_cfg.depth_output_unit,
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

    if dataset_cfg.use_imagenet_stats and dataset.stats is not None:
        for key in dataset.camera_keys:
            if key in dataset.depth_keys:
                continue  # Exclude depth keys from ImageNet stats
            dataset.stats.setdefault(key, {})
            for stats_type, stats in IMAGENET_STATS.items():
                dataset.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)

    return dataset


def make_train_eval_datasets(
    cfg: "TrainPipelineConfig",
) -> tuple[LeRobotDataset | StreamingLeRobotDataset, LeRobotDataset | None]:
    """Build the training dataset and an optional eval dataset from TrainPipelineConfig.

    Returns `(train_dataset, None)` when `cfg.dataset.eval_split == 0.0`, or splits episodes
    per task from metadata and builds train and eval datasets separately when `eval_split > 0.0`.
    """
    seed = cfg.seed if cfg.seed is not None else DEFAULT_STREAMING_SEED
    ds_meta = _load_metadata(cfg.dataset)
    delta_timestamps = resolve_delta_timestamps(cfg.trainable_config, ds_meta, cfg.rename_map)
    pipeline = (
        DatasetTransformPipeline(cfg.dataset.transforms, ds_meta.features) if cfg.dataset.transforms else None
    )
    episodes = resolve_episode_indices(
        cfg.dataset.episodes, ds_meta.total_episodes, cfg.dataset.exclude_episodes
    )
    train_episodes, eval_episodes = split_train_eval_episodes(ds_meta, cfg.dataset.eval_split, episodes)

    # On the "gpu" backend the workers only decode. lerobot-train augments each batch on the policy device.
    image_transforms_cfg = cfg.dataset.image_transforms
    train_image_transforms = (
        ImageTransforms(image_transforms_cfg)
        if image_transforms_cfg.enable and image_transforms_cfg.backend == "dataloader"
        else None
    )

    train_dataset = _make_single_dataset(
        cfg.dataset,
        delta_timestamps,
        episodes=train_episodes,
        image_transforms=train_image_transforms,
        transforms=pipeline,
        seed=seed,
        num_workers=cfg.num_workers,
    )
    if not eval_episodes:
        return train_dataset, None

    n_train = len(train_episodes) if train_episodes is not None else ds_meta.total_episodes
    logger.info(
        f"Train/eval split: {n_train} train, {len(eval_episodes)} eval (eval_split={cfg.dataset.eval_split})"
    )
    eval_dataset = _make_single_dataset(
        cfg.dataset,
        delta_timestamps,
        episodes=eval_episodes,
        image_transforms=None,
        transforms=pipeline,
    )
    return train_dataset, cast(LeRobotDataset, eval_dataset)
