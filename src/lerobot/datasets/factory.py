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

import torch

from lerobot.configs import DatasetConfig, PreTrainedConfig, RewardModelConfig
from lerobot.transforms import ImageTransforms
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


def _make_image_transforms(dataset_cfg: DatasetConfig) -> ImageTransforms | None:
    """Create the augmentations that run in the DataLoader workers.

    On the "gpu" backend the workers only decode, and lerobot-train augments each batch on the policy device.
    """
    cfg = dataset_cfg.image_transforms
    return ImageTransforms(cfg) if cfg.enable and cfg.backend == "dataloader" else None


def _apply_imagenet_stats(
    dataset_cfg: DatasetConfig, dataset: LeRobotDataset | StreamingLeRobotDataset
) -> None:
    """Replace the statistics of the RGB cameras with those of ImageNet if `use_imagenet_stats` is set."""
    if not dataset_cfg.use_imagenet_stats:
        return
    for key in dataset.meta.camera_keys:
        if key in dataset.meta.depth_keys:
            continue  # Exclude depth keys from ImageNet stats
        dataset.meta.stats.setdefault(key, {})
        for stats_type, stats in IMAGENET_STATS.items():
            dataset.meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)


def _make_single_dataset(
    dataset_cfg: DatasetConfig,
    model_cfg: PreTrainedConfig | RewardModelConfig,
    *,
    rename_map: dict[str, str],
    seed: int | None,
    num_workers: int,
) -> tuple[LeRobotDataset | StreamingLeRobotDataset, LeRobotDataset | None]:
    """Build the training dataset of `dataset_cfg`, and the eval dataset when `eval_split > 0.0`."""
    ds_meta = _load_metadata(dataset_cfg)
    delta_timestamps = resolve_delta_timestamps(model_cfg, ds_meta, rename_map)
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
        "video_backend": dataset_cfg.video_backend,
        "video_decoder_cache_size": dataset_cfg.video_decoder_cache_size,
        "depth_output_unit": dataset_cfg.depth_output_unit,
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
        _apply_imagenet_stats(dataset_cfg, streaming_dataset)
        return streaming_dataset, None  # `DatasetConfig` rejects `eval_split` with streaming

    train_dataset = LeRobotDataset(
        dataset_cfg.repo_id,
        episodes=train_episodes,
        image_transforms=image_transforms,
        storage_options=dataset_cfg.storage_options,
        **shared_kwargs,
    )
    _apply_imagenet_stats(dataset_cfg, train_dataset)
    if not eval_episodes:
        return train_dataset, None
    eval_dataset = LeRobotDataset(
        dataset_cfg.repo_id,
        episodes=eval_episodes,
        image_transforms=None,
        storage_options=dataset_cfg.storage_options,
        **shared_kwargs,
    )
    _apply_imagenet_stats(dataset_cfg, eval_dataset)
    return train_dataset, eval_dataset


def make_train_eval_datasets(
    cfg: "TrainPipelineConfig",
) -> tuple[LeRobotDataset | StreamingLeRobotDataset, LeRobotDataset | None]:
    """Build the training dataset of `cfg.dataset`, and the eval dataset when `eval_split > 0.0`."""
    return _make_single_dataset(
        cfg.dataset,
        cfg.trainable_config,
        rename_map=cfg.rename_map,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
    )
