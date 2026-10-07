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
import warnings
from collections.abc import Mapping, Sequence
from functools import singledispatch
from typing import Any

import einops
import gymnasium as gym
import numpy as np
import torch
from torch import Tensor

from lerobot.configs import FeatureType, PipelineFeatureType, PolicyFeature, PreTrainedConfig
from lerobot.processor import PolicyAction, PolicyProcessorPipeline, rename_keys
from lerobot.sim import EnvDescriptor
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGE, OBS_IMAGES, OBS_STATE, OBS_STR
from lerobot.utils.utils import get_channel_first_image_shape

from .configs import EnvConfig
from .factory import descriptor_features

logger = logging.getLogger(__name__)


def _convert_nested_dict(d):
    result = {}
    for k, v in d.items():
        if isinstance(v, dict):
            result[k] = _convert_nested_dict(v)
        elif isinstance(v, np.ndarray):
            result[k] = torch.from_numpy(v)
        else:
            result[k] = v
    return result


DEPTH_SUFFIX = "_depth"


def _depth_to_tensor(depth: np.ndarray) -> Tensor:
    """A metric depth map as a `(B, 1, H, W)` float32 tensor.

    Depth is not an image: it is float, already in metres, and has one channel,
    so it skips the uint8 / channel-last / divide-by-255 handling RGB gets.
    Accepts `(H, W)`, `(B, H, W)` or `(B, H, W, 1)`.
    """
    tensor = torch.from_numpy(np.ascontiguousarray(depth)).to(torch.float32)
    if tensor.dim() == 4 and tensor.shape[-1] == 1:
        tensor = tensor.squeeze(-1)
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 3:
        raise ValueError(f"expected depth as (H, W), (B, H, W) or (B, H, W, 1), got {tuple(depth.shape)}")
    return tensor.unsqueeze(1)


def preprocess_observation(observations: dict[str, np.ndarray]) -> dict[str, Tensor]:
    # TODO(jadechoghari, imstevenpmwork): refactor this to use features from the environment (no hardcoding)
    """Convert environment observation to LeRobot format observation.
    Args:
        observation: Dictionary of observation batches from a Gym vector environment.
    Returns:
        Dictionary of observation batches with keys renamed to LeRobot format and values as tensors.
    """
    # map to expected inputs for the policy
    return_observations = {}
    if "pixels" in observations:
        if isinstance(observations["pixels"], dict):
            imgs = {f"{OBS_IMAGES}.{key}": img for key, img in observations["pixels"].items()}
        else:
            imgs = {OBS_IMAGE: observations["pixels"]}

        for imgkey, img in imgs.items():
            if imgkey.endswith(DEPTH_SUFFIX):
                return_observations[imgkey] = _depth_to_tensor(img)
                continue

            # TODO(aliberts, rcadene): use transforms.ToTensor()?
            img_tensor = torch.from_numpy(img)

            # When preprocessing observations in a non-vectorized environment, we need to add a batch dimension.
            # This is the case for human-in-the-loop RL where there is only one environment.
            if img_tensor.ndim == 3:
                img_tensor = img_tensor.unsqueeze(0)
            _, h, w, c = img_tensor.shape
            if not (c < h and c < w):
                raise ValueError(f"Expected channel-last images, got shape {tuple(img_tensor.shape)}")
            if img_tensor.dtype != torch.uint8:
                raise ValueError(f"Expected uint8 images, got {img_tensor.dtype}")

            # convert to channel first of type float32 in range [0,1]
            img_tensor = einops.rearrange(img_tensor, "b h w c -> b c h w").contiguous()
            img_tensor = img_tensor.type(torch.float32)
            img_tensor /= 255

            return_observations[imgkey] = img_tensor

    # Per-camera pinhole intrinsics, emitted next to depth so it can be unprojected.
    for camera, matrix in observations.get("intrinsics", {}).items():
        intrinsics = torch.as_tensor(np.ascontiguousarray(matrix), dtype=torch.float32)
        if intrinsics.dim() == 2:
            intrinsics = intrinsics.unsqueeze(0)
        return_observations[f"{OBS_STR}.intrinsics.{camera}"] = intrinsics

    if "environment_state" in observations:
        env_state = torch.from_numpy(observations["environment_state"]).float()
        if env_state.dim() == 1:
            env_state = env_state.unsqueeze(0)

        return_observations[OBS_ENV_STATE] = env_state

    if "agent_pos" in observations:
        agent_pos = torch.from_numpy(observations["agent_pos"]).float()
        if agent_pos.dim() == 1:
            agent_pos = agent_pos.unsqueeze(0)
        return_observations[OBS_STATE] = agent_pos

    if "robot_state" in observations:
        return_observations[f"{OBS_STR}.robot_state"] = _convert_nested_dict(observations["robot_state"])

    # Handle IsaacLab Arena format: observations have 'policy' and 'camera_obs' keys
    if "policy" in observations:
        return_observations[f"{OBS_STR}.policy"] = observations["policy"]

    if "camera_obs" in observations:
        return_observations[f"{OBS_STR}.camera_obs"] = observations["camera_obs"]

    # Pass through any remaining ndarray/tensor keys not already handled above,
    # so env plugins can expose extra observation keys via get_env_processors().
    _handled = {
        "pixels",
        "intrinsics",
        "environment_state",
        "agent_pos",
        "robot_state",
        "policy",
        "camera_obs",
    }
    for key, value in observations.items():
        if key in _handled:
            continue
        target = f"{OBS_STR}.{key}"
        if target in return_observations:
            continue
        if isinstance(value, np.ndarray):
            val = torch.from_numpy(value).float()
            if val.dim() == 1:
                val = val.unsqueeze(0)
            return_observations[target] = val
        elif isinstance(value, Tensor):
            val = value.float()
            if val.dim() == 1:
                val = val.unsqueeze(0)
            return_observations[target] = val

    return return_observations


def prepare_canonical_observation(observations: dict[str, np.ndarray]) -> dict[str, Tensor]:
    """Convert batched sim observations to tensors; uint8 BHWC images become float BCHW in [0, 1]."""
    result = {}
    for name, value in observations.items():
        tensor = torch.from_numpy(value)
        if value.dtype == np.uint8 and value.ndim == 4:
            tensor = tensor.permute(0, 3, 1, 2).contiguous().float() / 255
        elif tensor.is_floating_point():
            tensor = tensor.float()
        result[name] = tensor
    return result


def env_to_policy_features(env_cfg: EnvConfig) -> dict[str, PolicyFeature]:
    # TODO(jadechoghari, imstevenpmwork): remove this hardcoding of keys and just use the nested keys as is
    # (need to also refactor preprocess_observation and externalize normalization from policies)
    policy_features = {}
    for key, ft in env_cfg.features.items():
        if ft.type is FeatureType.VISUAL:
            if len(ft.shape) != 3:
                raise ValueError(f"Number of dimensions of {key} != 3 (shape={ft.shape})")

            shape = get_channel_first_image_shape(ft.shape)
            feature = PolicyFeature(type=ft.type, shape=shape)
        else:
            feature = ft

        # Only envs that declare their own features map them; the others keep their keys.
        policy_key = env_cfg.features_map.get(key, key)
        policy_features[policy_key] = feature

    return policy_features


def _observation_features(descriptor: EnvDescriptor) -> dict[str, PolicyFeature]:
    """Return the sim's observation features as the policy side receives them, images channel first."""
    return {
        name: PolicyFeature(feature.type, (feature.shape[2], *feature.shape[:2]))
        if feature.type is FeatureType.VISUAL
        else feature
        for name, feature in descriptor_features(descriptor).items()
        if name != ACTION
    }


# TODO: Consider refactoring the validation ways in the future.
def validate_checkpoint(
    descriptor: EnvDescriptor,
    config: PreTrainedConfig,
    rename_map: dict[str, str],
    *,
    env_preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]] | None = None,
    env_postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction] | None = None,
) -> None:
    """Raise if the checkpoint's features don't match the sim's `descriptor`.

    The checkpoint is admitted on what the environment processors produce, read from their
    `transform_features`: the observation after `env_preprocessor` and then `rename_map`, and the action
    after `env_postprocessor`. Image sizes and the policy's placeholder cameras (`empty_cameras`) are not checked.
    """
    observed = _observation_features(descriptor)
    if env_preprocessor is not None:
        features = {PipelineFeatureType.OBSERVATION: observed, PipelineFeatureType.ACTION: {}}
        observed = env_preprocessor.transform_features(features)[PipelineFeatureType.OBSERVATION]
    available = rename_keys(observed, rename_map)
    placeholders = {f"{OBS_IMAGES}.empty_camera_{i}" for i in range(getattr(config, "empty_cameras", 0))}
    for name, expected in (config.input_features or {}).items():
        if name in placeholders:
            continue
        if name not in available:
            raise ValueError(f"Checkpoint feature missing from the simulator (check --rename_map): {name}")
        actual = available[name]
        if actual.type is FeatureType.VISUAL:
            compatible = len(expected.shape) == 3 and expected.shape[0] == actual.shape[0]
        else:
            compatible = tuple(expected.shape) == tuple(actual.shape)
        if not compatible:
            raise ValueError(
                f"Checkpoint feature shape mismatch for {name}: expected {expected.shape}, got {actual.shape}"
            )
    action = (config.output_features or {}).get(ACTION)
    if action is None:
        raise ValueError("Checkpoint must declare the canonical action feature")
    commanded = action
    if env_postprocessor is not None:
        features = {PipelineFeatureType.ACTION: {ACTION: action}, PipelineFeatureType.OBSERVATION: {}}
        commanded = env_postprocessor.transform_features(features)[PipelineFeatureType.ACTION][ACTION]
    if tuple(commanded.shape) != descriptor.action_feature.shape:
        raise ValueError(
            f"Checkpoint action dimension differs from the simulator: the checkpoint predicts "
            f"{tuple(action.shape)}, its environment processors command {tuple(commanded.shape)} and the "
            f"simulator expects {descriptor.action_feature.shape}"
        )


def _sub_env_has_attr(env: gym.vector.VectorEnv, attr: str) -> bool:
    try:
        env.get_attr(attr)
        return True
    except Exception:
        return False


def check_env_attributes_and_types(env: gym.vector.VectorEnv) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("once", UserWarning)

        if not (_sub_env_has_attr(env, "task_description") and _sub_env_has_attr(env, "task")):
            warnings.warn(
                "The environment does not have 'task_description' and 'task'. Some policies require these features.",
                UserWarning,
                stacklevel=2,
            )


def _close_single_env(env: Any) -> None:
    try:
        env.close()
    except Exception as exc:
        logger.warning("Failed to close env %s: %s", env, exc)


@singledispatch
def close_envs(obj: Any) -> None:
    """Default: raise if the type is not recognized."""
    raise NotImplementedError(f"close_envs not implemented for type {type(obj).__name__}")


@close_envs.register
def _(env: Mapping) -> None:
    for v in env.values():
        if isinstance(v, Mapping):
            close_envs(v)
        elif hasattr(v, "close"):
            _close_single_env(v)


@close_envs.register
def _(envs: Sequence) -> None:
    if isinstance(envs, (str | bytes)):
        return
    for v in envs:
        if isinstance(v, Mapping) or isinstance(v, Sequence) and not isinstance(v, (str | bytes)):
            close_envs(v)
        elif hasattr(v, "close"):
            _close_single_env(v)


@close_envs.register
def _(env: gym.Env) -> None:
    _close_single_env(env)
