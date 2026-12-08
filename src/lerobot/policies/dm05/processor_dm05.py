#!/usr/bin/env python

# Copyright 2026 Dexmal and HuggingFace Inc. team. All rights reserved.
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

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from lerobot.configs import FeatureType, NormalizationMode, PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import EnvTransition, TransitionKey
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    AddBatchDimensionProcessorStep,
    ComplementaryDataProcessorStep,
    DeviceProcessorStep,
    NormalizerProcessorStep,
    ObservationProcessorStep,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    RelativeActionsProcessorStep,
    RenameObservationsProcessorStep,
    UnnormalizerProcessorStep,
    load_pretrained_policy_processors,
    make_policy_processor_pipelines,
)
from lerobot.utils.constants import (
    ACTION,
    OBS_IMAGES,
    OBS_STATE,
    POLICY_POSTPROCESSOR_DEFAULT_NAME,
    POLICY_PREPROCESSOR_DEFAULT_NAME,
)
from lerobot.utils.hub import split_hub_reference
from lerobot.utils.import_utils import _transformers_available, require_package

from .configuration_dm05 import DM05Config
from .core.adapter import build_meta, normalize_task_batch
from .core.tokenization import DM05Tokenization, action_to_bin_tokens, fill_memory_slots
from .core.utils import DM05_STATE_BINS

if TYPE_CHECKING or _transformers_available:
    from transformers import AutoProcessor
else:
    AutoProcessor = None

# Runtime-only discretized state carried from the preprocessor to the policy.
STATE_BINS = "_dm05_state_bins"

# Gemma3 processor outputs carried from the preprocessor to the policy. They sit under the
# observation prefix so `batch_to_transition` keeps them on a round trip, unlike the private
# `_dm05_*` key above, which its complementary-data allowlist drops.
MODEL_INPUT_PREFIX = "observation.dm05."


@ProcessorStepRegistry.register(name="dm05_clip_normalized_processor")
@dataclass
class DM05ClipNormalizedProcessorStep(ProcessorStep):
    """Clamp quantile-normalized state and action into the range DM05 was trained on.

    Runs straight after `NormalizerProcessorStep`. Whether each field is clipped is decided
    once, at pipeline construction, from `norm_clip` and the normalization mapping, so a
    reloaded pipeline cannot silently disagree with the checkpoint.
    """

    clip_state: bool = False
    clip_action: bool = False

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        result = transition.copy()
        if self.clip_state:
            observation = result.get(TransitionKey.OBSERVATION)
            if isinstance(observation, dict) and (state := observation.get(OBS_STATE)) is not None:
                result[TransitionKey.OBSERVATION] = {
                    **observation,
                    OBS_STATE: torch.as_tensor(state).clamp(-1.0, 1.0),
                }
        if self.clip_action:
            action = result.get(TransitionKey.ACTION)
            if action is not None:
                result[TransitionKey.ACTION] = torch.as_tensor(action).clamp(-1.0, 1.0)
        return result

    def get_config(self) -> dict[str, Any]:
        """Return the serializable processor-step configuration."""
        return {"clip_state": self.clip_state, "clip_action": self.clip_action}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


@ProcessorStepRegistry.register(name="dm05_state_bins_processor")
@dataclass
class DM05StateBinsProcessorStep(ProcessorStep):
    """Discretize normalized state before tensors move to the model device."""

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        observation = transition.get(TransitionKey.OBSERVATION)
        state = observation.get(OBS_STATE) if isinstance(observation, dict) else None
        if state is None:
            raise ValueError("DM05 state tokenization requires observation.state.")
        state = torch.as_tensor(state)
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if state.ndim != 2:
            raise ValueError(f"DM05 expects batched state [B,D], got {tuple(state.shape)}.")

        result = transition.copy()
        complementary = dict(result.get(TransitionKey.COMPLEMENTARY_DATA) or {})
        complementary[STATE_BINS] = action_to_bin_tokens(state, DM05_STATE_BINS).tolist()
        result[TransitionKey.COMPLEMENTARY_DATA] = complementary
        return result

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


@ProcessorStepRegistry.register(name="dm05_tokenizer_processor")
@dataclass
class DM05TokenizerProcessorStep(ObservationProcessorStep):
    """Build Gemma3 inputs from a normalized, device-resident observation.

    Runs last in the input pipeline, after `DeviceProcessorStep`, so the saved
    `policy_preprocessor.json` describes the whole path from a raw batch to model-ready
    inputs. The Gemma assets travel with the pipeline through `save_artifacts`.
    """

    processor_name_or_path: str
    tokenizer_max_length: int | None = None
    add_state: bool = True
    image_keys: list[str] | None = None
    robot_type: str | None = None
    memory_image_key: str | None = None
    memory_frames: int = 0
    default_task: str = "Execute the robot action."

    # Injectable so a caller can hand over an already-loaded processor; never serialized.
    processor: Any = field(default=None, repr=False)
    _tokenization: Any = field(default=None, init=False, repr=False)

    def _load_processor(self) -> Any:
        """Load the Gemma processor on first use so building a pipeline stays offline."""
        if self.processor is None:
            require_package("transformers", extra="dm05")
            repo_id, revision = split_hub_reference(self.processor_name_or_path)
            self.processor = AutoProcessor.from_pretrained(
                repo_id, fix_mistral_regex=False, revision=revision, code_revision=revision
            )
        return self.processor

    @property
    def tokenization(self) -> DM05Tokenization:
        """Return the lazily built DM05 chat-template tokenizer."""
        if self._tokenization is None:
            self._tokenization = DM05Tokenization(
                processor=self._load_processor(),
                max_length=self.tokenizer_max_length,
                add_state=self.add_state,
                memory_frames=self.memory_frames,
            )
        return self._tokenization

    def observation(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Tokenize prompt, images, and optional normalized state bins."""
        if OBS_STATE not in observation:
            raise ValueError(f"DM05 requires `{OBS_STATE}` after preprocessing.")
        state = torch.as_tensor(observation[OBS_STATE])
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if state.ndim != 2:
            raise ValueError(f"DM05 expects batched state [B,D], got {tuple(state.shape)}.")

        # The configured keys are the whole camera set: an observation carrying an extra camera must
        # not silently change the image count or the rendered prompt.
        if not self.image_keys:
            raise ValueError(
                "DM05 has no cameras configured: declare them in input_features or set policy.image_keys."
            )
        image_keys = list(self.image_keys)
        if missing := [key for key in image_keys if key not in observation]:
            present = sorted(key for key in observation if key.startswith(OBS_IMAGES))
            raise ValueError(f"DM05 expects images at {missing}; the observation has {present}.")
        image_batches = []
        history_images = None
        valid_history = None
        remember_current_image = False

        def letterbox(images: torch.Tensor) -> torch.Tensor:
            images = images.float().div(255) if not images.is_floating_point() else images
            height, width = images.shape[-2:]
            side = max(height, width)
            top, left = (side - height) // 2, (side - width) // 2
            return torch.nn.functional.pad(images, (left, side - width - left, top, side - height - top))

        for key in image_keys:
            images = observation[key]
            if not torch.is_tensor(images):
                raise TypeError(f"DM05 expects tensor images at {key!r}, got {type(images).__name__}.")
            if images.ndim == 3:
                images = images.unsqueeze(0)
            if self.memory_frames and key == self.memory_image_key:
                if images.ndim == 4 and state.shape[0] == 1 and images.shape[0] == self.memory_frames + 1:
                    images = images.unsqueeze(0)
                    if (pad := observation.get(f"{key}_is_pad")) is not None and pad.ndim == 1:
                        observation[f"{key}_is_pad"] = pad.unsqueeze(0)
                if images.ndim == 5:
                    if images.shape[1] != self.memory_frames + 1:
                        raise ValueError("DM05-MEM dataset history length differs from memory_frames.")
                    pad = observation.get(f"{key}_is_pad")
                    if pad is None or tuple(pad.shape) != tuple(images.shape[:2]):
                        raise ValueError("DM05-MEM dataset history requires a matching _is_pad mask.")
                    valid_history = ~pad[:, :-1].to(torch.bool)
                    history_images = letterbox(images[:, :-1][valid_history])
                    images = images[:, -1]
                elif images.ndim == 4:
                    remember_current_image = True
                else:
                    raise ValueError("DM05-MEM expects its main camera as [B,T,C,H,W] or [B,C,H,W].")
            if images.ndim != 4 or images.shape[0] != state.shape[0]:
                raise ValueError(
                    f"DM05 expects images [B,C,H,W] with B={state.shape[0]} at {key!r}, "
                    f"got {tuple(images.shape)}."
                )
            image_batches.append(letterbox(images))

        batch_size = int(state.shape[0])
        complementary_data = self.transition.get(TransitionKey.COMPLEMENTARY_DATA) or {}
        state_bins = complementary_data.get(STATE_BINS)
        if self.add_state and (not isinstance(state_bins, list) or len(state_bins) != batch_size):
            raise ValueError("DM05 state bins are missing or do not match the batch size.")
        tasks = normalize_task_batch(complementary_data.get("task"), batch_size, self.default_task)
        meta = build_meta(image_keys)
        if self.robot_type is not None:
            meta["robot_type"] = self.robot_type
        samples = [
            {
                "prompt": tasks[index],
                "images": [images[index] for images in image_batches],
                "state_bins": None if state_bins is None else state_bins[index],
                "meta_data": meta,
            }
            for index in range(batch_size)
        ]
        tokenized = self.tokenization.tokenize_robot_batch(samples)
        if self.memory_frames:
            memory_image_key = self.memory_image_key
            if memory_image_key is None or memory_image_key not in image_keys:
                raise ValueError("DM05-MEM requires memory_image_key to name an active camera.")
            history_pixels = None
            if history_images is not None and history_images.shape[0]:
                history_pixels = self._load_processor().image_processor(
                    images=list(history_images), return_tensors="pt", do_rescale=False
                )["pixel_values"]
            if valid_history is not None:
                tokenized = fill_memory_slots(
                    tokenized, valid_history.to(device=tokenized["input_ids"].device), history_pixels
                )
            if remember_current_image:
                pixels = tokenized["pixel_values"]
                if pixels.shape[0] != batch_size * len(image_keys):
                    raise ValueError("DM05-MEM requires one preprocessed image per camera and frame.")
                camera_index = image_keys.index(memory_image_key)
                tokenized["history_current_pixel_values"] = pixels[camera_index :: len(image_keys)]
        device = image_batches[0].device
        return {
            **observation,
            **{
                f"{MODEL_INPUT_PREFIX}{key}": (
                    value if key == "history_current_pixel_values" else value.to(device)
                )
                for key, value in tokenized.items()
                if value is not None
            },
        }

    def get_config(self) -> dict[str, Any]:
        """Return the serializable processor-step configuration."""
        return {
            "processor_name_or_path": self.processor_name_or_path,
            "tokenizer_max_length": self.tokenizer_max_length,
            "add_state": self.add_state,
            "image_keys": list(self.image_keys) if self.image_keys else None,
            "robot_type": self.robot_type,
            "memory_image_key": self.memory_image_key,
            "memory_frames": self.memory_frames,
            "default_task": self.default_task,
        }

    def save_artifacts(self, save_directory: Path) -> dict[str, str]:
        """Save the Gemma assets so a checkpoint reloads its own tokenization offline."""
        artifact_path = Path("dm05_processor")
        target = save_directory / artifact_path
        if not (target / "processor_config.json").exists():
            self._load_processor().save_pretrained(target)
        return {"processor_name_or_path": artifact_path.as_posix()}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """Leave policy feature metadata unchanged.

        The tokenized sequence is padded to the longest sample in the batch, so its length
        varies per batch and no honest fixed shape can be declared here.
        """
        return features


@dataclass
@ProcessorStepRegistry.register(name="dm05_task_processor")
class DM05TaskProcessor(ComplementaryDataProcessorStep):
    """Normalize the task prompt field expected by DM05 tokenization."""

    default_task: str = "Execute the robot action."

    def complementary_data(self, complementary_data: dict[str, Any]) -> dict[str, Any]:
        """Normalize missing or blank task prompts in complementary data."""
        if (task := complementary_data.get("task")) is None:
            return {**complementary_data, "task": self.default_task}

        if isinstance(task, str):
            return {**complementary_data, "task": task.strip() or self.default_task}
        if isinstance(task, list):
            return {
                **complementary_data,
                "task": [str(item).strip() or self.default_task for item in task],
            }
        return complementary_data

    def get_config(self) -> dict[str, Any]:
        """Return the serializable processor-step configuration."""
        return {"default_task": self.default_task}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """Leave policy feature metadata unchanged."""
        return features


def dm05_image_keys(config: DM05Config) -> list[str]:
    """Return the ordered camera set the tokenizer renders, pinned from the policy config.

    Pinned rather than read from each observation, so an extra camera at inference cannot change
    the prompt with no error. Empty for a base checkpoint, whose cameras come from the dataset.
    """
    if config.input_features is None:
        raise ValueError("DM05Config.input_features must be resolved before building the processors.")
    input_features = config.input_features
    image_keys = (
        list(config.image_keys)
        if config.image_keys
        else sorted(key for key, feature in input_features.items() if feature.type is FeatureType.VISUAL)
    )
    if unknown := [key for key in image_keys if key not in input_features]:
        raise ValueError(f"DM05 image_keys are not declared in input_features: {unknown}.")
    if config.use_memory and config.memory_image_key not in image_keys:
        raise ValueError("DM05-MEM memory_image_key must be included in image_keys.")
    return image_keys


def dm05_clip_flags(config: DM05Config) -> dict[str, bool]:
    """Return which quantile-normalized fields are clipped to the range DM05 was trained on."""

    def clips_quantiles(feature_type: str) -> bool:
        return config.norm_clip and config.normalization_mapping.get(feature_type) in {
            NormalizationMode.QUANTILES,
            NormalizationMode.QUANTILE10,
        }

    return {"clip_state": clips_quantiles("STATE"), "clip_action": clips_quantiles("ACTION")}


def make_dm05_pre_post_processors(
    config: DM05Config,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
]:
    """Build the LeRobot processor pipeline for the OpenDM adapter."""

    config.validate_features()
    if config.device is None or config.input_features is None or config.output_features is None:
        raise ValueError(
            "DM05Config.device, input_features and output_features must be resolved before building the "
            "processors."
        )
    # OpenDM normalizes only numeric state/action fields.
    normalizer = NormalizerProcessorStep(
        features={
            OBS_STATE: config.input_features[OBS_STATE],
            ACTION: config.output_features[ACTION],
        },
        norm_map=config.normalization_mapping,
        stats=dataset_stats,
        normalize_observation_keys={OBS_STATE},
        eps=1e-6,
    )
    unnormalizer = UnnormalizerProcessorStep(
        features=config.output_features,
        norm_map=config.normalization_mapping,
        stats=dataset_stats,
        eps=1e-6,
    )
    relative_actions = RelativeActionsProcessorStep(
        enabled=config.use_relative_actions,
        exclude_joints=config.relative_exclude_joints,
        action_names=config.action_feature_names,
    )
    processor_source = config.processor_name_or_path or config.pretrained_name_or_path
    if not processor_source:
        raise ValueError("DM05 requires processor_name_or_path when creating a new processor pipeline.")

    if not (image_keys := dm05_image_keys(config)):
        raise ValueError("DM05 requires at least one visual input feature.")

    return make_policy_processor_pipelines(
        input_steps=[
            RenameObservationsProcessorStep(rename_map={}),
            AddBatchDimensionProcessorStep(),
            DM05TaskProcessor(),
            relative_actions,
            normalizer,
            DM05ClipNormalizedProcessorStep(**dm05_clip_flags(config)),
            DM05StateBinsProcessorStep(),
            DeviceProcessorStep(device=config.device),
            DM05TokenizerProcessorStep(
                processor_name_or_path=processor_source,
                tokenizer_max_length=config.tokenizer_max_length,
                add_state=config.add_state,
                image_keys=image_keys,
                robot_type=config.robot_type,
                memory_image_key=config.memory_image_key if config.use_memory else None,
                memory_frames=config.memory_frames if config.use_memory else 0,
            ),
        ],
        output_steps=[
            DeviceProcessorStep(device="cpu", float_dtype="float32"),
            unnormalizer,
            AbsoluteActionsProcessorStep(
                enabled=config.use_relative_actions,
            ),
        ],
    )


def make_dm05_pre_post_processors_from_pretrained(
    config: DM05Config,
    pretrained_path: str,
    *,
    revision: str | None = None,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    dataset_meta: Any | None = None,
    preprocessor_overrides: dict[str, Any] | None = None,
    postprocessor_overrides: dict[str, Any] | None = None,
    preprocessor_config_filename: str = f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json",
    postprocessor_config_filename: str = f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json",
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
]:
    """Load the checkpoint's pipelines, re-pinning the settings the active config owns.

    The camera set, state prompting, prompt length and clipping belong to the policy config, so a
    fine-tuning run honours them instead of the saved values: a base checkpoint picks up the
    dataset's cameras, and `--policy.add_state=false` takes effect. Loading for eval or resume uses
    the checkpoint's own config, so this changes nothing there. Explicit overrides still win.
    """
    # Fine-tuning stats arrive as the caller's normalizer overrides (lerobot-train injects the
    # dataset's); eval and resume keep the checkpoint's own, which the model was trained against.
    del dataset_stats, dataset_meta
    config_overrides: dict[str, dict[str, Any]] = {
        "dm05_tokenizer_processor": {
            "image_keys": dm05_image_keys(config),
            "robot_type": config.robot_type,
            "add_state": config.add_state,
            "tokenizer_max_length": config.tokenizer_max_length,
            "memory_image_key": config.memory_image_key if config.use_memory else None,
            "memory_frames": config.memory_frames if config.use_memory else 0,
        },
        "dm05_clip_normalized_processor": dm05_clip_flags(config),
    }
    for step, values in (preprocessor_overrides or {}).items():
        config_overrides[step] = {**config_overrides.get(step, {}), **values}
    return load_pretrained_policy_processors(
        pretrained_path,
        revision=revision,
        preprocessor_overrides=config_overrides,
        postprocessor_overrides=postprocessor_overrides,
        preprocessor_config_filename=preprocessor_config_filename,
        postprocessor_config_filename=postprocessor_config_filename,
        trust_remote_code=config.trust_remote_code,
    )
