# Copyright 2027 The HuggingFace Inc. team. All rights reserved.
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


"""Portable Lambda0 preprocessing and released, unclipped q01/scale normalization."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import functional

from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import EnvTransition, TransitionKey
from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    DeviceProcessorStep,
    PolicyAction,
    PolicyActionProcessorStep,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    RenameObservationsProcessorStep,
    load_pretrained_policy_processors,
    make_policy_processor_pipelines,
)
from lerobot.utils.constants import OBS_STATE, PAD_TIME
from lerobot.utils.import_utils import _transformers_available, require_package

from .action_specs import action_space_specs_from_config
from .configuration_lambda0 import Lambda0Config

if TYPE_CHECKING or _transformers_available:
    from .processing_lambda0 import Lambda0Processor
else:
    Lambda0Processor = None


def validate_normalization(payload: dict[str, Any], action_space_id: int) -> None:
    """Validate the released statistics before any observation is transformed."""
    spec = action_space_specs_from_config(None)[action_space_id]
    if payload.get("schema_version") != 1 or payload.get("method") != "q01_q99":
        raise ValueError("Lambda0 requires schema 1 q01_q99 statistics from an OpenLambda data bundle.")
    if payload.get("release_contract") != "lambda0_velocity_v1":
        raise ValueError("Unsupported Lambda0 normalization release contract.")
    if payload.get("action_space") != spec.name or not payload.get("dataset_name"):
        raise ValueError("Normalization must identify a dataset and match the selected action space.")
    if payload.get("normalization_contract") != "quantile_q01_q99_v1" or payload.get("clip") is not None:
        raise ValueError("Lambda0 requires the unclipped quantile_q01_q99_v1 normalization contract.")
    coordinate_contracts = {
        2: "g1_real_absolute_v1",
        3: "psi_simple_absolute_v1",
        5: "humano_g1_sonic_dex3_v1",
    }
    if not payload.get("coordinate_contract") or (
        action_space_id in coordinate_contracts
        and payload["coordinate_contract"] != coordinate_contracts[action_space_id]
    ):
        raise ValueError("Normalization coordinate contract differs from the selected action space.")
    for key, width in (("action", spec.action_dim), ("proprio", spec.proprio_dim)):
        block = payload.get(key, {})
        for name in ("q01", "location", "scale"):
            value = torch.as_tensor(block.get(name, []), dtype=torch.float32)
            if value.shape != (width,) or not torch.isfinite(value).all():
                raise ValueError(f"Invalid {key}.{name}: expected {width} finite values.")
            if name == "scale" and not (value > 0).all():
                raise ValueError("Normalization scales must be positive.")
        if payload.get(f"{key}_dim", width) != width:
            raise ValueError(f"Normalization {key}_dim differs from the selected action space.")


def _affine(value: torch.Tensor, block: dict[str, Any], inverse: bool = False) -> torch.Tensor:
    value = value.float()
    location = torch.as_tensor(block["q01"], dtype=torch.float32, device=value.device)
    scale = torch.as_tensor(block["scale"], dtype=torch.float32, device=value.device)
    if value.shape[-1] != location.numel() or not torch.isfinite(value).all():
        raise ValueError("Normalization input has the wrong width or non-finite values.")
    # Preserve upstream operation order, including small-span/constant dimensions.
    if inverse:
        return (value + 1) / 2 * (2 * scale) + location
    return (value - location) / (2 * scale) * 2 - 1


@ProcessorStepRegistry.register("lambda0_inputs")
@dataclass
class Lambda0InputStep(ProcessorStep):
    """Normalize one embodiment and encode main/auxiliary images with Qwen3.5."""

    processor_name_or_path: str
    normalization: dict[str, Any]
    camera_keys: list[str]
    model_config: dict[str, Any]
    action_space_id: int
    embodiment_id: int
    supervise_terminal_padding: bool = True
    _processor: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        validate_normalization(self.normalization, self.action_space_id)
        if not self.camera_keys or len(set(self.camera_keys)) != len(self.camera_keys):
            raise ValueError("Provide a non-empty, ordered list of unique camera keys.")

    @property
    def processor(self):
        """Load the official processor lazily from pinned or checkpoint-local assets."""
        if self._processor is None:
            require_package("transformers", extra="lambda0")
            self._processor = Lambda0Processor.from_pretrained(self.processor_name_or_path)
        return self._processor

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """Produce model inputs and explicit masks without mutating the caller's batch."""
        observation = transition.get(TransitionKey.OBSERVATION) or {}
        state = observation[OBS_STATE]
        if state.ndim != 2:
            raise ValueError("Lambda0 expects batched state shaped (B, state_dim).")
        normalized = _affine(state, self.normalization["proprio"])
        complementary = dict(transition.get(TransitionKey.COMPLEMENTARY_DATA) or {})
        tasks = complementary.get("task")
        if isinstance(tasks, str):
            tasks = [tasks]
        if not tasks or len(tasks) != len(state):
            raise ValueError("A task instruction is required for every observation.")
        for key in self.camera_keys:
            if key not in observation or observation[key].ndim != 4 or len(observation[key]) != len(state):
                raise ValueError(f"Missing or malformed camera {key}; expected (B, C, H, W).")
        images = [[observation[key][index] for key in self.camera_keys] for index in range(len(state))]
        encoded = self.processor(
            images=images,
            language_instruction=tasks,
            proprio=normalized,
            proprio_valid_mask=torch.ones_like(normalized, dtype=torch.bool),
            state_conditioning_mode=self.model_config.get("state_conditioning_mode", "discrete_vlm"),
            state_discrete_bins=self.model_config.get("state_discrete_bins", 256),
        )
        specs = action_space_specs_from_config(self.model_config.get("action_space_specs"))
        max_state = max(spec.proprio_dim for spec in specs.values())
        max_action = max(spec.action_dim for spec in specs.values())
        state_padding = max_state - normalized.shape[-1]
        complementary.update(encoded)
        complementary.update(
            proprio=functional.pad(normalized, (0, state_padding)),
            proprio_valid_mask=functional.pad(
                torch.ones_like(normalized, dtype=torch.bool), (0, state_padding)
            ),
            action_space_id=torch.full((len(state),), self.action_space_id, dtype=torch.long),
            embodiment_id=torch.full((len(state),), self.embodiment_id, dtype=torch.long),
        )
        output = transition.copy()
        action = transition.get(TransitionKey.ACTION)
        if action is not None:
            if not isinstance(action, torch.Tensor):
                raise TypeError("Training actions must be tensors.")
            if action.ndim != 3 or action.shape[:2] != (len(state), 50):
                raise ValueError("Training actions must have shape (B, 50, action_dim).")
            action = _affine(action, self.normalization["action"])
            mask = torch.ones_like(action, dtype=torch.bool)
            time_padding = complementary.get(f"{PAD_TIME}.action")
            if not self.supervise_terminal_padding and time_padding is not None:
                if time_padding.shape != action.shape[:2]:
                    raise ValueError("pad.time.action must have shape (B, 50).")
                mask &= ~time_padding.to(device=mask.device, dtype=torch.bool).unsqueeze(-1)
            padding = max_action - action.shape[-1]
            output[TransitionKey.ACTION] = functional.pad(action.masked_fill(~mask, 0), (0, padding))
            complementary["action_valid_mask"] = functional.pad(mask, (0, padding))
        output[TransitionKey.COMPLEMENTARY_DATA] = complementary
        return output

    def get_config(self) -> dict[str, Any]:
        """Serialize identities, operation settings, and the exact released statistics."""
        return {
            "processor_name_or_path": self.processor_name_or_path,
            "normalization": self.normalization,
            "camera_keys": self.camera_keys,
            "model_config": self.model_config,
            "action_space_id": self.action_space_id,
            "embodiment_id": self.embodiment_id,
            "supervise_terminal_padding": self.supervise_terminal_padding,
        }

    def save_artifacts(self, save_directory: Path) -> dict[str, str]:
        """Bundle the image processor, tokenizer, and chat template for offline reload."""
        self.processor.save_pretrained(str(save_directory / "qwen_processor"))
        return {"processor_name_or_path": "qwen_processor"}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """Keep public robot feature widths; model padding remains internal."""
        return {kind: values.copy() for kind, values in features.items()}


@ProcessorStepRegistry.register("lambda0_outputs")
@dataclass
class Lambda0OutputStep(PolicyActionProcessorStep):
    """Restore physical action units using the checkpoint's exact affine transform."""

    normalization: dict[str, Any]
    action_space_id: int

    def __post_init__(self) -> None:
        validate_normalization(self.normalization, self.action_space_id)

    def action(self, action: torch.Tensor) -> torch.Tensor:
        """Unnormalize a single action or a complete action chunk without clipping."""
        return _affine(action, self.normalization["action"], inverse=True)

    def get_config(self) -> dict[str, Any]:
        """Store the normalization contract alongside the pipeline."""
        return {"normalization": self.normalization, "action_space_id": self.action_space_id}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """Preserve the selected embodiment's external action shape."""
        return {kind: values.copy() for kind, values in features.items()}


def make_lambda0_pre_post_processors(
    config: Lambda0Config, dataset_stats: dict[str, Any] | None = None
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Build Lambda0 pipelines using the explicitly supplied release normalization.

    Generic dataset statistics do not replace release statistics: their handling of
    constant dimensions can differ. Convert a matching OpenLambda data bundle first.
    """
    config.validate_features()
    if config.device is None:
        raise ValueError("Configure a device before creating processors.")
    return make_policy_processor_pipelines(
        input_steps=[
            RenameObservationsProcessorStep(rename_map={}),
            AddBatchDimensionProcessorStep(),
            Lambda0InputStep(
                processor_name_or_path=config.processor_name_or_path,
                normalization=config.normalization,
                camera_keys=list(config.camera_keys or config.image_features),
                model_config=config.model_config,
                action_space_id=config.action_space_id,
                embodiment_id=config.embodiment_id,
                supervise_terminal_padding=config.supervise_terminal_padding,
            ),
            DeviceProcessorStep(device=config.device),
        ],
        output_steps=[
            Lambda0OutputStep(config.normalization, config.action_space_id),
            DeviceProcessorStep(device="cpu"),
        ],
    )


def make_lambda0_pre_post_processors_from_pretrained(
    config: Lambda0Config,
    pretrained_path: str,
    *,
    revision: str | None = None,
    dataset_stats: dict[str, Any] | None = None,
    dataset_meta: Any | None = None,
    preprocessor_overrides: dict[str, Any] | None = None,
    postprocessor_overrides: dict[str, Any] | None = None,
    preprocessor_config_filename: str = "policy_preprocessor.json",
    postprocessor_config_filename: str = "policy_postprocessor.json",
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Load portable pipelines and reject mismatched action/statistics contracts.

    Training-time terminal-padding overrides are reapplied because loading a saved
    pipeline bypasses the fresh factory. Changing an embodiment requires an explicit
    checkpoint conversion instead of silently combining incompatible statistics.
    """
    # lerobot-train supplies generic normalization overrides for every policy.
    # They do not apply to Lambda0's saved affine release statistics.
    preprocessor_overrides = dict(preprocessor_overrides or {})
    postprocessor_overrides = dict(postprocessor_overrides or {})
    preprocessor_overrides.pop("normalizer_processor", None)
    postprocessor_overrides.pop("unnormalizer_processor", None)
    pre, post = load_pretrained_policy_processors(
        pretrained_path,
        revision=revision,
        preprocessor_overrides=preprocessor_overrides,
        postprocessor_overrides=postprocessor_overrides,
        preprocessor_config_filename=preprocessor_config_filename,
        postprocessor_config_filename=postprocessor_config_filename,
    )
    input_step = pre.get_step(Lambda0InputStep)
    output_step = post.get_step(Lambda0OutputStep)
    if input_step is None or output_step is None:
        raise ValueError("Checkpoint is missing Lambda0 processor steps; convert it again.")
    if (input_step.action_space_id, input_step.embodiment_id) != (
        config.action_space_id,
        config.embodiment_id,
    ):
        raise ValueError("Policy and saved processors disagree on action-space/embodiment IDs.")
    if output_step.action_space_id != config.action_space_id or (
        input_step.normalization != config.normalization or output_step.normalization != config.normalization
    ):
        raise ValueError("Policy and saved processors disagree on normalization statistics.")
    if tuple(input_step.camera_keys) != tuple(config.camera_keys or config.image_features):
        raise ValueError("Policy and saved processors disagree on camera order.")
    input_step.supervise_terminal_padding = config.supervise_terminal_padding
    return pre, post
