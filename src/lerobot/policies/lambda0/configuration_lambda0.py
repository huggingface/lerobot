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


"""Configuration for the Lambda0 humanoid policy."""

from dataclasses import dataclass, field
from typing import Any

import torch

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig
from lerobot.utils.constants import OBS_STATE

from .action_specs import ACTION_SPACE_SPECS, action_space_specs_from_config


@PreTrainedConfig.register_subclass("lambda0")
@dataclass
class Lambda0Config(PreTrainedConfig):
    """Store the model architecture and one explicit embodiment/normalization contract.

    Existing OpenLambda weights must first be converted with ``convert_lambda0``.
    The nested model configuration preserves all action heads in released weights.
    """

    model_config: dict[str, Any] = field(default_factory=dict)
    action_space_id: int = 3
    embodiment_id: int = 7
    chunk_size: int = 50
    n_action_steps: int = 50
    num_inference_steps: int = 10
    camera_keys: tuple[str, ...] = ()
    processor_name_or_path: str = ""
    normalization: dict[str, Any] = field(default_factory=dict)
    # The custom Lambda0 processors own normalization. Generic trainer overrides
    # must remain identity so a release affine transform is never applied twice.
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
        }
    )
    # OpenLambda repeats the terminal target and supervises it. Opt out explicitly
    # when training a dataset whose padded targets must be excluded instead.
    supervise_terminal_padding: bool = True
    freeze_vlm: bool = False
    gradient_checkpointing: bool = False
    action_expert_noise_samples: int = 4
    rtc_max_delay: int = 8
    dtype: torch.dtype | None = torch.float32
    optimizer_lr: float = 5e-5
    optimizer_weight_decay: float = 1e-10
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_grad_clip_norm: float = 1.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if any(mode != NormalizationMode.IDENTITY for mode in self.normalization_mapping.values()):
            raise ValueError(
                "Lambda0 uses its serialized release statistics, not generic normalization modes."
            )
        if self.n_obs_steps != 1 or self.chunk_size != 50:
            raise ValueError("Lambda0 requires one observation and a 50-frame prediction horizon.")
        if not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError("n_action_steps must be between 1 and chunk_size.")
        if self.num_inference_steps < 1 or self.action_expert_noise_samples < 1:
            raise ValueError("Inference steps and training noise samples must be positive.")
        if not 0 <= self.rtc_max_delay < self.chunk_size:
            raise ValueError("rtc_max_delay must be in [0, chunk_size).")
        specs = action_space_specs_from_config(self.model_config.get("action_space_specs"))
        if self.action_space_id not in specs or self.action_space_id not in ACTION_SPACE_SPECS:
            raise ValueError("Unsupported action_space_id.")
        if not 0 <= self.embodiment_id < self.model_config.get("num_domains", 30):
            raise ValueError("embodiment_id must index the checkpoint's soft-prompt table.")
        if len(set(self.camera_keys)) != len(self.camera_keys):
            raise ValueError("camera_keys must be unique and ordered main-camera first.")

    def validate_features(self) -> None:
        """Reject observation/action widths that differ from the selected embodiment."""
        spec = action_space_specs_from_config(self.model_config.get("action_space_specs"))[
            self.action_space_id
        ]
        if not self.image_features:
            raise ValueError("Lambda0 requires at least one image feature.")
        if self.input_features is None or OBS_STATE not in self.input_features:
            raise ValueError("Lambda0 requires observation.state.")
        if self.input_features[OBS_STATE].shape != (spec.proprio_dim,):
            raise ValueError(f"Expected {spec.proprio_dim} state dimensions for {spec.name}.")
        if self.action_feature is None or self.action_feature.shape != (spec.action_dim,):
            raise ValueError(f"Expected {spec.action_dim} action dimensions for {spec.name}.")
        if self.camera_keys and set(self.camera_keys) != set(self.image_features):
            raise ValueError("camera_keys must enumerate all configured image features.")

    @property
    def observation_delta_indices(self) -> None:
        """Use the current observation only."""
        return None

    @property
    def action_delta_indices(self) -> list[int]:
        """Request fifty consecutive targets, including the current frame."""
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        """Do not consume rewards."""
        return None

    def get_optimizer_preset(self) -> AdamWConfig:
        """Use the released post-training AdamW parameters."""
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> None:
        """Leave scheduling to the training configuration."""
        return None
