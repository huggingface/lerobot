#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

# Camera names (head, left wrist, right wrist) of each supported embodiment's datasets.
EMBODIMENT_CAMERAS = {
    "gripper": ("top_head", "hand_left", "hand_right"),
    "wuji": ("top_head", "hand_left", "hand_right"),
    "robotwin": ("cam_high", "cam_left_wrist", "cam_right_wrist"),
}

# 52-d head-frame canvas: per arm, end-effector xyz + rotation vector, then effector joints.
CANVAS_DIM = 52
ARM_DIM = CANVAS_DIM // 2
POSE_DIM = 6


def effector_dim(embodiment: str) -> int:
    """Effector joints per arm: 1 for the grippers, 20 for the Wuji hand."""
    return 20 if embodiment == "wuji" else 1


def action_mask(embodiment: str) -> tuple[bool, ...]:
    """Supervised canvas slots: the pose plus the effector joints of each arm."""
    valid = POSE_DIM + effector_dim(embodiment)
    return tuple(index % ARM_DIM < valid for index in range(CANVAS_DIM))


@PreTrainedConfig.register_subclass("egocraft")
@dataclass
class EgoCraftConfig(PreTrainedConfig):
    """EgoCraft: Qwen3.5-VL with a layerwise flow-matching action expert.

    State and actions are packed onto a 52-d head-frame end-effector canvas by the
    preprocessor and quantile-normalized there with ``norm_stats_path``. The future head
    frame ``chunk_size`` steps ahead is the goal image of a frozen DINOv3 encoder.

    Args:
        qwen_model_name: Hub id or local path of the Qwen3.5-VL backbone.
        dino_model_name: Hub id or local path of the frozen DINOv3 goal encoder.
        embodiment: ``gripper`` (G2, 1-DoF grippers), ``wuji`` (G2, 20-DoF Wuji hands) or
            ``robotwin`` (Aloha, recorded head-frame end-effector).
        norm_stats_path: ``norm_stats.json`` (or its directory) with q01/q99 of the 52-d state
            and actions. Saved into the processor, so only needed to start a training run.
        init_checkpoint: Optional safetensors file (or directory) with EgoCraft weights to start
            fine-tuning from. Use ``--policy.path`` for LeRobot checkpoints instead.
    """

    qwen_model_name: str = "Qwen/Qwen3.5-4B"
    dino_model_name: str = "facebook/dinov3-vits16-pretrain-lvd1689m"
    embodiment: str = "gripper"
    norm_stats_path: str = ""
    init_checkpoint: str = ""

    n_obs_steps: int = 1
    chunk_size: int = 30
    n_action_steps: int = 30

    image_resolution: tuple[int, int] = (448, 448)
    # Brightness, contrast and saturation jitter of the current cameras, training only.
    color_jitter: float = 0.2
    attn_implementation: str = "sdpa"

    # Action expert.
    action_expert_dim: int = 1280
    repeated_diffusion_steps: int = 8
    num_inference_steps: int = 4
    state_dropout_prob: float = 0.5
    goal_image_size: int = 224
    goal_loss_weight: float = 1.0

    gradient_checkpointing: bool = True
    # "ffn" checkpoints the action-expert feed-forward, "blocks" whole blocks.
    checkpoint_mode: str = "ffn"

    # The canvas normalization lives in the EgoCraft processor steps.
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
        }
    )

    # The VLM trains at 0.4x and the action expert at 4x this rate.
    optimizer_lr: float = 2.5e-5
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.05
    optimizer_grad_clip_norm: float = 1.0

    scheduler_warmup_steps: int = 2_000
    scheduler_decay_steps: int = 20_000
    scheduler_decay_lr: float = 1e-6

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.embodiment not in EMBODIMENT_CAMERAS:
            raise ValueError(
                f"embodiment must be one of {sorted(EMBODIMENT_CAMERAS)}, got {self.embodiment!r}."
            )
        if not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError(f"n_action_steps must be in [1, chunk_size={self.chunk_size}].")
        if self.num_inference_steps < 1 or self.repeated_diffusion_steps < 1:
            raise ValueError("num_inference_steps and repeated_diffusion_steps must be positive.")
        if self.checkpoint_mode not in ("ffn", "blocks"):
            raise ValueError(f"checkpoint_mode must be 'ffn' or 'blocks', got {self.checkpoint_mode!r}.")
        if not 0.0 <= self.state_dropout_prob <= 1.0:
            raise ValueError(f"state_dropout_prob must be in [0, 1], got {self.state_dropout_prob}.")
        if not 0.0 <= self.color_jitter <= 1.0:
            raise ValueError(f"color_jitter must be in [0, 1], got {self.color_jitter}.")

    @property
    def cameras(self) -> tuple[str, str, str]:
        """Dataset camera names: head, left wrist, right wrist."""
        return EMBODIMENT_CAMERAS[self.embodiment]

    def set_dataset_feature_metadata(self, features: dict[str, Any]) -> None:
        """Keep the raw dataset features; the processor reads the G2 field order from them."""
        self._dataset_features = features

    def validate_features(self) -> None:
        if not self.input_features:
            return
        required = (*(f"{OBS_IMAGES}.{name}" for name in self.cameras), OBS_STATE)
        missing = [key for key in required if key not in self.input_features]
        if missing:
            raise ValueError(f"EgoCraft ({self.embodiment}) is missing dataset features: {missing}")
        if self.action_feature is None:
            raise ValueError("EgoCraft requires an action feature.")

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def image_observation_delta_indices(self) -> list[int]:
        # The current frame and the goal frame one chunk ahead. LeRobot loads both for every
        # camera; the policy keeps the future frame of the head camera only.
        return [0, self.chunk_size]

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
