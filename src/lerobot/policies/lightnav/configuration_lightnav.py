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

"""Configuration for the local LightNav-0 model adapter."""

from dataclasses import dataclass, field

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.optim import LRSchedulerConfig, OptimizerConfig
from lerobot.utils.constants import ACTION

WAYPOINT_KEYS = ("forward_m", "lateral_m", "yaw_rad")


@PreTrainedConfig.register_subclass("lightnav")
@dataclass
class LightNavConfig(PreTrainedConfig):
    """Adapt a local navigation checkpoint, preserving its native SE(2) waypoints.

    Each waypoint is relative to the pose at the current image, with lateral left
    and yaw counter-clockwise. These are displacements, not robot velocity commands.
    """

    # Local upstream checkpoint, including eval_config.json and its action decoder.
    model_path: str = ""
    camera_key: str = "observation.images.front"
    device: str | None = "cpu"
    chunk_size: int = 10
    max_new_tokens: int = 64
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {"VISUAL": NormalizationMode.IDENTITY, "ACTION": NormalizationMode.IDENTITY}
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.input_features:
            self.input_features = {self.camera_key: PolicyFeature(FeatureType.VISUAL, (3, 480, 640))}
        if not self.output_features:
            self.output_features = {ACTION: PolicyFeature(FeatureType.ACTION, (3,))}
        self.validate_features()
        for name in ("chunk_size", "max_new_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"LightNav {name} must be a positive integer, got {value!r}.")

    @property
    def action_feature_names(self) -> list[str]:
        return list(WAYPOINT_KEYS)

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> None:
        return None

    @property
    def reward_delta_indices(self) -> None:
        return None

    def get_optimizer_preset(self) -> OptimizerConfig:
        raise NotImplementedError("The LightNav adapter supports inference only.")

    def get_scheduler_preset(self) -> LRSchedulerConfig | None:
        return None

    def validate_features(self) -> None:
        if self.n_obs_steps != 1:
            raise ValueError("LightNav receives one frame per call and maintains its own episode history.")
        if set(self.input_features or {}) != {self.camera_key} or self.camera_key not in self.image_features:
            raise ValueError(f"LightNav requires exactly one VISUAL input feature: {self.camera_key!r}.")
        shape = self.image_features[self.camera_key].shape
        if len(shape) != 3 or shape[0] != 3 or any(size <= 0 for size in shape):
            raise ValueError("LightNav camera features must have shape (3, H, W) with positive dimensions.")
        if set(self.output_features or {}) != {ACTION} or self.action_feature != PolicyFeature(
            FeatureType.ACTION, (3,)
        ):
            raise ValueError("LightNav outputs forward_m, lateral_m, yaw_rad waypoints.")
