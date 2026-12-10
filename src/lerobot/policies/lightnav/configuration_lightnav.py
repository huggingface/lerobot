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

"""Configuration for driving a mobile base from a LightNav-0 navigation server."""

from dataclasses import dataclass, field
from math import isfinite

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.optim import LRSchedulerConfig, OptimizerConfig
from lerobot.utils.constants import ACTION

BASE_ACTION_KEYS = ("x.vel", "y.vel", "theta.vel")


@PreTrainedConfig.register_subclass("lightnav")
@dataclass
class LightNavConfig(PreTrainedConfig):
    """Stream one camera to ``lightnav-serve`` and follow the waypoints it predicts.

    Linear speeds are in m/s and angular speeds in deg/s, as in the mobile control pipeline.
    """

    # WebSocket URL of a running `lightnav-serve` (started with `--task vln` for navigation).
    server_url: str = "ws://127.0.0.1:8050"
    # Observation key of the RGB camera the model sees, e.g. LeKiwi's `front`.
    camera_key: str = "observation.images.front"
    device: str | None = "cpu"
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {"VISUAL": NormalizationMode.IDENTITY, "ACTION": NormalizationMode.IDENTITY}
    )
    # Duration of one predicted waypoint row. LightNav's reference controllers use 0.1 s.
    waypoint_dt_s: float = 0.1
    # Speed caps. A faster plan is slowed down uniformly, so the robot keeps the planned path.
    max_linear_speed: float = 0.3
    max_angular_speed: float = 90.0
    # Command lateral motion. Set to false for a base that cannot strafe.
    holonomic: bool = True
    jpeg_quality: int = 90
    connect_timeout_s: float = 10.0
    response_timeout_s: float = 5.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.input_features:
            self.input_features = {self.camera_key: PolicyFeature(FeatureType.VISUAL, (3, 480, 640))}
        if not self.output_features:
            self.output_features = {ACTION: PolicyFeature(FeatureType.ACTION, (3,))}
        self.validate_features()
        if not self.server_url.startswith(("ws://", "wss://")):
            raise ValueError(f"LightNav server_url must start with ws:// or wss://, got {self.server_url!r}")
        for name in (
            "waypoint_dt_s",
            "max_linear_speed",
            "max_angular_speed",
            "connect_timeout_s",
            "response_timeout_s",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"LightNav {name} must be finite and positive, got {value}")
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError(f"LightNav jpeg_quality must be in [1, 100], got {self.jpeg_quality}")

    @property
    def action_feature_names(self) -> list[str]:
        return list(BASE_ACTION_KEYS)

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
        raise NotImplementedError("LightNav is inference-only; its weights live on lightnav-serve.")

    def get_scheduler_preset(self) -> LRSchedulerConfig | None:
        return None

    def validate_features(self) -> None:
        if self.n_obs_steps != 1:
            raise ValueError("LightNav receives one frame at a time; the server maintains visual history.")
        if self.camera_key not in self.image_features:
            raise ValueError(f"LightNav requires a VISUAL input feature named {self.camera_key!r}.")
        if self.action_feature != PolicyFeature(FeatureType.ACTION, (3,)):
            raise ValueError("LightNav outputs exactly x.vel, y.vel, theta.vel.")
