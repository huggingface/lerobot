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

from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, RewardModelConfig
from lerobot.utils.constants import OBS_IMAGES
from lerobot.utils.hub import split_hub_reference
from lerobot.utils.import_utils import _transformers_available, require_package

from ..scoring import SignalDescriptor

if TYPE_CHECKING or _transformers_available:
    from transformers import AutoConfig, AutoTokenizer
else:
    AutoConfig = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]


# Closed vocabulary of 9 manipulation primitives aligned with assets/subtask_vocab.json.
ROBOPROGRESS_SUBTASK_PRIMITIVES = (
    "fold",
    "manipulate",
    "pick",
    "place",
    "press",
    "pull",
    "push",
    "slide",
    "twist",
)

# Signals RoboProgress writes to dataset scores.
ROBOPROGRESS_PROGRESS_SIGNAL = "roboprogress.progress"
ROBOPROGRESS_SUCCESS_PROBABILITY_SIGNAL = "roboprogress.success_probability"
ROBOPROGRESS_SUBTASK_SIGNAL = "roboprogress.subtask"
ROBOPROGRESS_SIGNAL_DESCRIPTORS = {
    ROBOPROGRESS_PROGRESS_SIGNAL: SignalDescriptor(
        description="RoboProgress task progress for the trajectory prefix ending at this frame.",
        greater_is_better=True,
        bounds=(0.0, 1.0),
    ),
    ROBOPROGRESS_SUCCESS_PROBABILITY_SIGNAL: SignalDescriptor(
        description="RoboProgress success probability for the trajectory prefix ending at this frame.",
        greater_is_better=True,
        bounds=(0.0, 1.0),
    ),
    ROBOPROGRESS_SUBTASK_SIGNAL: SignalDescriptor(
        description=(
            "RoboProgress's most likely manipulation subtask for the trajectory prefix ending at this "
            "frame, as an index into labels."
        ),
        greater_is_better=None,
        bounds=(0.0, float(len(ROBOPROGRESS_SUBTASK_PRIMITIVES) - 1)),
        labels=ROBOPROGRESS_SUBTASK_PRIMITIVES,
    ),
}

# Special tokens RoboProgress adds to the Qwen3-VL tokenizer in this exact order.
# Changing the set or order would misalign the checkpoint's resized embedding rows.
ROBOPROGRESS_PROG_TOKEN = "<|prog_token|>"  # nosec B105
ROBOPROGRESS_OBJ_TOKEN = "<|obj|>"  # nosec B105
ROBOPROGRESS_SUBTASK_TOKEN = "<|subtask|>"  # nosec B105
ROBOPROGRESS_REGION_TOKEN = "<|region|>"  # nosec B105
ROBOPROGRESS_SPECIAL_TOKENS = (
    "<|split_token|>",
    "<|reward_token|>",
    "<|pref_token|>",
    "<|sim_token|>",
    ROBOPROGRESS_PROG_TOKEN,
    ROBOPROGRESS_OBJ_TOKEN,
    ROBOPROGRESS_SUBTASK_TOKEN,
    ROBOPROGRESS_REGION_TOKEN,
)


@RewardModelConfig.register_subclass("roboprogress")
@dataclass
class RoboProgressConfig(RewardModelConfig):
    """Configuration for the RoboProgress reward model."""

    pretrained_path: str | None = "paulpacaud/RoboProgress-Qwen3VL-4B-lerobot"
    image_key: str = OBS_IMAGES + ".top"
    task_key: str = "task"
    default_task: str | None = None

    max_frames: int | None = 8

    # Offline scoring (`lerobot-score`): frames sampled from the prefix ending at each target frame,
    # and optional stride (score every Nth frame and interpolate in between).
    num_subsampled_frames: int = 8
    stride: int = 1

    license: str | None = "apache-2.0"
    tags: list[str] | None = field(
        default_factory=lambda: ["reward-model", "vision-language", "qwen3-vl", "zero-shot"]
    )

    base_model_id: str = "Qwen/Qwen3-VL-4B-Instruct"
    torch_dtype: str = "bfloat16"
    attn_implementation: str | None = None

    # Architecture parameters matching the trained RoboProgress-Qwen3VL-4B checkpoint.
    progress_discrete_bins: int = 10
    subtask_dim: int = 384
    region_grid: int = 3
    num_regions: int = 2
    region_context_scale: float = 2.5
    region_zoom_tokens: int = 6
    coord_mlp_dim: int = 256

    # Serialised Qwen backbone config (post-resize). Populated by `__post_init__`
    # from `base_model_id` + `len(tokenizer) + 8` when not supplied, and saved into
    # `config.json` automatically by the base `_save_pretrained`.
    vlm_config: dict[str, Any] = field(default_factory=dict)

    input_features: dict[str, PolicyFeature] = field(default_factory=dict)
    output_features: dict[str, PolicyFeature] = field(default_factory=dict)
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "REWARD": NormalizationMode.IDENTITY,
        }
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.max_frames is not None and self.max_frames < 1:
            raise ValueError(f"max_frames must be >= 1, got {self.max_frames}")
        if self.num_subsampled_frames < 1:
            raise ValueError(f"num_subsampled_frames must be >= 1, got {self.num_subsampled_frames}")
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride}")
        if self.progress_discrete_bins < 2:
            raise ValueError(f"progress_discrete_bins must be >= 2, got {self.progress_discrete_bins}")
        if self.subtask_dim < 1:
            raise ValueError(f"subtask_dim must be >= 1, got {self.subtask_dim}")
        if self.region_grid < 1:
            raise ValueError(f"region_grid must be >= 1, got {self.region_grid}")
        if self.num_regions != 2:
            raise ValueError(f"num_regions must be 2 (object + context), got {self.num_regions}")
        if self.region_context_scale <= 0:
            raise ValueError(f"region_context_scale must be > 0, got {self.region_context_scale}")
        if self.region_zoom_tokens < 1:
            raise ValueError(f"region_zoom_tokens must be >= 1, got {self.region_zoom_tokens}")
        if self.coord_mlp_dim < 1:
            raise ValueError(f"coord_mlp_dim must be >= 1, got {self.coord_mlp_dim}")

        if self.image_key not in self.input_features:
            self.input_features[self.image_key] = PolicyFeature(shape=(3, 224, 224), type=FeatureType.VISUAL)
        self.output_features.setdefault("progress", PolicyFeature(shape=(1,), type=FeatureType.REWARD))
        self.output_features.setdefault("success", PolicyFeature(shape=(1,), type=FeatureType.REWARD))
        self.output_features.setdefault("object_box", PolicyFeature(shape=(4,), type=FeatureType.REWARD))
        self.output_features.setdefault("subtask", PolicyFeature(shape=(1,), type=FeatureType.REWARD))

        # Deterministically populate `vlm_config` so it is non-empty after construction.
        # For `Qwen/Qwen3-VL-4B-Instruct` this gives `len(tokenizer) + 8 = 151,669 + 8 = 151,677`.
        if not self.vlm_config:
            require_package("transformers", extra="roboprogress")
            repo_id, revision = split_hub_reference(self.base_model_id)
            vlm = AutoConfig.from_pretrained(
                repo_id, trust_remote_code=self.trust_remote_code, revision=revision, code_revision=revision
            ).to_dict()
            tokenizer = AutoTokenizer.from_pretrained(
                repo_id, trust_remote_code=self.trust_remote_code, revision=revision, code_revision=revision
            )
            text_config = vlm.get("text_config")
            if not isinstance(text_config, dict):
                raise ValueError(
                    f"Backbone config for {self.base_model_id!r} has no nested `text_config`; "
                    "RoboProgress expects a Qwen-VL-style config."
                )
            text_config["vocab_size"] = len(tokenizer) + len(ROBOPROGRESS_SPECIAL_TOKENS)
            self.vlm_config = vlm

    @property
    def region_tokens_per_frame(self) -> int:
        """Number of `<|region|>` tokens inserted per frame (`num_regions * region_grid**2`)."""
        return self.num_regions * (self.region_grid**2)

    @property
    def vlm_backbone_config(self):
        """Reconstruct the Qwen backbone config from :attr:`vlm_config`."""
        require_package("transformers", extra="roboprogress")
        config_dict = deepcopy(self.vlm_config)
        model_type = config_dict.pop("model_type", None)
        if model_type is None:
            raise ValueError("vlm_config must include `model_type` to reconstruct the backbone config")
        return AutoConfig.for_model(model_type, **config_dict)

    @property
    def observation_delta_indices(self) -> list[int] | None:
        return None

    @property
    def action_delta_indices(self) -> None:
        return None

    @property
    def reward_delta_indices(self) -> None:
        return None

    def validate_features(self) -> None:
        if self.image_key not in self.input_features:
            raise ValueError(f"RoboProgress requires image input feature {self.image_key!r}")
