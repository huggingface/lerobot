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

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from lerobot.configs import (
    FeatureType,
    NormalizationMode,
    PolicyFeature,
    PreTrainedConfig,
)
from lerobot.configs.sampling import FrameSampler, TrainingSampler
from lerobot.configs.types import Deltas
from lerobot.optim import AdamWConfig
from lerobot.utils.constants import ACTION, OBS_PREFIX, OBS_STATE, PREDICTION_PREFIX

WAN22_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B"
WAN22_DIFFUSERS_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
FASTWAM_BASE_MODEL_ID = "lerobot/fastwam_base"
WAN_T5_TOKENIZER_ID = "google/umt5-xxl"


_FASTWAM_VIDEO_BASE_COMPAT_KEYS = (
    "patch_size",
    "in_dim",
    "hidden_dim",
    "ffn_dim",
    "freq_dim",
    "text_dim",
    "out_dim",
    "num_heads",
    "attn_head_dim",
    "num_layers",
)

_FASTWAM_ACTION_BASE_COMPAT_KEYS = (
    "hidden_dim",
    "ffn_dim",
    "num_heads",
    "attn_head_dim",
    "num_layers",
    "text_dim",
    "freq_dim",
)


def default_video_dit_config(action_dim: int) -> dict[str, Any]:
    return {
        "patch_size": [1, 2, 2],
        "in_dim": 48,
        "hidden_dim": 3072,
        "ffn_dim": 14336,
        "freq_dim": 256,
        "text_dim": 4096,
        "out_dim": 48,
        "num_heads": 24,
        "attn_head_dim": 128,
        "num_layers": 30,
        "eps": 1.0e-6,
        "seperated_timestep": True,
        "use_gradient_checkpointing": False,
        "video_attention_mask_mode": "first_frame_causal",
        "action_conditioned": False,
        "action_dim": action_dim,
        "action_group_causal_mask_mode": "group_diagonal",
        "fp32_attention": True,
    }


def default_action_dit_config(action_dim: int) -> dict[str, Any]:
    return {
        "action_dim": action_dim,
        "hidden_dim": 1024,
        "ffn_dim": 4096,
        "num_heads": 24,
        "attn_head_dim": 128,
        "num_layers": 30,
        "text_dim": 4096,
        "freq_dim": 256,
        "eps": 1.0e-6,
        "use_gradient_checkpointing": False,
        "fp32_attention": True,
    }


def _coerce_enum(enum_cls: type, value: Any) -> Any:
    if isinstance(value, enum_cls):
        return value
    try:
        return enum_cls(value)
    except (TypeError, ValueError) as exc:
        member = getattr(enum_cls, str(value), None)
        if member is None:
            raise ValueError(f"Cannot coerce {value!r} into {enum_cls.__name__}.") from exc
        return member


def _coerce_policy_features(features: dict[str, Any] | None) -> dict[str, PolicyFeature] | None:
    if features is None:
        return None
    coerced = {}
    for name, feature in features.items():
        if isinstance(feature, PolicyFeature):
            coerced[name] = feature
            continue
        coerced[name] = PolicyFeature(
            type=_coerce_enum(FeatureType, feature["type"]),
            shape=tuple(feature["shape"]),
        )
    return coerced


def _is_local_model_id(value: str) -> bool:
    path = Path(value).expanduser()
    return path.is_absolute() or value.startswith(("./", "../", "~")) or path.exists()


def _validate_wan_model_id(value: str, field_name: str) -> str:
    if value == WAN22_MODEL_ID or _is_local_model_id(value):
        return value
    raise ValueError(f"`{field_name}` must be `{WAN22_MODEL_ID}` or an explicit local path, got `{value}`.")


def is_fastwam_base_compatible_config(config: FastWAMConfig) -> bool:
    """Return whether `fastwam_base` partial weights can initialize this config."""

    video_dit_config = config.video_dit_config
    action_dit_config = config.action_dit_config
    if video_dit_config is None or action_dit_config is None:
        # FastWAMConfig.__post_init__ always fills both; None here is a programming error.
        raise ValueError("`FastWAMConfig.video_dit_config` and `action_dit_config` must be resolved.")
    default_video_config = default_video_dit_config(config.action_dim)
    default_action_config = default_action_dit_config(config.action_dim)
    return all(
        video_dit_config.get(key) == default_video_config.get(key) for key in _FASTWAM_VIDEO_BASE_COMPAT_KEYS
    ) and all(
        action_dit_config.get(key) == default_action_config.get(key)
        for key in _FASTWAM_ACTION_BASE_COMPAT_KEYS
    )


@PreTrainedConfig.register_subclass("fastwam")
@dataclass
class FastWAMConfig(PreTrainedConfig):
    """Configuration for the FastWAM LeRobot policy.

    Args:
        action_dim (int): Number of scalar action channels per timestep.
        proprio_dim (int | None): Number of proprioception channels used as an
            extra text-context token. `None` disables proprio conditioning.
        action_horizon (int): Number of actions predicted by one policy call.
        num_video_frames (int): Raw video sampling window (in dataset frames). The
            model actually operates on `model_video_frames` frames after subsampling
            by `action_video_freq_ratio`.
        action_video_freq_ratio (int): Actions are sampled at this multiple of the
            video frame rate. Video frames are taken every `action_video_freq_ratio`-th
            raw frame, so the model sees `(num_video_frames - 1) // ratio + 1` frames
            spanning the same time window as `action_horizon` actions (ratio actions
            per video frame).
        image_size (tuple[int, int]): Concatenated image size as `(height, width)`.
        context_len (int): Maximum text embedding token length.
        video_dit_config (dict[str, Any] | None): Wan video expert config.
        action_dit_config (dict[str, Any] | None): Action expert config.
        use_gradient_checkpointing (bool): Enable activation checkpointing in both DiT
            experts (trades compute for memory; propagated into the DiT configs).
        compile_action_infer (bool): Compile the cached action-denoising path with
            ``torch.compile`` in reduce-overhead mode. The first inference call incurs
            compilation warm-up; subsequent calls with the same shapes reuse the graph.
        freeze_video_expert (bool): Freeze the ~5B Wan video expert
            (`model.video_expert`) so only the action expert + proprio encoder train.
            Cuts the AdamW optimizer footprint substantially; the video expert keeps its
            pretrained weights. (If enabled, also set `loss.lambda_video=0` to skip the
            now-gradient-free video loss compute.)
        action_expert_layers (int | None): Depth of the action expert. `None` keeps
            `action_dit_config["num_layers"]` (default 30, the Fast-WAM behavior). A
            value smaller than the video backbone depth requires `lite_kv_fusion`:
            the paper's Faster-WAM (arXiv 2608.02365) uses 1 (a 28.6M single-layer
            action expert).
        lite_kv_fusion (bool): Dock of Transformers Lite KV-Fusion (paper Eq. 1). Each
            action layer learns, per attention head, a softmax mixture over the native
            K/V cached across ALL video layers (fused after the backbone's QK-Norm and
            RoPE, the paper's adopted N+R->F variant). Adds `num_heads * L_v * L_a`
            parameters (720 for the paper's 24 heads, 30 video layers, 1 action layer).
        retracted_1d_rope (bool): Retracted 1D-RoPE (paper Eq. 3): de-rotate the fused
            video keys with the backbone's native 3D rotary transform and re-encode them
            on the action queries' 1D temporal axis at the video token's temporal
            position (identity for the observed frame at t=0). Requires
            `lite_kv_fusion`. The video backbone keeps its native 3D RoPE.
        world_model_only_conditioning (bool): Paper Sec. 2.2. The action expert is built
            without text cross-attention modules and receives no text/proprioceptive
            context; language and proprioception condition only the video backbone, and
            the action expert reads all conditioning through the fused video keys.
        return_predicted_video (bool): Also return predicted camera frames from
            `predict_action_chunk` (for `--display_data`). Adds a video denoising pass per chunk.
    """

    n_obs_steps: int = 1
    action_dim: int = 7
    proprio_dim: int | None = 8
    action_horizon: int = 32
    n_action_steps: int = 32
    num_video_frames: int = 33
    action_video_freq_ratio: int = 4
    image_size: tuple[int, int] = (224, 448)
    context_len: int = 128

    # Relative actions: subtract the current state from the action during preprocessing and add it
    # back at postprocessing, so the model predicts offsets instead of absolute poses. Needs
    # `proprio_dim` (OBS_STATE) to be set.
    use_relative_actions: bool = False
    # Joint names kept absolute (never converted). Empty list = every dim goes relative.
    relative_exclude_joints: list[str] = field(default_factory=lambda: ["gripper"])
    # Filled in at runtime from dataset metadata by `make_policy`; used to build the exclude mask.
    action_feature_names: list[str] | None = None
    model_id: str = WAN22_MODEL_ID
    tokenizer_model_id: str = WAN_T5_TOKENIZER_ID
    text_encoder_model_id: str = WAN22_DIFFUSERS_MODEL_ID
    base_model_id: str | None = FASTWAM_BASE_MODEL_ID
    tokenizer_max_len: int = 128
    load_text_encoder: bool = True
    # Device for the frozen ~11GB UMT5-XXL text encoder. `None` keeps it on the main policy
    # `device` (default). Set to e.g. "cpu" to keep it off the GPU and save VRAM; prompts are then
    # encoded there and the embeddings moved to the policy device. Trades GPU memory for slower
    # (CPU) text encoding — which the per-episode cache below makes a one-off cost per episode.
    text_encoder_device: str | None = None
    mot_checkpoint_mixed_attn: bool = False
    # Faster-WAM (arXiv 2608.02365) design choices. All default off/None, which preserves
    # the Fast-WAM behavior, module tree and checkpoint layout exactly.
    action_expert_layers: int | None = None
    lite_kv_fusion: bool = False
    retracted_1d_rope: bool = False
    world_model_only_conditioning: bool = False
    return_predicted_video: bool = False
    dtype: torch.dtype | None = torch.bfloat16

    # Deprecated and ignored: superseded by `dtype`. Declared only so configs written before the
    # rename still parse — draccus rejects config.json keys the dataclass no longer declares.
    torch_dtype: str | None = None
    prompt_template: str = (
        "A video recorded from a robot's point of view executing the following instruction: {task}"
    )
    num_inference_steps: int = 10
    inference_seed: int | None = 42
    rand_device: str = "cpu"
    text_cfg_scale: float = 1.0
    negative_prompt: str = ""
    sigma_shift: float | None = None
    tiled: bool = False
    fp32_attention: bool = True
    compile_action_infer: bool = False
    use_gradient_checkpointing: bool = False
    freeze_video_expert: bool = False
    toggle_action_dimensions: list[int] = field(default_factory=list)
    video_scheduler: dict[str, float | int] = field(
        default_factory=lambda: {"train_shift": 5.0, "infer_shift": 5.0, "num_train_timesteps": 1000}
    )
    action_scheduler: dict[str, float | int] = field(
        default_factory=lambda: {"train_shift": 5.0, "infer_shift": 5.0, "num_train_timesteps": 1000}
    )
    loss: dict[str, float] = field(default_factory=lambda: {"lambda_video": 1.0, "lambda_action": 1.0})
    video_dit_config: dict[str, Any] | None = None
    action_dit_config: dict[str, Any] | None = None
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )
    input_features: dict[str, PolicyFeature] | None = None
    output_features: dict[str, PolicyFeature] | None = None
    optimizer_lr: float = 1.0e-4
    optimizer_weight_decay: float = 1.0e-2

    def __post_init__(self) -> None:
        if self.torch_dtype is not None:
            warnings.warn(
                "`torch_dtype` is deprecated; use `--policy.dtype` instead.",
                FutureWarning,
                stacklevel=3,
            )
            self.torch_dtype = None

        super().__post_init__()
        if self.dtype not in {torch.float32, torch.float16, torch.bfloat16}:
            raise ValueError(
                f"Unsupported dtype={self.dtype!r}. Expected torch.float32, torch.float16 or torch.bfloat16."
            )
        image_height, image_width = self.image_size
        self.image_size = (image_height, image_width)
        self.model_id = _validate_wan_model_id(self.model_id, "model_id")
        self.input_features = _coerce_policy_features(self.input_features)
        self.output_features = _coerce_policy_features(self.output_features)
        self.toggle_action_dimensions = [int(dim) for dim in self.toggle_action_dimensions]
        self.video_dit_config = self.video_dit_config or default_video_dit_config(self.action_dim)
        self.action_dit_config = self.action_dit_config or default_action_dit_config(self.action_dim)
        self.video_dit_config["fp32_attention"] = bool(self.fp32_attention)
        self.action_dit_config["fp32_attention"] = bool(self.fp32_attention)
        self.video_dit_config["use_gradient_checkpointing"] = bool(self.use_gradient_checkpointing)
        self.action_dit_config["use_gradient_checkpointing"] = bool(self.use_gradient_checkpointing)
        if self.action_expert_layers is not None:
            if isinstance(self.action_expert_layers, bool) or not isinstance(self.action_expert_layers, int):
                raise ValueError("`action_expert_layers` must be a positive integer.")
            self.action_dit_config["num_layers"] = self.action_expert_layers
        # Faster-WAM world-model-only conditioning: the action expert is built without
        # text cross-attention modules and is never given a text/proprio context.
        self.action_dit_config["use_text_cross_attention"] = not self.world_model_only_conditioning
        self._validate_fasterwam_options()
        if self.use_relative_actions and self.proprio_dim is None:
            # Without a state there is no anchor: training would stay absolute and inference would fail.
            raise ValueError(
                "`use_relative_actions=true` requires `proprio_dim` to be set "
                "(and `observation.state` to be provided)."
            )
        if self.input_features is None:
            height, width = self.image_size
            self.input_features = {
                "observation.images.image": PolicyFeature(
                    type=FeatureType.VISUAL,
                    shape=(3, height, width),
                )
            }
            if self.proprio_dim is not None:
                self.input_features[OBS_STATE] = PolicyFeature(
                    type=FeatureType.STATE,
                    shape=(self.proprio_dim,),
                )
        if self.output_features is None:
            self.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(self.action_dim,))}
        self.validate_features()
        if self.pretrained_path or self.use_peft or not self.base_model_id:
            return
        if not is_fastwam_base_compatible_config(self):
            return
        self.pretrained_path = Path(self.base_model_id)
        self._auto_pretrained_path = True

    def _validate_fasterwam_options(self) -> None:
        """Validate the opt-in Faster-WAM (arXiv 2608.02365) options.

        - A shallow action expert must read the video backbone through Lite KV-Fusion
          (Dock of Transformers): without it an expert shallower than the video backbone
          could only see its index-aligned video layer.
        - Retracted 1D-RoPE operates on the fused video keys (the paper introduces it
          precisely because Lite KV-Fusion reuses the backbone's native rotated keys),
          so it requires `lite_kv_fusion`.
        """
        video_config = self.video_dit_config
        action_config = self.action_dit_config
        if video_config is None or action_config is None:
            # __post_init__ resolves both before this validation runs.
            raise ValueError("`video_dit_config` and `action_dit_config` must be resolved first.")
        video_layers = int(video_config["num_layers"])
        action_layers = action_config["num_layers"]
        if isinstance(action_layers, bool) or not isinstance(action_layers, int) or action_layers < 1:
            raise ValueError(f"Action expert depth must be a positive integer, got {action_layers!r}.")
        if action_layers > video_layers:
            raise ValueError(
                f"`action_expert_layers` ({action_layers}) cannot exceed the video backbone "
                f"depth ({video_layers})."
            )
        if action_layers != video_layers and not self.lite_kv_fusion:
            raise ValueError(
                f"`action_expert_layers={action_layers}` differs from the video backbone depth "
                f"({video_layers}); set `lite_kv_fusion=True` so the shallow expert reads all "
                "video layers through Lite KV-Fusion."
            )
        if self.retracted_1d_rope and not self.lite_kv_fusion:
            raise ValueError("`retracted_1d_rope=True` requires `lite_kv_fusion=True`.")

    def _save_pretrained(self, save_directory: Path) -> None:
        if not getattr(self, "_auto_pretrained_path", False):
            super()._save_pretrained(save_directory)
            return

        pretrained_path = self.pretrained_path
        self.pretrained_path = None
        try:
            super()._save_pretrained(save_directory)
        finally:
            self.pretrained_path = pretrained_path

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(lr=self.optimizer_lr, weight_decay=self.optimizer_weight_decay)

    def get_scheduler_preset(self) -> None:
        return None

    def set_dataset_feature_metadata(self, dataset_features: dict[str, Any]) -> None:
        """Rebuild visual input features from the dataset's real camera keys.

        FastWAM's `__post_init__` installs a synthetic single-image default
        (`observation.images.image` at full `image_size` width). For datasets
        with one or more separately-named cameras (e.g. `observation.images.top`,
        `observation.images.wrist`), this hook — invoked by `make_policy` once the
        dataset metadata is known — replaces that default with the actual camera
        keys, each declared at the policy's native per-camera resolution
        (`image_size[0]` x `image_size[1] // num_cameras`). The accompanying
        resize step in `make_fastwam_pre_post_processors` resizes raw frames to
        match, so heterogeneous source resolutions (e.g. 480x640) are supported.
        """
        image_keys = sorted(
            key
            for key, feature in dataset_features.items()
            if key.startswith("observation.images.") and feature.get("dtype") in ("video", "image")
        )
        if not image_keys:
            return
        height, total_width = self.image_size
        per_cam_width = total_width // len(image_keys)
        new_inputs: dict[str, PolicyFeature] = {
            key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, height, per_cam_width))
            for key in image_keys
        }
        if self.proprio_dim is not None and OBS_STATE in dataset_features:
            new_inputs[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(self.proprio_dim,))
        self.input_features = new_inputs
        self.validate_features()

    def validate_features(self) -> None:
        if self.action_dim <= 0:
            raise ValueError(f"`action_dim` must be positive, got {self.action_dim}.")
        if self.action_horizon <= 0:
            raise ValueError(f"`action_horizon` must be positive, got {self.action_horizon}.")
        if self.n_action_steps > self.action_horizon:
            raise ValueError("`n_action_steps` cannot exceed `action_horizon`.")
        if self.action_video_freq_ratio <= 0:
            raise ValueError(
                f"`action_video_freq_ratio` must be positive, got {self.action_video_freq_ratio}."
            )
        # Video frames are subsampled by action_video_freq_ratio; the resulting model frame
        # count must satisfy T % 4 == 1 for the VAE temporal tokenization (mirrors the
        # original FastWAM dataset asserts).
        if (self.num_video_frames - 1) % self.action_video_freq_ratio != 0:
            raise ValueError(
                f"`num_video_frames - 1` ({self.num_video_frames - 1}) must be divisible by "
                f"`action_video_freq_ratio` ({self.action_video_freq_ratio})."
            )
        if ((self.num_video_frames - 1) // self.action_video_freq_ratio) % 4 != 0:
            raise ValueError(
                f"Subsampled video transitions ({(self.num_video_frames - 1) // self.action_video_freq_ratio}) "
                "must be divisible by 4 for VAE tokenization (i.e. model_video_frames % 4 == 1)."
            )
        if self.action_horizon % ((self.num_video_frames - 1) // self.action_video_freq_ratio) != 0:
            raise ValueError(
                f"`action_horizon` ({self.action_horizon}) must be divisible by the number of "
                f"video transitions ({(self.num_video_frames - 1) // self.action_video_freq_ratio})."
            )
        if not self.image_features:
            raise ValueError("FastWAM requires at least one image feature.")
        if self.action_feature is None:
            raise ValueError("FastWAM requires `action` in output_features.")
        action_shape = tuple(self.action_feature.shape)
        if action_shape != (self.action_dim,):
            raise ValueError(
                f"FastWAM action feature shape must be ({self.action_dim},), got {action_shape}."
            )
        if self.proprio_dim is not None:
            state_feature = self.robot_state_feature
            if state_feature is None:
                raise ValueError("FastWAM requires `observation.state` when `proprio_dim` is set.")
            state_shape = tuple(state_feature.shape)
            if state_shape != (self.proprio_dim,):
                raise ValueError(
                    f"FastWAM state feature shape must be ({self.proprio_dim},), got {state_shape}."
                )
        height, width = self.image_size
        image_width_sum = 0
        for name, feature in self.image_features.items():
            shape = tuple(feature.shape)
            if len(shape) != 3 or shape[0] != 3:
                raise ValueError(f"FastWAM image feature `{name}` must have shape (3, H, W), got {shape}.")
            if shape[1] != height:
                raise ValueError(f"FastWAM image feature `{name}` height must be {height}, got {shape[1]}.")
            image_width_sum += shape[2]
        if image_width_sum != width:
            raise ValueError(f"FastWAM image feature widths must sum to {width}, got {image_width_sum}.")

    @property
    def chunk_size(self) -> int:
        """Alias read by RA-BC sample weighting: the full supervised horizon, not `n_action_steps`."""
        return self.action_horizon

    @property
    def model_video_frames(self) -> int:
        """Number of video frames the model actually operates on, after subsampling the
        raw `num_video_frames` window by `action_video_freq_ratio` (e.g. 33 -> 9)."""
        return (self.num_video_frames - 1) // self.action_video_freq_ratio + 1

    @property
    def prediction_features(self) -> dict[str, PolicyFeature]:
        """The predicted frames per camera with ``return_predicted_video``, a slice of the canvas."""
        if not self.return_predicted_video or not self.image_features:
            return {}
        height, width = self.image_size
        cameras = sorted(self.image_features)
        shape = (3, int(height), int(width) // len(cameras))
        return {
            PREDICTION_PREFIX + camera.removeprefix(OBS_PREFIX): PolicyFeature(
                type=FeatureType.VISUAL, shape=shape
            )
            for camera in cameras
        }

    @property
    def training_sampler(self) -> TrainingSampler:
        # The current frame, then future video targets every ``action_video_freq_ratio`` actions.
        video = range(0, self.num_video_frames, self.action_video_freq_ratio)
        observation = dict.fromkeys((FeatureType.VISUAL, FeatureType.STATE, FeatureType.ENV), video)
        return FrameSampler(Deltas(observation=observation, action=range(self.action_horizon)))

    @property
    def inference_deltas(self) -> Deltas:
        return Deltas()
