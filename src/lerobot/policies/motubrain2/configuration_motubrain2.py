import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.optim.optimizers import AdamWConfig
from lerobot.policies.rtc.configuration_rtc import RTCConfig


def architecture_type(value: str) -> str:
    """Normalize the architecture tags used by released LeRobot and native training checkpoints."""
    kind = value.rsplit(".", 1)[-1]
    if kind in {
        "motubrain",
        "MotubrainModel",
        "MotuBrainTransformer",
        "Motubrain2Model",
        "Motubrain2Transformer",
    }:
        return "motubrain2"
    return kind


@PreTrainedConfig.register_subclass("motubrain2")
@dataclass
class Motubrain2Config(PreTrainedConfig):
    """Model architecture, controller layout and visual sampling in control ticks."""

    architecture: dict[str, Any] = field(default_factory=dict)
    chunk_size: int = 24
    n_action_steps: int | None = None
    camera_keys: dict[str, str] = field(default_factory=dict)
    image_size: tuple[int, int] = (400, 400)
    # Per-camera pixel budgets for ordinary RGB inference (e.g. S1 head 120000, wrists 30000).
    inference_camera_areas: dict[str, int] = field(default_factory=dict)
    image_interpolation: str = "bicubic"
    video_action_freq: int = 2
    memory_frames: int = 4
    memory_stride: int = 3
    # Episode-frame interval in control ticks, matching RawPolicy's sparse_history.frame_stride.
    memory_frame_stride: int | None = None
    reference_inference: bool = False
    # Optional inference-only controller spec (including its statistics) under assets/controller.
    controller_profile: str | None = None
    rtc_anchor_feature: str | None = None
    geometry_layer_map: dict[int, int] = field(default_factory=dict)
    geometry_image_size: tuple[int, int] = (392, 392)
    sampler: str = "euler"
    inference_steps: int = 30
    video_steps: int | None = None
    video_shift: float = 6.0
    action_shift: float = 1.0
    cfg_scale: float | None = None
    mxfp8: bool = False
    encoder_offload: bool = False
    dit_cache_enabled: bool | None = None
    dit_cache_threshold: float | None = None
    dit_cache_threshold_2: float | None = None
    dit_cache_skip_steps: int = 4
    dit_cache_skip_steps_2: int = 2
    dit_cache_damping: float = 0.25
    seed: int | None = None
    increment_seed: bool = False
    reference_rtc: bool = False
    rtc_config: RTCConfig | None = None
    rtc_training_max_delay: int = 0
    # Index i is the DiT channel corresponding to controller channel i.
    action_indices: list[int] = field(default_factory=list)
    action_center: list[float] = field(default_factory=list)
    action_scale: list[float] = field(default_factory=list)
    action_mask_feature: str | None = None
    rf_mu: float = 1.791759469228055
    rf_sigma: float = 1.0
    action_rf_mu: float | None = 0.0
    video_loss_weight: float = 2.0
    action_loss_weight: float = 1.0
    lpips_weight: float = 0.0
    vggt_weight: float = 0.0
    dino_patch_weight: float = 0.0
    perceptual_frame_ratio: float = 0.25
    vggt_weights: str | None = None
    cond_noise_prob: float = 0.0
    cond_noise_range: tuple[float, float] = (0.0, 0.0)
    optimizer_lr: float = 1e-5
    # Local initialization path, including packages created by the original LIBERO exporter.
    native_bundle: str | None = None
    extrinsic_feature: str | None = None
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: dict.fromkeys(("VISUAL", "STATE", "ACTION"), NormalizationMode.IDENTITY)
    )

    def __post_init__(self):
        super().__post_init__()
        self._asset_dir: Path | None = None
        if self.native_bundle and not self.architecture:
            # Resolve a legacy local initialization flag before the dataset chooses its temporal windows.
            bundle = Path(self.native_bundle)
            metadata = bundle / "config.json"
            if metadata.is_file() and json.loads(metadata.read_text()).get("architecture"):
                stored = Motubrain2Config.from_pretrained(bundle)
                defaults = Motubrain2Config(device=self.device)
                for item in fields(self):
                    if item.name not in PreTrainedConfig.__dataclass_fields__ and getattr(
                        self, item.name
                    ) == getattr(defaults, item.name):
                        setattr(self, item.name, getattr(stored, item.name))
                self.input_features = self.input_features or stored.input_features
                self.output_features = self.output_features or stored.output_features
            elif (bundle / "libero_sampler.json").is_file():
                from .export import import_libero_config

                import_libero_config(self, bundle)
        tag = self.architecture.get("type")
        if isinstance(tag, str) and tag != "motubrain2" and architecture_type(tag) == "motubrain2":
            self.architecture = {**self.architecture, "type": "motubrain2"}
        if self.chunk_size is None:  # Older exported packages inferred the LIBERO horizon at load time.
            self.chunk_size = 24
        if self.chunk_size < 1 or self.video_action_freq < 1 or self.chunk_size % self.video_action_freq:
            raise ValueError("chunk_size must be a positive multiple of video_action_freq")
        if self.n_action_steps is not None and not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError("n_action_steps must be between 1 and chunk_size")
        if self.memory_stride < 1 or self.memory_frames < 0 or self.memory_frames % 4:
            raise ValueError("Wan causal Memory requires an anchor and a multiple of four history frames")
        if self.chunk_size // self.video_action_freq % 4:
            raise ValueError("Wan requires 1 + 4k video frames per action chunk")
        if self.image_interpolation not in ("bicubic", "bilinear"):
            raise ValueError("image_interpolation must be bicubic or bilinear")
        if self.sampler not in ("euler", "cm4") or self.inference_steps < 1:
            raise ValueError("Select euler or cm4 and a positive number of inference steps")
        if self.sampler == "cm4" and self.inference_steps != 4:
            raise ValueError("CM4 requires four inference steps")
        if self.n_obs_steps != 1 or not 0 <= self.rtc_training_max_delay < self.chunk_size:
            raise ValueError("Use n_obs_steps=1 and an RTC training delay smaller than the action chunk")
        if any(not math.isfinite(w) or w < 0 for w in self.perceptual_weights.values()):
            raise ValueError("Perceptual loss weights must be finite and nonnegative")
        if not 0 < self.perceptual_frame_ratio <= 1:
            raise ValueError("perceptual_frame_ratio must lie in (0, 1]")
        if (self.vggt_weight or self.dino_patch_weight) and not self.vggt_weights:
            raise ValueError("Set vggt_weights to a local VGGT checkpoint for VGGT or DINO patch loss")
        if self.memory_frame_stride is not None and self.memory_frame_stride < 1:
            raise ValueError("memory_frame_stride must be a positive interval in control ticks")
        if self.controller_profile and (
            Path(self.controller_profile).name != self.controller_profile
            or not self.controller_profile.endswith(".json")
        ):
            raise ValueError("controller_profile must name a JSON file under assets/controller")
        if self.controller_profile and (
            self.action_mask_feature or self.action_indices or self.action_center or self.action_scale
        ):
            raise ValueError("The controller profile owns the action mask and normalization")
        if self.extrinsic_feature is not None and not self.controller_profile:
            raise ValueError("Convert camera-frame poses to the model action frame before using this policy")
        if self.action_mask_feature and not self.action_mask_feature.startswith("observation."):
            raise ValueError("Use an observation.* feature for the per-dimension action validity mask")
        if any(mode != NormalizationMode.IDENTITY for mode in self.normalization_mapping.values()):
            raise ValueError("Use action_center and action_scale for controller normalization")

    def validate_features(self):
        if not self.image_features or not self.action_feature or len(self.action_feature.shape) != 1:
            raise ValueError("Declare camera input features and a one-dimensional action feature")
        if self.inference_camera_areas:
            cameras = self.camera_keys or {key.rsplit(".", 1)[-1]: key for key in self.image_features}
            if self.inference_camera_areas.keys() != cameras.keys() or any(
                type(area) is not int or area < 1 for area in self.inference_camera_areas.values()
            ):
                raise ValueError("inference_camera_areas must give a positive pixel budget for every camera")
        if self.camera_keys and (
            len(set(self.camera_keys.values())) != len(self.camera_keys)
            or set(self.camera_keys.values()) - self.image_features.keys()
        ):
            raise ValueError("camera_keys must map distinct camera names to declared image features")
        conditions = self.architecture.get("action_conditions", {})
        geometry_layers = set(conditions.get("geometry", {}).get("layers", ()))
        if set(conditions) - {"geometry"} or set(self.geometry_layer_map) != geometry_layers:
            raise ValueError("geometry_layer_map must cover the DiT's configured geometry condition layers")
        if self.action_mask_feature and self.action_mask_feature not in (self.input_features or {}):
            raise ValueError("Declare action_mask_feature in input_features")

    def checkpoint_sampling_recipe(self, bundle: Path | None) -> dict[str, str | int | float]:
        """Read the checkpoint recipe before runtime overrides, including from legacy exports."""
        source: Mapping[str, Any] = vars(self)
        if bundle is not None:
            metadata = bundle / "config.json"
            saved = json.loads(metadata.read_text()) if metadata.is_file() else {}
            legacy_sampler = bundle / "libero_sampler.json"
            if saved.get("type") in ("motubrain2", "motubrain") and (
                saved.get("architecture") or not legacy_sampler.is_file()
            ):
                source = saved
            elif legacy_sampler.is_file():
                from .export import import_libero_config

                original = Motubrain2Config(device="cpu")
                import_libero_config(original, bundle)
                source = vars(original)
        return {
            "sampler": source.get("sampler", Motubrain2Config.sampler),
            "steps": source.get("inference_steps", Motubrain2Config.inference_steps),
            "video_shift": source.get("video_shift", Motubrain2Config.video_shift),
            "action_shift": source.get("action_shift", Motubrain2Config.action_shift),
        }

    def _save_pretrained(self, save_directory: Path) -> None:
        from .checkpoint import copy_assets

        if self._asset_dir is not None and (save_directory / "pytorch_model_fsdp_0").is_dir():
            copy_assets(self._asset_dir, save_directory)
        config = replace(self, pretrained_path=None, native_bundle=None, mxfp8=False)
        config.device = None  # The deployment host selects its own device.
        PreTrainedConfig._save_pretrained(config, save_directory)

    @property
    def perceptual_weights(self) -> dict[str, float]:
        weights = {"lpips": self.lpips_weight, "vggt": self.vggt_weight, "dino_patch": self.dino_patch_weight}
        return {name: weight for name, weight in weights.items() if weight}

    @property
    def observation_delta_indices(self):
        return None

    @property
    def include_episode_start_image(self) -> bool:
        return self.memory_frames > 0

    @property
    def image_observation_delta_indices(self) -> list[int]:
        stride = self.memory_frame_stride or self.memory_stride * self.video_action_freq
        return [
            *range(-self.memory_frames * stride, 0, stride),
            *range(0, self.chunk_size + 1, self.video_action_freq),
        ]

    @property
    def action_delta_indices(self):
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self):
        return None

    def get_optimizer_preset(self):
        return AdamWConfig(lr=self.optimizer_lr)

    def get_scheduler_preset(self):
        return None
