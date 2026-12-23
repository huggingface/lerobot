# Copyright 2026 Kyutai and The HuggingFace Inc. team. All rights reserved.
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

"""Configuration class and constants for the REKI policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import PraxisAdamWConfig, WarmupStableDecaySchedulerConfig

DEFAULT_VLM_MODEL_ID = "Qwen/Qwen3.5-2B"

DEFAULT_STATE_MLP_EMBODIMENTS: dict[str, int] = {
    "g2a": 24,
    "franka": 8,
    "ur5e": 7,
    "single_arm_ee_euler": 8,
    "single_arm_ee_quat": 8,
    "bimanual_joint": 16,
    "bimanual_dexterous": 26,
    "agilex": 14,
    "r1lite": 17,
    "aloha": 14,
    "yam": 14,
    "gr1": 29,
    "airbot_mmk2": 24,
    "unitree_g1": 28,
}

CAMERA_ROLE_TOKEN_IDS: dict[str, int] = {
    "overhead": 248080,
    "side": 248081,
    "wrist_left": 248082,
    "wrist_right": 248083,
}

CANONICAL_CAMERA_RANKING: tuple[str, ...] = (
    "camera_top",
    "camera_wrist_left",
    "camera_wrist_right",
    "camera_side_1",
    "camera_side_2",
    "camera_side_3",
    "camera_depth",
)

CANONICAL_CAMERA_ROLES: dict[str, str | None] = {
    "camera_top": "overhead",
    "camera_wrist_left": "wrist_left",
    "camera_wrist_right": "wrist_right",
    "camera_side_1": "side",
    "camera_side_2": "side",
    "camera_side_3": "side",
    "camera_depth": None,
}


@PreTrainedConfig.register_subclass("reki")
@dataclass
class RekiConfig(PreTrainedConfig):
    """Configuration for the REKI Vision-Language-Action policy.

    REKI pairs a Qwen3.5-2B vision-language backbone with a flow-matching Diffusion Transformer
    (DiT) action expert equipped with per-frame register memory (`history_k` frames spaced by
    `history_stride_s` seconds).

    Args:
        vlm_model_id (`str`, *optional*, defaults to `"Qwen/Qwen3.5-2B"`):
            Hugging Face Hub repository ID or local directory of the Qwen3.5 VLM backbone.
        vlm_revision (`str` or `None`, *optional*, defaults to `None`):
            Optional Hub revision (commit hash, tag, or branch) for `vlm_model_id`.
        vlm_config (`dict[str, Any]` or `None`, *optional*, defaults to `None`):
            Serialized Hugging Face VLM configuration dictionary embedded into saved checkpoints
            so pretrained REKI policies reload offline without querying `vlm_model_id`.
        load_vlm_weights (`bool`, *optional*, defaults to `True`):
            Whether to load pretrained `vlm_model_id` weights when constructing a fresh `RekiPolicy`.
            Set to `False` for random VLM initialization (e.g. offline unit tests). Ignored by
            `RekiPolicy.from_pretrained`, which loads all weights from the REKI checkpoint.
        n_obs_steps (`int`, *optional*, defaults to `1`):
            Number of observation steps passed per environment tick at inference time. Multi-second
            temporal memory at inference is carried inside the expert's `RegisterCache`.
        dtype (`torch.dtype` or `None`, *optional*, defaults to `torch.bfloat16`):
            Storage and compute dtype for the VLM backbone and action expert. Flow-matching
            input/output and time MLP projections always remain in `float32`.
        chunk_size (`int`, *optional*, defaults to `50`):
            Number of future action steps predicted per action chunk (typically 1.0 s of control,
            e.g. `10` at 10 Hz, `15` at 15 Hz, `20` at 20 Hz, `50` at 50 Hz).
        n_action_steps (`int` or `None`, *optional*, defaults to `None`):
            Number of predicted actions executed before re-running inference. When `history_k > 1`,
            defaults to and must equal `round(history_stride_s * fps)` so the register memory
            advances by one `history_stride_s` step per prediction; when `history_k == 1`, defaults
            to `chunk_size`.
        max_action_dim (`int`, *optional*, defaults to `32`):
            Fixed action projection width of the pretrained flow heads; shorter robot action
            vectors are zero-padded up to `max_action_dim`.
        history_k (`int`, *optional*, defaults to `3`):
            Number of strided frames in the expert's causal register-memory window (`1` disables
            past-frame register memory).
        history_stride_s (`float`, *optional*, defaults to `1.0`):
            Temporal spacing in seconds between consecutive frames in the register-memory window.
        fps (`float` or `None`, *optional*, defaults to `None`):
            Control frequency in Hz used for structured prompts and for converting
            `history_stride_s` into dataset frame strides (`round(history_stride_s * fps)`).
            Required when `history_k > 1` so dataset `delta_timestamps` and inference cadence are
            locked to `history_stride_s`; optional when `history_k == 1`.
        action_expert_hidden_size (`int`, *optional*, defaults to `768`):
            Hidden dimension of the DiT action expert.
        action_expert_intermediate_size (`int`, *optional*, defaults to `3072`):
            SwiGLU intermediate dimension of the DiT action expert.
        action_expert_num_layers (`int`, *optional*, defaults to `10`):
            Number of sequential self-attention / cross-attention / SwiGLU blocks in the expert.
        action_expert_num_heads (`int`, *optional*, defaults to `12`):
            Number of attention heads in the expert (`head_dim = hidden_size // num_heads`).
        action_expert_num_registers (`int`, *optional*, defaults to `32`):
            Number of learnable register tokens prepended to each frame's action sequence.
        use_camera_role_tokens (`bool`, *optional*, defaults to `True`):
            Whether to insert spare Qwen3.5 embedding tokens before each `<|vision_start|>`
            marker to identify camera viewpoints (`overhead`, `wrist_left`, `wrist_right`, `side`).
        state_encoding (`str`, *optional*, defaults to `"adaln"`):
            Proprioceptive conditioning mode (`"adaln"` or `"none"`).
        state_mlp_embodiments (`dict[str, int]`, *optional*):
            Mapping from embodiment bank name to state vector width for the per-embodiment
            proprioceptive MLPs.
        embodiment (`str` or `None`, *optional*, defaults to `None`):
            Active key in `state_mlp_embodiments` for the target robot. Automatically inferred or
            created from `robot_state_feature` when `None`.
        flow_draws (`int`, *optional*, defaults to `8`):
            Number of independent flow-matching `(tau, noise)` draws per VLM forward pass during
            training.
        flow_loss_dof_balanced (`bool`, *optional*, defaults to `True`):
            Whether to average the MSE flow loss per active DoF per virtual sample before
            averaging over the batch.
        num_inference_steps (`int`, *optional*, defaults to `10`):
            Number of forward-Euler denoising steps from `tau=1` (noise) to `tau=0` (clean action).
        time_sampling_beta_alpha (`float`, *optional*, defaults to `1.5`):
            Alpha concentration of the Beta distribution used to sample training flow times.
        time_sampling_beta_beta (`float`, *optional*, defaults to `1.0`):
            Beta concentration of the Beta distribution used to sample training flow times.
        time_sampling_scale (`float`, *optional*, defaults to `0.999`):
            Scale factor applied to raw Beta samples for training flow times.
        time_sampling_offset (`float`, *optional*, defaults to `0.001`):
            Minimum offset added to scaled Beta samples so `tau` stays strictly positive.
        time_embedding_min_period (`float`, *optional*, defaults to `0.004`):
            Minimum sinusoidal period for flow-time positional embeddings.
        time_embedding_max_period (`float`, *optional*, defaults to `4.0`):
            Maximum sinusoidal period for flow-time positional embeddings.
        image_size (`int`, *optional*, defaults to `448`):
            Pixel-budget side length (`max_pixels = image_size ** 2`) for Qwen3.5 smart resizing.
        prompt_verbosity (`int`, *optional*, defaults to `1`):
            Prompt format (`1` for structured multi-line metadata prompt, `0` for cleaned task
            instruction only).
        robot_type (`str`, *optional*, defaults to `"unknown"`):
            Robot embodiment label written to the `embodiment:` line when `prompt_verbosity == 1`.
        control_mode (`str`, *optional*, defaults to `""`):
            Control-space label written to `control mode:` when non-empty (e.g.
            `"delta end-effector"` or `"absolute joint"`).
        camera_map (`dict[str, str]` or `None`, *optional*, defaults to `None`):
            Optional mapping from dataset/env visual feature keys (e.g.
            `"observation.images.image"`) to canonical REKI camera names (`"camera_top"`,
            `"camera_wrist_left"`, `"camera_wrist_right"`, `"camera_side_1"`, ...).
        camera_order (`list[str]` or `None`, *optional*, defaults to `None`):
            Optional explicit ordering of visual feature keys fed to the VLM.
        state_slice (`list[int | None]` or `None`, *optional*, defaults to `None`):
            Optional index gather map applied to raw `observation.state` before normalization
            (`None` entries insert zero-padded slots).
        state_euler_blocks (`list[list[int]]` or `None`, *optional*, defaults to `None`):
            Optional `[lo, hi]` slices of `observation.state` converted from axis-angle to
            extrinsic `xyz` Euler angles before normalization.
        state_recenter_roll (`bool`, *optional*, defaults to `False`):
            Whether to shift the roll angle of each `state_euler_blocks` slice by `pi` into
            `[-pi, pi]` before normalization.
        action_euler_blocks (`list[list[int]]` or `None`, *optional*, defaults to `None`):
            Optional `[lo, hi]` slices of `action` converted from axis-angle to `xyz` Euler angles
            before normalization during training, and inverted after unnormalization at inference.
        gripper_flip_state (`list[int]` or `None`, *optional*, defaults to `None`):
            Normalized state dimensions negated so positive values correspond to an open gripper.
        gripper_flip_action (`list[int]` or `None`, *optional*, defaults to `None`):
            Normalized action dimensions negated during training and un-negated at inference.
        use_relative_actions (`bool`, *optional*, defaults to `False`):
            Whether to wrap preprocessing/postprocessing with LeRobot relative-chunk transforms.
        relative_exclude_joints (`list[str]`, *optional*, defaults to `[]`):
            Action dimension names excluded from relative-action offsetting (e.g. `["gripper"]`).
        action_feature_names (`list[str]` or `None`, *optional*, defaults to `None`):
            Action dimension names populated automatically from dataset metadata when available.
        compile (`bool`, *optional*, defaults to `False`):
            Whether to compile the action expert with `torch.compile` during CUDA inference.
        train_vision_blocks (`int`, *optional*, defaults to `4`):
            Number of trailing vision-tower blocks (plus the patch merger) kept trainable
            (`0` freezes the entire vision tower, `-1` unfreezes all vision blocks).
        train_expert_only (`bool`, *optional*, defaults to `False`):
            Whether to freeze the entire Qwen3.5 VLM and train only the action expert and heads.
        gradient_checkpointing (`bool`, *optional*, defaults to `True`):
            Whether to enable non-reentrant activation checkpointing on VLM and expert blocks.
        backbone_lr_scale (`float`, *optional*, defaults to `0.3`):
            Multiplier applied to `optimizer_lr` for VLM backbone and flow projection parameters
            (while the action expert and state MLPs train at full `optimizer_lr`).
        state_dropout_prob (`float`, *optional*, defaults to `0.2`):
            Per-frame probability of dropping proprioceptive state during training so the model
            learns the null bias of `state_adaln_proj`.
        camera_dropout_prob (`float`, *optional*, defaults to `0.2`):
            Per-camera dropout probability during training when multiple cameras are present.
        pin_overhead_camera (`bool`, *optional*, defaults to `False`):
            Whether to exempt the overhead camera from `camera_dropout_prob`.
        shuffle_cameras (`bool`, *optional*, defaults to `True`):
            Whether to randomize camera presentation order per training group.
        max_cameras (`int` or `None`, *optional*, defaults to `4`):
            Maximum number of cameras retained per sample (`None` keeps all cameras).
        embodiment_dropout_prob (`float`, *optional*, defaults to `0.15`):
            Probability of omitting the `embodiment:` line from structured training prompts.
        fps_dropout_prob (`float`, *optional*, defaults to `0.2`):
            Probability of omitting the `fps:` line from structured training prompts.
        use_speed_metadata (`bool`, *optional*, defaults to `True`):
            Whether to include `speed: <round(episode_len / speed_bin_width)>` in structured
            training prompts when episode lengths are available from dataset metadata.
        speed_bin_width (`int`, *optional*, defaults to `100`):
            Episode-length divisor (in frames) used to compute `speed:` prompt bins.
        speed_dropout_prob (`float`, *optional*, defaults to `0.2`):
            Probability of omitting the `speed:` line from structured training prompts.
        speed_bin (`int` or `None`, *optional*, defaults to `None`):
            Optional fixed `speed: <N>` prompt line inserted at inference time (`None` omits it).
        normalization_mapping (`dict[str, NormalizationMode]`, *optional*):
            Feature-type normalization mapping; defaults to `IDENTITY` for visuals and `QUANTILES`
            (`q01`/`q99` mapped to `[-1, 1]`) for state and actions.
        optimizer_lr (`float`, *optional*, defaults to `1e-4`):
            Peak learning rate for the action expert and proprioceptive state MLPs.
        optimizer_betas (`tuple[float, float]`, *optional*, defaults to `(0.9, 0.95)`):
            AdamW moment decay coefficients.
        optimizer_eps (`float`, *optional*, defaults to `1e-10`):
            AdamW epsilon (`1e-10` preserves early updates on zero-initialized AdaRMS gates).
        optimizer_weight_decay (`float`, *optional*, defaults to `1e-8`):
            Decoupled weight decay applied to linear and convolutional weights.
        optimizer_grad_clip_norm (`float`, *optional*, defaults to `1.0`):
            Maximum gradient L2 norm for clipping.
        scheduler_warmup_steps (`int`, *optional*, defaults to `1000`):
            Linear warmup steps for the Warmup-Stable-Decay (WSD) learning-rate schedule.
        scheduler_decay_steps (`int`, *optional*, defaults to `5000`):
            Cosine decay steps at the tail of the WSD learning-rate schedule.
        scheduler_decay_lr (`float`, *optional*, defaults to `2e-6`):
            Final learning rate at the end of the WSD cosine decay phase.
    """

    vlm_model_id: str = DEFAULT_VLM_MODEL_ID
    vlm_revision: str | None = None
    vlm_config: dict[str, Any] | None = None
    load_vlm_weights: bool = True

    n_obs_steps: int = 1
    dtype: torch.dtype | None = torch.bfloat16

    chunk_size: int = 50
    n_action_steps: int | None = None
    max_action_dim: int = 32

    history_k: int = 3
    history_stride_s: float = 1.0
    fps: float | None = None

    action_expert_hidden_size: int = 768
    action_expert_intermediate_size: int = 3072
    action_expert_num_layers: int = 10
    action_expert_num_heads: int = 12
    action_expert_num_registers: int = 32
    use_camera_role_tokens: bool = True

    state_encoding: str = "adaln"
    state_mlp_embodiments: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_STATE_MLP_EMBODIMENTS))
    embodiment: str | None = None

    flow_draws: int = 8
    flow_loss_dof_balanced: bool = True
    num_inference_steps: int = 10
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    time_embedding_min_period: float = 0.004
    time_embedding_max_period: float = 4.0

    image_size: int = 448
    prompt_verbosity: int = 1
    robot_type: str = "unknown"
    control_mode: str = ""
    camera_map: dict[str, str] | None = None
    camera_order: list[str] | None = None

    state_slice: list[int | None] | None = None
    state_euler_blocks: list[list[int]] | None = None
    state_recenter_roll: bool = False
    action_euler_blocks: list[list[int]] | None = None
    gripper_flip_state: list[int] | None = None
    gripper_flip_action: list[int] | None = None

    use_relative_actions: bool = False
    relative_exclude_joints: list[str] = field(default_factory=list)
    action_feature_names: list[str] | None = None
    compile: bool = False

    train_vision_blocks: int = 4
    train_expert_only: bool = False
    gradient_checkpointing: bool = True
    backbone_lr_scale: float = 0.3

    state_dropout_prob: float = 0.2
    camera_dropout_prob: float = 0.2
    pin_overhead_camera: bool = False
    shuffle_cameras: bool = True
    max_cameras: int | None = 4
    embodiment_dropout_prob: float = 0.15
    fps_dropout_prob: float = 0.2
    use_speed_metadata: bool = True
    speed_bin_width: int = 100
    speed_dropout_prob: float = 0.2
    speed_bin: int | None = None

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.QUANTILES,
            "ACTION": NormalizationMode.QUANTILES,
        }
    )

    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-10
    optimizer_weight_decay: float = 1e-8
    optimizer_grad_clip_norm: float = 1.0

    scheduler_warmup_steps: int = 1000
    scheduler_decay_steps: int = 5000
    scheduler_decay_lr: float = 2e-6

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.dtype is None:
            self.dtype = torch.bfloat16
        if self.n_obs_steps != 1:
            raise ValueError(
                f"RekiConfig requires n_obs_steps=1 (register memory uses history_k); got {self.n_obs_steps}."
            )
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}.")
        if self.max_action_dim < 1:
            raise ValueError(f"max_action_dim must be >= 1, got {self.max_action_dim}.")
        if self.history_k < 1:
            raise ValueError(f"history_k must be >= 1, got {self.history_k}.")
        if self.history_stride_s <= 0.0:
            raise ValueError(f"history_stride_s must be > 0, got {self.history_stride_s}.")
        if self.fps is not None and self.fps <= 0.0:
            raise ValueError(f"fps must be > 0, got {self.fps}.")

        if self.history_k > 1:
            if self.fps is None:
                raise ValueError(
                    f"RekiConfig with history_k={self.history_k} > 1 requires `fps` to be set "
                    "(e.g. `--policy.fps=30`) so training dataset delta_timestamps and inference "
                    "register-memory cadence match `history_stride_s`."
                )
            stride_steps = self.history_stride_steps
            if stride_steps > self.chunk_size:
                raise ValueError(
                    f"Register-memory stride ({stride_steps} steps = round(history_stride_s="
                    f"{self.history_stride_s} * fps={self.fps})) exceeds chunk_size ({self.chunk_size}). "
                    "Increase `chunk_size` or lower `history_stride_s`."
                )
            if self.n_action_steps is None:
                self.n_action_steps = stride_steps
            elif self.n_action_steps != stride_steps:
                raise ValueError(
                    f"RekiConfig with history_k={self.history_k} > 1 requires n_action_steps "
                    f"({self.n_action_steps}) == round(fps * history_stride_s) ({stride_steps}), "
                    "because register memory advances once per predicted chunk."
                )
        else:
            if self.n_action_steps is None:
                self.n_action_steps = self.chunk_size
            if not 1 <= self.n_action_steps <= self.chunk_size:
                raise ValueError(
                    f"n_action_steps ({self.n_action_steps}) must be between 1 and chunk_size ({self.chunk_size})."
                )
        if self.action_expert_num_registers < 1:
            raise ValueError(
                f"action_expert_num_registers must be >= 1, got {self.action_expert_num_registers}."
            )
        if self.action_expert_hidden_size % self.action_expert_num_heads != 0:
            raise ValueError(
                f"action_expert_hidden_size ({self.action_expert_hidden_size}) must be divisible by "
                f"action_expert_num_heads ({self.action_expert_num_heads})."
            )
        if self.state_encoding not in ("adaln", "none"):
            raise ValueError(f"state_encoding must be 'adaln' or 'none', got {self.state_encoding!r}.")
        if self.flow_draws < 1:
            raise ValueError(f"flow_draws must be >= 1, got {self.flow_draws}.")
        if self.num_inference_steps < 1:
            raise ValueError(f"num_inference_steps must be >= 1, got {self.num_inference_steps}.")
        if self.prompt_verbosity not in (0, 1):
            raise ValueError(f"prompt_verbosity must be 0 or 1, got {self.prompt_verbosity}.")
        if self.use_relative_actions and (
            self.history_k > 1
            or self.state_slice is not None
            or bool(self.state_euler_blocks)
            or bool(self.action_euler_blocks)
        ):
            raise ValueError(
                "use_relative_actions=True is not supported together with history_k > 1, "
                "state_slice, or state/action Euler rotation transforms."
            )

    @property
    def history_stride_steps(self) -> int:
        """Dataset frame spacing between consecutive register-memory frames."""
        effective_fps = self.fps if self.fps is not None else float(self.chunk_size)
        return max(1, round(self.history_stride_s * effective_fps))

    @property
    def observation_delta_indices(self) -> list[int] | None:
        """Frame offsets for K-frame register-memory training windows."""
        if self.history_k <= 1:
            return None
        stride = self.history_stride_steps
        return [-(self.history_k - 1 - i) * stride for i in range(self.history_k)]

    @property
    def action_delta_indices(self) -> list[int]:
        """Frame offsets for the K action chunks aligned with each register-memory frame."""
        if self.history_k <= 1:
            return list(range(self.chunk_size))
        obs_indices = self.observation_delta_indices or [0]
        return [obs_offset + step for obs_offset in obs_indices for step in range(self.chunk_size)]

    @property
    def reward_delta_indices(self) -> None:
        """REKI does not consume reward targets."""
        return None

    def sync_with_dataset_meta(self, dataset_meta: Any) -> None:
        """Resolve `fps` (when `history_k == 1`) and `robot_type` from `dataset_meta`, verifying stride parity."""
        if dataset_meta is None:
            return
        meta_fps = getattr(dataset_meta, "fps", None)
        if meta_fps is not None:
            ds_fps = float(meta_fps)
            if self.fps is None:
                self.fps = ds_fps
            elif self.history_k > 1 and round(self.fps) != round(ds_fps):
                raise ValueError(
                    f"RekiConfig.fps ({self.fps}) does not match dataset fps ({ds_fps}). "
                    f"Pass `--policy.fps={ds_fps}` so dataset delta_timestamps match the register-memory stride."
                )
        if self.robot_type == "unknown" and getattr(dataset_meta, "robot_type", None):
            self.robot_type = str(dataset_meta.robot_type)

    def validate_features(self) -> None:
        """Validate visual, proprioceptive, and action features on the configuration."""
        if not self.image_features:
            raise ValueError("REKI requires at least one visual input feature (`FeatureType.VISUAL`).")
        if self.action_feature is None:
            raise ValueError("REKI requires an `'action'` output feature (`FeatureType.ACTION`).")
        action_dim = self.action_feature.shape[0]
        if action_dim > self.max_action_dim:
            raise ValueError(
                f"Action feature dimension ({action_dim}) exceeds max_action_dim ({self.max_action_dim})."
            )
        if self.state_encoding == "adaln" and self.robot_state_feature is None:
            raise ValueError(
                "RekiConfig with state_encoding='adaln' requires an `'observation.state'` input feature "
                "(set `state_encoding='none'` for stateless datasets)."
            )

    def effective_state_dim(self) -> int | None:
        """Return the post-slice proprioceptive state dimension seen by the state MLP."""
        if self.state_slice is not None:
            return len(self.state_slice)
        if self.robot_state_feature is not None:
            return int(self.robot_state_feature.shape[0])
        return None

    def resolve_active_embodiment(
        self, available_banks: dict[str, int] | None = None
    ) -> tuple[str | None, dict[str, int]]:
        """Resolve the active state-MLP embodiment key and minimal bank map.

        Args:
            available_banks (`dict[str, int]` or `None`, *optional*, defaults to `None`):
                Optional mapping of state-MLP bank names and input widths discovered in a
                checkpoint's safetensors header.

        Returns:
            `tuple[str | None, dict[str, int]]`: The active embodiment name (or `None` when
            `state_encoding == "none"`) and the state-MLP dictionary to instantiate.
        """
        if self.state_encoding != "adaln":
            return None, {}

        banks = dict(available_banks) if available_banks else dict(self.state_mlp_embodiments)
        state_dim = self.effective_state_dim()
        emb = self.embodiment

        if emb is not None:
            if state_dim is not None:
                if emb in banks and banks[emb] != state_dim:
                    raise ValueError(
                        f"Configured embodiment {emb!r} expects state dim {banks[emb]}, "
                        f"but effective state dim is {state_dim}."
                    )
                return emb, {emb: state_dim}
            if emb in banks:
                return emb, {emb: banks[emb]}
            return emb, banks

        if state_dim is None:
            return None, banks

        # Match robot_type first when a pretrained bank with the exact width exists.
        if self.robot_type in banks and banks[self.robot_type] == state_dim:
            self.embodiment = self.robot_type
            return self.embodiment, {self.embodiment: state_dim}

        # Otherwise create a dedicated bank for this robot/dimension so arbitrary state layouts do
        # not collide with an unrelated pretrained coordinate convention.
        clean_robot = "".join(c if (c.isalnum() or c == "_") else "_" for c in self.robot_type).strip("_")
        prefix = clean_robot if clean_robot and clean_robot != "unknown" else "custom"
        candidate = f"{prefix}_{state_dim}d"
        if candidate in banks and banks[candidate] != state_dim:
            candidate = f"custom_{state_dim}d"
        self.embodiment = candidate
        return candidate, {candidate: state_dim}

    def get_optimizer_preset(self) -> PraxisAdamWConfig:
        """Return the stochastic-rounding AdamW preset used to fine-tune bf16 REKI weights."""
        return PraxisAdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> WarmupStableDecaySchedulerConfig:
        """Return the Warmup-Stable-Decay (WSD) learning-rate scheduler preset."""
        min_lr_ratio = self.scheduler_decay_lr / self.optimizer_lr if self.optimizer_lr > 0 else 0.0
        return WarmupStableDecaySchedulerConfig(
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
            num_stable_steps=None,
            warmup_type="linear",
            decay_type="cosine",
            min_lr_ratio=min_lr_ratio,
        )
