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

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from lerobot.configs import ActionTokenizerConfig, NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.import_utils import _transformers_available, require_package

from .action_codec_ora import CODEC_CONFIG_NAME, codec_folder, save_ora_codec, train_ora_codec
from .conversation_ora import load_ora_tokenizer, protocol_token_ids

if TYPE_CHECKING or _transformers_available:
    from transformers import AutoConfig
else:
    AutoConfig = None


def _ora_default_recipe() -> dict[str, Any]:
    """Ora's turns in language-annotation terms, without importing the optional dataset extra.

    Upstream Ora reasons in free text when an episode opens and when its plan moves on, then acts. The opening
    prompt is the task. The reasoning target is the chain of thought (`cot`) written at the current frame, or, where
    there is none, the subtask that starts at it (`emitted_at` instead of the default `active_at`), so that a window
    reasons only where one is annotated. Datasets with neither train on the task alone.
    """
    return {
        "bindings": {"subtask": "emitted_at(t, style=subtask)"},
        "messages": [
            {"role": "user", "content": "${task}", "stream": "high_level"},
            {
                "role": "assistant",
                "content": "${cot}",
                "stream": "high_level",
                "target": True,
                "if_present": "cot",
            },
            {
                "role": "assistant",
                "content": "${subtask}",
                "stream": "high_level",
                "target": True,
                "if_present": "subtask",
                "if_absent": "cot",
            },
        ],
    }


@PreTrainedConfig.register_subclass("ora")
@dataclass
class OraConfig(PreTrainedConfig):
    """Ora: a Qwen3.5 VLM that writes robot actions as tokens of an FSQ action codec and runs a whole episode as
    one multi-turn conversation.

    vlm: Hub repository or folder holding the Qwen3.5 config and tokenizer (and the weights a policy built from
    scratch starts from). vlm_config and token_ids: the VLM's architecture and the ids of the tokens the turn
    protocol uses, read from `vlm` when the policy is first built and kept in its checkpoints. action_codec: Hub repository or folder of an FSQ codec trained with
    `lerobot-train-tokenizer --tokenizer.type=ora_fsq`; set it to swap the codec of a checkpoint (new embodiment).
    action_codec_config: the codec's architecture, kept in checkpoints.

    Each policy step sends the current observation (cameras, binned state) as a user turn. The model answers with
    a reasoning turn (`<think>`) or with `tokens_per_chunk` action tokens, or ends the episode. An acted step leaves
    the attention of the full-attention layers before the next step; reasoning turns and the observations that
    triggered them stay. Training samples `n_history_steps` such steps, `chunk_size` frames apart.
    """

    vlm: str = "Qwen/Qwen3.5-9B"
    vlm_revision: str | None = None
    vlm_config: dict[str, Any] | None = None
    token_ids: dict[str, int] | None = None
    action_codec: str | None = None
    action_codec_revision: str | None = None
    action_codec_config: dict[str, Any] | None = None

    # Steps: the model predicts `chunk_size` actions starting `action_start_offset` frames after the observation
    # (the released checkpoint predicts frames t+5..t+9, so that inference runs while the previous chunk plays)
    # and the robot runs all of them before the next step (`n_action_steps` equals `chunk_size`: the recurrent
    # layers learn steps `chunk_size` frames apart). Training windows hold `n_history_steps` such steps.
    chunk_size: int = 5
    n_action_steps: int = 5
    action_start_offset: int = 5
    n_history_steps: int = 4
    # Probability that a past step's action tokens are replaced by <|action_mask|> during training
    action_history_mask_prob: float = 0.1

    # Language
    # Recipe of the reasoning targets; recipe_path replaces it with a file, resolved into `recipe` once
    recipe_path: str | None = None
    recipe: dict[str, Any] | None = field(default_factory=_ora_default_recipe)
    opening_reasoning: bool = True
    max_text_tokens: int = 512
    return_reasoning: bool = False

    # Decoding
    action_temperature: float = 0.05
    action_top_k: int = 25
    adaptive_action_temperature: bool = True
    text_temperature: float = 0.0
    text_top_k: int = 10
    # CUDA only. `compile_model` replays an action turn's decoder calls as CUDA graphs; a `compile_mode` other than
    # "reduce-overhead" also compiles the one-token decoder with that torch.compile mode.
    compile_model: bool = False
    compile_mode: str = "reduce-overhead"

    # Images keep their aspect ratio and are resized to a pixel count in [image_min_pixels, image_max_pixels]
    image_min_pixels: int = 65_536
    image_max_pixels: int = 2_097_152

    # Relative actions: actions minus the step's state, except `relative_exclude_joints`. End-effector poses
    # [x, y, z, 6D rotation, gripper] starting at the `pose_action_arms` indices are composed as poses instead
    # (rotation `R_action @ R_state^T`, gripper absolute), the released checkpoint's contract with [0, 10].
    use_relative_actions: bool = False
    relative_exclude_joints: list[str] = field(default_factory=lambda: ["gripper"])
    pose_action_arms: list[int] = field(default_factory=list)
    action_feature_names: list[str] | None = None

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.QUANTILES,
            # The action codec normalizes actions with the statistics it was trained with.
            "ACTION": NormalizationMode.IDENTITY,
        }
    )

    dtype: torch.dtype | None = torch.float32
    gradient_checkpointing: bool = False
    freeze_vision_encoder: bool = False

    # Upstream does not release its training hyperparameters.
    optimizer_lr: float = 1e-5
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.0
    optimizer_grad_clip_norm: float = 1.0
    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 1e-6

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.compile_mode not in ("reduce-overhead", "default", "max-autotune"):
            raise ValueError(
                f"compile_mode must be 'reduce-overhead', 'default' or 'max-autotune', got {self.compile_mode!r}"
            )
        if self.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"dtype must be float32 or bfloat16, got {self.dtype}")
        if self.normalization_mapping.get("ACTION") != NormalizationMode.IDENTITY:
            raise ValueError(
                "Ora's action codec normalizes actions itself, so ACTION needs IDENTITY normalization"
            )
        if self.n_action_steps != self.chunk_size:
            raise ValueError(
                f"n_action_steps must be chunk_size ({self.chunk_size}): Ora's steps are a chunk apart in training"
            )
        if self.action_start_offset < 0 or self.n_history_steps < 1:
            raise ValueError("action_start_offset must be >= 0 and n_history_steps >= 1")
        if self.action_start_offset % self.chunk_size:
            raise ValueError(
                f"action_start_offset ({self.action_start_offset}) must be a multiple of chunk_size "
                f"({self.chunk_size}): a chunk is played once its observation is action_start_offset frames old."
            )
        if not 0.0 <= self.action_history_mask_prob < 1.0:
            raise ValueError("action_history_mask_prob must be in [0, 1)")
        if (
            self.action_temperature < 0
            or self.text_temperature < 0
            or self.action_top_k < 0
            or self.text_top_k < 0
        ):
            raise ValueError("Sampling temperatures and top-k must be non-negative")
        if not 0 < self.image_min_pixels <= self.image_max_pixels:
            raise ValueError("image_min_pixels must be positive and at most image_max_pixels")
        if self.pose_action_arms and not self.use_relative_actions:
            raise ValueError(
                "pose_action_arms makes actions relative poses: it needs use_relative_actions=true"
            )
        if self.recipe_path is not None:
            # Recipes live in the optional `dataset` extra, which building a config must not require.
            from lerobot.datasets import resolve_recipe_override

            path = self.recipe_path
            if not Path(path).exists():
                packaged = Path(__file__).parents[2] / "configs" / "recipes" / path
                if packaged.exists():
                    path = str(packaged)
            resolved_recipe = resolve_recipe_override(self.recipe, path)
            if resolved_recipe is None:
                raise ValueError("recipe_path must resolve to a training recipe")
            self.recipe = asdict(resolved_recipe)
            # The checkpoint keeps the resolved recipe, not a path to a file that may change.
            self.recipe_path = None

    def validate_features(self) -> None:
        if not self.image_features:
            raise ValueError("Ora needs at least one camera image.")
        if self.robot_state_feature is None:
            raise ValueError(f"Ora writes the robot state in its prompt, so it needs an '{OBS_STATE}' input.")
        if self.action_feature is None:
            raise ValueError(f"Ora needs an '{ACTION}' output feature.")
        self.assets()

    def assets(self) -> tuple[dict[str, Any], dict[str, int], dict[str, Any]]:
        """What the policy is built from: the action codec's configuration, the ids of the protocol's tokens and
        the language model's configuration. They are recorded here, so that a saved config builds offline."""
        codec = self.action_codec
        if codec is not None and (self.action_codec_config or {}).get("source") != codec:
            folder = codec_folder(codec, self.action_codec_revision)
            self.action_codec_config = {
                **json.loads((folder / CODEC_CONFIG_NAME).read_text()),
                "source": codec,
            }
        if self.action_codec_config is None:
            raise ValueError(
                "Ora needs an action codec: set --policy.action_codec to a codec trained with "
                "`lerobot-train-tokenizer --tokenizer.type=ora_fsq`."
            )
        if self.token_ids is None:
            self.token_ids = protocol_token_ids(load_ora_tokenizer(self.vlm, self.vlm_revision))
        if self.vlm_config is None:
            require_package("transformers", extra="ora")
            vlm_config = AutoConfig.from_pretrained(self.vlm, revision=self.vlm_revision)
            vlm_config.text_config.mtp_num_hidden_layers = 0  # the multi-token-prediction head is not used
            text = vlm_config.text_config
            text.vocab_size = max(text.vocab_size, self.token_ids["action_mask"] + 1)
            self.vlm_config = vlm_config.to_dict()
        return self.action_codec_config, self.token_ids, self.vlm_config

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
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
        )

    @property
    def history_offsets(self) -> list[int]:
        """Frame offsets of the training window's steps, oldest first; the last one is the current frame."""
        return [-self.chunk_size * k for k in reversed(range(self.n_history_steps))]

    @property
    def observation_delta_indices(self) -> list[int]:
        return self.history_offsets

    @property
    def chunk_lag(self) -> int:
        """Chunks predicted ahead of the one being played, as the robot runs `action_start_offset` frames behind
        the observations: the synchronous `select_action` plays the chunk predicted this many predictions ago."""
        return self.action_start_offset // self.chunk_size

    @property
    def action_delta_indices(self) -> list[int]:
        # Step k predicts frames history_offsets[k] + action_start_offset + [0, chunk_size): the window's chunks
        # are consecutive slices of one contiguous range.
        first = self.history_offsets[0] + self.action_start_offset
        return list(range(first, self.action_start_offset + self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None


@ActionTokenizerConfig.register_subclass("ora_fsq")
@dataclass
class OraFSQTokenizerConfig(ActionTokenizerConfig):
    """Ora's FSQ action codec: a transformer autoencoder that writes each chunk as `latent_positions` tokens.

    The defaults are the released codec's architecture. The codec normalizes actions itself: motion dimensions
    symmetrically around `motion_offset` ("zero" for relative actions, "center" for absolute ones), clipped to
    `clip_value` and mu-law companded; gripper dimensions (names containing one of `gripper_patterns`) map their
    1%..99% quantiles to [0, 1]. The output folder is what `--policy.action_codec` loads.
    """

    width: int = 512
    depth: int = 4
    decoder_depth: int = 4
    heads: int = 8
    latent_positions: int = 5
    fsq_levels: list[int] = field(default_factory=lambda: [8, 8, 8, 8])
    clip_value: float = 4.0
    mu_law: float = 30.0
    motion_offset: str = "zero"
    gripper_patterns: list[str] = field(default_factory=lambda: ["gripper"])
    # Upstream does not release its training settings. On omx_multicubes (137k chunks, one GB10, bf16) 5k steps
    # take ~11 min; the reconstruction keeps improving with more steps (normalized MSE 0.0105 at 3k, 0.0032 at
    # 10k of a 20k schedule), and lr 1e-3 collapses the codebook.
    steps: int = 5_000
    batch_size: int = 1024
    lr: float = 3e-4
    device: str | None = None
    seed: int = 0

    @property
    def default_normalization_mode(self) -> NormalizationMode:
        return NormalizationMode.IDENTITY

    @property
    def supported_normalization_modes(self) -> tuple[NormalizationMode, ...]:
        return (NormalizationMode.IDENTITY,)

    def train(
        self, chunks: np.ndarray, action_names: list[str], relative_names: list[str], output_dir: Path
    ) -> dict[str, Any]:
        patterns = [pattern.lower() for pattern in self.gripper_patterns]
        gripper_mask = np.array([any(p in name.lower() for p in patterns) for name in action_names])
        config = {
            "action_dim": chunks.shape[-1],
            "chunk_length": chunks.shape[1],
            "width": self.width,
            "depth": self.depth,
            "decoder_depth": self.decoder_depth,
            "heads": self.heads,
            "latent_positions": self.latent_positions,
            "fsq_groups": 1,
            "fsq_levels": list(self.fsq_levels),
            "clip_value": self.clip_value,
            "mu_law": self.mu_law,
            "motion_offset": self.motion_offset,
            "action_names": list(action_names),
            "relative_action_names": list(relative_names),
        }
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        codec, metrics = train_ora_codec(
            chunks,
            config,
            gripper_mask,
            motion_offset=self.motion_offset,
            steps=self.steps,
            batch_size=self.batch_size,
            lr=self.lr,
            device=device,
            seed=self.seed,
        )
        save_ora_codec(codec, output_dir)
        return {
            "reconstruction": metrics,
            "gripper_dims": [n for n, g in zip(action_names, gripper_mask, strict=True) if g],
        }
