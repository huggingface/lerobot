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

import logging
from collections import deque
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from lerobot.configs import FeatureType, PreTrainedConfig
from lerobot.lerobot_types import PolicyOutput
from lerobot.utils.constants import ACTION, OBS_STATE, PREDICTION
from lerobot.utils.feature_spec import FeatureSpec
from lerobot.utils.import_utils import require_package

from ..checkpoint import SafetensorsCheckpoint
from ..chunk import ChunkPolicySpec
from ..pretrained import PreTrainedPolicy
from .configuration_fastwam import FastWAMConfig
from .wan import (
    ActionDiT,
    FastWAM,
    LiteKVFusion,
    MoT,
    WanVideoDiT,
    build_wan_tokenizer,
    load_pretrained_wan_text_encoder,
    load_pretrained_wan_vae,
)


class FastWAMPolicy(PreTrainedPolicy):
    """LeRobot policy wrapper for FastWAM.

    Attention backend: FastWAM's DiT uses ``torch.nn.functional.scaled_dot_product_attention``
    (SDPA) for all attention. It does not use FlashAttention, because MoT routing requires
    arbitrary boolean ``[query, key]`` masks that the FlashAttention varlen API cannot express;
    installing ``flash-attn`` has no effect on the FastWAM path. (SDPA may still dispatch to
    PyTorch's own flash/mem-efficient/math kernel internally, unrelated to the ``flash-attn`` package.)

    Args:
        config (FastWAMConfig): FastWAM policy configuration.
        dataset_stats (dict[str, dict[str, Tensor]] | None): Optional LeRobot
            dataset statistics passed by the training/evaluation stack.
    """

    config_class = FastWAMConfig
    name = "fastwam"
    # FSDP2 wrap units: MoTLayer is the single FSDP owner of each layer's expert blocks
    # (the blocks are re-parented onto it precisely so sharding has one boundary to hook).
    _fsdp_wrap_modules = ["MoTLayer"]

    def __init__(
        self,
        config: FastWAMConfig,
        dataset_stats: dict[str, dict[str, Tensor]] | None = None,
        **kwargs: Any,
    ):
        # FastWAM's Wan2.2 backbone needs transformers (UMT5 text encoder/tokenizer) and
        # diffusers (Wan VAE), both behind the `fastwam` extra. Fail fast with an actionable
        # message in base installs rather than deep in Wan component construction.
        require_package("transformers", extra="fastwam")
        require_package("diffusers", extra="fastwam")
        # `make_policy`/`from_pretrained` forward extra kwargs (e.g. `dataset_meta`); the
        # dataset feature metadata is already applied to `config` by make_policy upstream,
        # so we accept and ignore them, matching the other LeRobot policies.
        super().__init__(config, dataset_stats)
        config.validate_features()
        self.config = config
        self.dataset_stats = dataset_stats
        self.model = self._build_core_model(config)
        if config.freeze_video_expert and getattr(self.model, "video_expert", None) is not None:
            # Freeze the ~5B Wan video expert; get_optim_params filters on requires_grad,
            # so its params drop out of the optimizer (and DDP skips them).
            self.model.video_expert.requires_grad_(False)
            # The transformer blocks are re-parented onto the MoTLayers (single FSDP owner), so
            # `video_expert.requires_grad_` no longer reaches them — freeze them via the layers.
            mot = getattr(self.model, "mot", None)
            if mot is not None and getattr(mot, "layers", None) is not None:
                for layer in mot.layers:
                    if "video" in layer.blocks:
                        layer.blocks["video"].requires_grad_(False)
        self.reset()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_name_or_path: str | Path,
        *,
        config: PreTrainedConfig | None = None,
        **kwargs: Any,
    ) -> FastWAMPolicy:
        """Load a checkpoint without silently changing its Faster-WAM architecture.

        An explicit config can change embodiment dimensions or initialize Faster-WAM
        from a default FastWAM backbone with ``strict=False``. Already converted
        checkpoints must retain their Faster-WAM options and resolved action depth.
        A weights-only checkpoint uses the explicit config without this comparison.
        """
        if config is not None:
            if not isinstance(config, FastWAMConfig):
                raise TypeError("FastWAM checkpoints require a FastWAMConfig.")
            download_options = {
                key: kwargs[key]
                for key in (
                    "force_download",
                    "resume_download",
                    "proxies",
                    "token",
                    "cache_dir",
                    "local_files_only",
                    "revision",
                )
                if key in kwargs
            }
            try:
                saved_config = FastWAMConfig.from_pretrained(pretrained_name_or_path, **download_options)
            except FileNotFoundError:
                logging.warning(
                    "FastWAM checkpoint config is unavailable; skipping architecture validation "
                    "and using the explicit config."
                )
                return super().from_pretrained(pretrained_name_or_path, config=config, **kwargs)
            options = ("lite_kv_fusion", "retracted_1d_rope", "world_model_only_conditioning")
            mismatched = [key for key in options if getattr(config, key) != getattr(saved_config, key)]
            if config.action_dit_config is None or saved_config.action_dit_config is None:
                raise ValueError("FastWAM action configs must be resolved before checkpoint loading.")
            if config.action_dit_config["num_layers"] != saved_config.action_dit_config["num_layers"]:
                mismatched.append("action_dit_config.num_layers")
            if mismatched:
                is_default_backbone = not any(getattr(saved_config, key) for key in options) and (
                    saved_config.video_dit_config is not None
                    and config.video_dit_config is not None
                    and saved_config.action_dit_config["num_layers"]
                    == saved_config.video_dit_config["num_layers"]
                    == config.video_dit_config["num_layers"]
                )
                if (
                    not is_default_backbone
                    or not any(getattr(config, key) for key in options)
                    or kwargs.get("strict", False)
                    or config.action_dit_config["num_layers"] > saved_config.action_dit_config["num_layers"]
                ):
                    raise ValueError(
                        "FastWAM checkpoint architecture conflicts with explicit config: "
                        f"{', '.join(mismatched)}. Keep the checkpoint's Faster-WAM options and action "
                        "depth, or initialize from a default FastWAM backbone with strict=False "
                        "and unchanged video depth."
                    )
                logging.warning(
                    "Initializing Faster-WAM from a default FastWAM backbone: retaining compatible "
                    "weights and leading action layers, discarding unused action/text modules, "
                    "and initializing new fusion logits to zero. Fine-tuning is required."
                )
        return super().from_pretrained(pretrained_name_or_path, config=config, **kwargs)

    @classmethod
    def _load_checkpoint(
        cls, model: FastWAMPolicy, checkpoint: SafetensorsCheckpoint, map_location: str, strict: bool
    ) -> FastWAMPolicy:
        """Shape-aware load that supports cross-embodiment fine-tuning.

        `safetensors.load_model(strict=False)` ignores missing/unexpected keys but
        still raises on a shape mismatch for a shared key. When fine-tuning from a
        checkpoint trained on a different embodiment (e.g. the LIBERO 7-DoF / 8-dim
        checkpoint adapted to a 6-DoF / 6-dim arm), the action encoder/head and
        proprio encoder legitimately differ in shape. With `strict=False` we drop
        only those shape-mismatched tensors — leaving them at their freshly
        initialized values — and load every compatible tensor. With `strict=True`
        the standard exact-match loader is used.
        """
        model_state_dict = model.state_dict()
        mismatched = [
            key
            for key, shape in checkpoint.shapes().items()
            if key in model_state_dict and tuple(model_state_dict[key].shape) != shape
        ]

        if not mismatched:
            # The core model is already on the target device; stage weights on CPU
            # to avoid holding a second full copy on the accelerator.
            return super()._load_checkpoint(model, checkpoint, "cpu", strict)
        if strict:
            raise RuntimeError(
                f"FastWAM: {len(mismatched)} checkpoint tensors have a shape mismatch under "
                f"strict=True: {mismatched}"
            )

        logging.warning(
            "FastWAM cross-embodiment load: reinitializing %d shape-mismatched tensor(s), keeping "
            "every compatible weight: %s",
            len(mismatched),
            mismatched,
        )
        state_dict = checkpoint.load_state_dict(device="cpu")
        for key in mismatched:
            state_dict.pop(key, None)
        model.load_state_dict(state_dict, strict=False)
        if map_location and map_location != "cpu":
            model.to(map_location)
        return model

    def get_optim_params(self) -> list[torch.nn.Parameter]:
        # Return the trainable tensors directly (a single param group). The optimizer
        # builder wraps these in a param group; returning a bare {"params": [...]} dict
        # instead would make `list(...)` yield the key string "params".
        params = (
            list(self.model.dit.parameters()) if hasattr(self.model, "dit") else list(self.model.parameters())
        )
        proprio_encoder = getattr(self.model, "proprio_encoder", None)
        if proprio_encoder is not None:
            params.extend(list(proprio_encoder.parameters()))
        return [p for p in params if p.requires_grad]

    def reset(self) -> None:
        self._action_queue: deque[Tensor] = deque([], maxlen=self.config.n_action_steps)
        # Per-episode text-embedding cache (mirrors LingBot-VA's `_prompt_embeds`). The task is
        # fixed for an episode, so the ~11GB UMT5 encoder runs once on the first chunk and every
        # later chunk reuses the result. Cleared here so a new episode's task is re-encoded.
        # Only the text-only context is cached; proprio is still appended fresh per chunk.
        self._cached_prompt: Any = None
        self._cached_context: Tensor | None = None
        self._cached_context_mask: Tensor | None = None
        # return_predicted_video state
        self._chunk_clip: Tensor | None = None
        self._served = 0
        self._shown_frame = -1

    def _encode_prompt_cached(self, prompt: Any) -> tuple[Tensor, Tensor]:
        """Encode `prompt` to `(context, context_mask)`, reusing the cache when the prompt is
        unchanged so UMT5 runs at most once per episode (per distinct task)."""
        if self._cached_context is None or self._cached_prompt != prompt:
            context, context_mask = self.model.encode_prompt(prompt)
            self._cached_prompt = prompt
            self._cached_context = context
            self._cached_context_mask = context_mask
        return self._cached_context, self._cached_context_mask

    def chunk_inference_spec(self) -> ChunkPolicySpec:
        """Serve the current frame and the configured action horizon.

        The video frames in `observation_delta_indices` are future training targets. Inference predicts
        the action chunk from the current frame alone.
        """
        if self.config.n_obs_steps != 1:
            raise ValueError("FastWAM chunk serving requires n_obs_steps=1.")
        return ChunkPolicySpec(
            prediction_steps=self.config.action_horizon,
            execution_steps=self.config.n_action_steps,
        )

    def validate_chunk_input_features(self, features: tuple[FeatureSpec, ...]) -> None:
        """Accept RGB cameras of any size, because the model resizes every frame itself."""
        expected = self.config.input_features or {}
        supplied = {feature.name: feature for feature in features}
        if supplied.keys() != expected.keys():
            raise ValueError("Canonical feature names must exactly match policy input_features.")
        for name, policy_feature in expected.items():
            feature = supplied[name]
            if policy_feature.type == FeatureType.VISUAL:
                if feature.kind != "rgb":
                    raise ValueError(f"FastWAM requires RGB camera inputs: {name}.")
            elif feature.kind != "tensor" or feature.shape != tuple(policy_feature.shape):
                raise ValueError(f"Tensor feature shape differs from checkpoint: {name}.")

    def _batch_to_training_sample(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Adapt a standard LeRobot batch to the FastWAM-native sample that
        `FastWAM.build_inputs` consumes (`video`, `action`, `context`/`context_mask`,
        per-frame `proprio`).

        The LeRobot training loop passes raw `observation.images.*`, a single-step
        `observation.state` `[B, D]`, `action`, and a language `task` string. We do
        only the translation `build_inputs` can't: stack the camera frames into a
        video, encode the prompt with the (frozen) text encoder (mirroring inference,
        so language-conditioned datasets need no precomputed context), and give proprio
        the per-frame axis `build_inputs` indexes. All shape/presence validation is
        left to `build_inputs`, the single authority on the contract.
        """
        sample = dict(batch)
        if "video" not in sample:
            sample["video"] = _stack_video_from_images(batch, self.config)
            if "image_is_pad" not in sample:
                image_is_pad = _image_is_pad_from_cameras(batch)
                if image_is_pad is not None:
                    sample["image_is_pad"] = image_is_pad
        if "context" not in sample or "context_mask" not in sample:
            prompt = _prompt_from_batch(batch=batch, config=self.config)
            if prompt is None:
                raise KeyError(
                    "FastWAM training requires a `task`/`prompt` to encode text context, "
                    "or precomputed `context`/`context_mask` in the batch."
                )
            sample["context"], sample["context_mask"] = self.model.encode_prompt(prompt)
        if self.config.proprio_dim is not None and "proprio" not in sample:
            state = sample.get(OBS_STATE)
            if state is not None:
                # LeRobot gives a single-step state [B, D]; build_inputs expects
                # per-frame [B, T, D] and uses frame 0, so add a T=1 axis.
                sample["proprio"] = state.unsqueeze(1) if state.ndim == 2 else state
        return sample

    def forward(self, batch: dict[str, Tensor], reduction: str = "mean") -> tuple[Tensor, dict[str, Any]]:
        """Compute FastWAM training loss for a LeRobot batch.

        Args:
            batch (dict[str, Tensor]): Batch containing FastWAM-ready keys
                (`video`, `action`, `context`, `context_mask`) or LeRobot keys
                that can be adapted (`observation.images.*`, `observation.state`,
                `action`, `action_is_pad`).
            reduction (str): "mean" returns the scalar loss (default); "none" returns per-sample
                losses of shape (B,) for sample weighting (RA-BC).

        Returns:
            tuple[Tensor, dict[str, Any]]: The loss to backprop (scalar for "mean", per-sample (B,)
            for "none"), and a dict of logging metrics (e.g. `loss_video`, `loss_action`) — the
            `(loss, output_dict)` contract the LeRobot training loop expects.
        """

        sample = self._batch_to_training_sample(batch)
        loss, metrics = self.model.training_loss(sample, reduction=reduction)
        return loss, dict(metrics or {})

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], *, noise: Tensor | None = None) -> Tensor:
        """Predict a chunk of actions from the current FastWAM observation.

        Args:
            batch (dict[str, Tensor]): Inference batch with `input_image` or
                image observation keys, plus `context/context_mask` or `prompt`.
            noise (Tensor | None): Optional starting action sample of shape
                `[B, action_horizon, action_dim]`. When None, each sample draws it with
                the seed in `batch["seed"]`, or `config.inference_seed` if the batch has none.

        Returns:
            Tensor: Action chunk with shape `[B, action_horizon, action_dim]`.
        """
        self.eval()
        per_item = self._per_item_infer_kwargs(batch, noise=noise)
        action = torch.cat(
            [_action_from_model_output(self.model.infer_action(**kwargs)) for kwargs in per_item], dim=0
        )
        return action.to(device=batch_device(batch), dtype=torch.float32)

    def _per_item_infer_kwargs(
        self, batch: dict[str, Tensor], *, noise: Tensor | None
    ) -> list[dict[str, Any]]:
        """Build the core inference kwargs, one dict per batch item (the core runs batch size 1)."""
        infer_kwargs = _batch_to_infer_kwargs(batch=batch, config=self.config)
        infer_kwargs["noise"] = noise
        # Encode the task once per episode and reuse it (LingBot-VA parity): swap the raw `prompt`
        # for the cached `context`/`context_mask` so `infer_action` skips `encode_prompt`. Skipped
        # when the caller supplies its own precomputed `context` (the two are mutually exclusive
        # downstream).
        if infer_kwargs.get("context") is None and infer_kwargs.get("prompt") is not None:
            context, context_mask = self._encode_prompt_cached(infer_kwargs["prompt"])
            infer_kwargs["prompt"] = None
            infer_kwargs["context"] = context
            infer_kwargs["context_mask"] = context_mask
        batch_size = _infer_kwargs_batch_size(infer_kwargs)
        if batch_size == 1:
            return [infer_kwargs]
        return [_slice_infer_kwargs(infer_kwargs, index=i, batch_size=batch_size) for i in range(batch_size)]

    def _predict_video(self, batch: dict[str, Tensor], actions: Tensor) -> Tensor:
        """Predict the clip `[B, model_video_frames, H, W, 3]` (uint8, CPU) that `actions` lead to."""
        per_item = self._per_item_infer_kwargs(batch, noise=None)
        return torch.stack(
            [
                self.model.infer_video(
                    **{key: kwargs[key] for key in _VIDEO_INFER_KEYS},
                    action=actions[i : i + 1],
                    num_video_frames=self.config.model_video_frames,
                )
                for i, kwargs in enumerate(per_item)
            ]
        )

    @torch.no_grad()
    def select_action(
        self, batch: dict[str, Tensor], *, noise: Tensor | None = None
    ) -> Tensor | PolicyOutput:
        self.eval()
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch, noise=noise)
            self._chunk_clip = (
                self._predict_video(batch, actions) if self.config.return_predicted_video else None
            )
            self._action_queue.extend(actions[:, : self.config.n_action_steps].transpose(0, 1))
            self._served = 0
            self._shown_frame = -1
        return self._with_predicted_frame(self._action_queue.popleft())

    def _with_predicted_frame(self, action: Tensor) -> Tensor | PolicyOutput:
        """Attach the predicted frame for `action`, only when it changes."""
        served = self._served
        self._served += 1
        if self._chunk_clip is None:
            return action
        n_frames = self._chunk_clip.shape[1]
        horizon = self.config.action_horizon
        index = min(((served + 1) * (n_frames - 1) + horizon - 1) // horizon, n_frames - 1)
        if index == self._shown_frame:
            return action
        self._shown_frame = index
        frames = self._chunk_clip[:, index].permute(0, 3, 1, 2)
        return {ACTION: action, PREDICTION: {"observation": self._split_cameras(frames)}}

    def _split_cameras(self, frames: Tensor) -> dict[str, Tensor]:
        """Inverse of the width-wise camera concat in `_stack_video_from_images` (equal widths)."""
        keys = sorted(self.config.image_features)
        width = int(self.config.image_size[1]) // len(keys)
        return dict(zip(keys, frames[..., : width * len(keys)].split(width, dim=3), strict=True))

    def _build_core_model(self, config: FastWAMConfig) -> FastWAM:
        """Build the FastWAM core for training / inference.

        Only the trainable parts (the MoT DiT and the proprio encoder) are
        materialized empty here and then filled from the policy's
        `model.safetensors` by the base `from_pretrained`. The *frozen* Wan2.2 VAE
        and UMT5 text encoder are loaded with their real weights from the
        `Wan-AI/Wan2.2-TI2V-5B-Diffusers` repo (cached in the HF cache, shared
        across checkpoints) and are intentionally excluded from `model.safetensors`
        — see `FastWAM.__init__`. The tokenizer comes from `google/umt5-xxl`.
        """
        dtype = config.dtype
        device = config.device
        if device is None:
            # PreTrainedConfig.__post_init__ always resolves a device; None here is a programming error.
            raise ValueError("`FastWAMConfig.device` is unset; cannot build the FastWAM core model.")
        video_dit_config = config.video_dit_config
        action_dit_config = config.action_dit_config
        if video_dit_config is None or action_dit_config is None:
            # FastWAMConfig.__post_init__ always fills both; None here is a programming error.
            raise ValueError("`FastWAMConfig.video_dit_config` and `action_dit_config` must be resolved.")
        video_expert = WanVideoDiT(**video_dit_config).to(device=device, dtype=dtype)
        action_expert = ActionDiT(**action_dit_config).to(device=device, dtype=dtype)
        # Faster-WAM (arXiv 2608.02365) options, all opt-in. The fusion module exists only
        # when enabled so default checkpoints keep their exact key layout.
        lite_kv_fusion = (
            LiteKVFusion(
                num_action_layers=int(action_dit_config["num_layers"]),
                num_heads=int(action_dit_config["num_heads"]),
                num_video_layers=int(video_dit_config["num_layers"]),
            ).to(device=device, dtype=dtype)
            if config.lite_kv_fusion
            else None
        )
        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=config.mot_checkpoint_mixed_attn,
            lite_kv_fusion=lite_kv_fusion,
            retracted_1d_rope=config.retracted_1d_rope,
        )
        text_encoder_device = config.text_encoder_device or device
        text_encoder = (
            load_pretrained_wan_text_encoder(
                model_id=config.text_encoder_model_id, torch_dtype=dtype, device=text_encoder_device
            )
            if config.load_text_encoder
            else None
        )
        return FastWAM(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=load_pretrained_wan_vae(torch_dtype=dtype, device=device),
            text_encoder=text_encoder,
            text_encoder_device=config.text_encoder_device,
            tokenizer=build_wan_tokenizer(
                model_id=config.tokenizer_model_id, tokenizer_max_len=config.tokenizer_max_len
            ),
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=config.proprio_dim,
            device=device,
            torch_dtype=dtype,
            video_train_shift=float(config.video_scheduler["train_shift"]),
            video_infer_shift=float(config.video_scheduler["infer_shift"]),
            video_num_train_timesteps=int(config.video_scheduler["num_train_timesteps"]),
            action_train_shift=float(config.action_scheduler["train_shift"]),
            action_infer_shift=float(config.action_scheduler["infer_shift"]),
            action_num_train_timesteps=int(config.action_scheduler["num_train_timesteps"]),
            loss_lambda_video=float(config.loss["lambda_video"]),
            loss_lambda_action=float(config.loss["lambda_action"]),
            world_model_only_conditioning=config.world_model_only_conditioning,
        )


_VIDEO_INFER_KEYS = (
    "prompt",
    "input_image",
    "proprio",
    "context",
    "context_mask",
    "num_inference_steps",
    "sigma_shift",
    "seed",
    "rand_device",
    "tiled",
)


def _scalar(value: Any) -> Any:
    """Unwrap a 0-/1-element tensor (e.g. from DataLoader collation) to a Python scalar."""
    return value.item() if isinstance(value, Tensor) else value


def _batch_to_infer_kwargs(batch: dict[str, Tensor], config: FastWAMConfig) -> dict[str, Any]:
    return {
        "prompt": _prompt_from_batch(batch=batch, config=config),
        "input_image": _input_image_from_batch(batch, config),
        "action_horizon": config.action_horizon,
        "proprio": batch.get("proprio", batch.get(OBS_STATE)),
        "context": batch.get("context"),
        "context_mask": batch.get("context_mask"),
        "negative_prompt": batch.get("negative_prompt", config.negative_prompt),
        "text_cfg_scale": float(_scalar(batch.get("text_cfg_scale", config.text_cfg_scale))),
        "num_inference_steps": int(_scalar(batch.get("num_inference_steps", config.num_inference_steps))),
        "sigma_shift": batch.get("sigma_shift", config.sigma_shift),
        "seed": batch.get("seed", config.inference_seed),
        "rand_device": batch.get("rand_device", config.rand_device),
        "tiled": bool(batch.get("tiled", config.tiled)),
        "compile_action_infer": bool(batch.get("compile_action_infer", config.compile_action_infer)),
    }


def _prompt_from_batch(batch: dict[str, Tensor], config: FastWAMConfig) -> Any:
    prompt = batch.get("prompt")
    if prompt is not None:
        return prompt

    task = batch.get("task")
    if task is None:
        return None
    if isinstance(task, str):
        return config.prompt_template.format(task=task)
    if isinstance(task, (list, tuple)):
        return [config.prompt_template.format(task=str(item)) for item in task]
    return config.prompt_template.format(task=str(task))


def _action_from_model_output(output: Any) -> Tensor:
    action = output["action"] if isinstance(output, dict) else output
    if action.ndim == 2:
        action = action.unsqueeze(0)
    return action


def _infer_kwargs_batch_size(infer_kwargs: dict[str, Any]) -> int:
    image = infer_kwargs["input_image"]
    if not isinstance(image, Tensor):
        raise TypeError(f"`input_image` must be a tensor, got {type(image).__name__}.")
    if image.ndim == 3:
        return 1
    if image.ndim == 4:
        return int(image.shape[0])
    raise ValueError(f"`input_image` must be [B,C,H,W] or [C,H,W], got {tuple(image.shape)}.")


def _slice_infer_kwargs(infer_kwargs: dict[str, Any], *, index: int, batch_size: int) -> dict[str, Any]:
    return {
        key: _slice_infer_value(value, index=index, batch_size=batch_size)
        for key, value in infer_kwargs.items()
    }


def _slice_infer_value(value: Any, *, index: int, batch_size: int) -> Any:
    if isinstance(value, Tensor) and value.ndim > 0 and value.shape[0] == batch_size:
        return value[index : index + 1]
    if isinstance(value, (list, tuple)) and len(value) == batch_size:
        return value[index]
    return value


def batch_device(batch: dict[str, Any]) -> torch.device:
    for value in batch.values():
        if isinstance(value, Tensor):
            return value.device
    return torch.device("cpu")


def _resize_frames(frames: Tensor, size: tuple[int, int]) -> Tensor:
    """Resize a frame tensor to `size` (H, W), tolerating a leading temporal/batch stack.

    `interpolate` only accepts a single leading batch dim (`[N, C, H, W]`), but FastWAM camera
    tensors arrive as `[B, C, H, W]` (live eval) or `[B, T, C, H, W]` (temporal stack), so flatten
    any leading dims into the batch, resize, then restore. A no-op when already at `size`.
    """
    if tuple(frames.shape[-2:]) == size:
        return frames
    lead = frames.shape[:-3]
    flat = frames.reshape(-1, *frames.shape[-3:])
    flat = torch.nn.functional.interpolate(
        flat, size=size, mode="bilinear", align_corners=False, antialias=True
    )
    return flat.reshape(*lead, *flat.shape[-3:])


def _stack_video_from_images(batch: dict[str, Tensor], config: FastWAMConfig) -> Tensor:
    # Exclude the `*_is_pad` companion tensors that delta-timestamp loading adds alongside
    # each camera (shape [B, T]); they share the `observation.images.` prefix but are not frames.
    image_keys = sorted(k for k in batch if k.startswith("observation.images.") and not k.endswith("_is_pad"))
    if not image_keys:
        raise KeyError("FastWAM batch must contain `video` or `observation.images.*` keys.")
    per_cam = (int(config.image_size[0]), int(config.image_size[1]) // len(image_keys))
    images = [_resize_frames(batch[key], per_cam) for key in image_keys]
    # Cameras concatenate along width (last dim) in both the single-frame and temporal case.
    image = torch.cat(images, dim=-1) if len(images) > 1 else images[0]
    if image.ndim == 4:
        # [B, C, H, W]: a single frame (e.g. the live eval observation) -> repeat across time.
        image = image.unsqueeze(2).repeat(1, 1, config.model_video_frames, 1, 1)
    elif image.ndim == 5:
        # [B, T, C, H, W]: temporal stack from delta-timestamp loading -> [B, C, T, H, W].
        image = image.permute(0, 2, 1, 3, 4)
    else:
        raise ValueError(f"Expected image batch [B,C,H,W] or temporal [B,T,C,H,W], got {tuple(image.shape)}.")
    return image


def _image_is_pad_from_cameras(batch: dict[str, Tensor]) -> Tensor | None:
    """Per-frame padding of the stacked video `[B, T]`: a frame is padding when its cameras are (past the
    end of the episode, from delta-timestamp loading). None when the batch has no camera `*_is_pad` keys
    or they are not per-frame (a single-frame batch)."""
    pad_keys = sorted(k for k in batch if k.startswith("observation.images.") and k.endswith("_is_pad"))
    pads = [batch[key] for key in pad_keys]
    if not pads or any(pad.ndim != 2 for pad in pads):
        return None
    return torch.stack([pad.bool() for pad in pads]).any(dim=0)


def _input_image_from_batch(batch: dict[str, Tensor], config: FastWAMConfig) -> Tensor:
    if "input_image" in batch:
        return _prepare_infer_image(batch["input_image"], config)
    video = batch.get("video")
    if video is None:
        video = _stack_video_from_images(batch, config)
    if video.ndim == 5:
        return _prepare_infer_image(video[:, :, 0], config)
    if video.ndim == 4:
        return _prepare_infer_image(video, config)
    raise ValueError(f"Cannot build input image from tensor with shape {tuple(video.shape)}.")


def _prepare_infer_image(image: Tensor, config: FastWAMConfig) -> Tensor:
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4:
        raise ValueError(f"Expected image tensor [B,C,H,W] or [C,H,W], got {tuple(image.shape)}.")

    # Resize to the full configured resolution (no-op when the video path already produced it, but
    # also covers a directly-supplied `input_image`). The model owns its input resolution — see
    # `_stack_video_from_images` — so we resize rather than assert on a mismatch.
    target_h, target_w = int(config.image_size[0]), int(config.image_size[1])
    return _resize_frames(image, (target_h, target_w))
