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
"""EgoCraft: Qwen3.5-VL with a layerwise flow-matching action expert.

Every DiT block of the action expert cross-attends to one Qwen3.5-VL layer. The action
chunk is denoised jointly with goal-image tokens, whose target is the frozen DINOv3
encoding of the head camera ``chunk_size`` frames ahead.

The DiT blocks follow the GR00T N1.5 flow-matching head (NVIDIA, Apache-2.0); the
layerwise head that cross-attends one DiT block per VLM layer follows starVLA's QwenPI.
"""

from __future__ import annotations

import logging
import math
import random
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image, ImageEnhance
from torch import Tensor, nn
from torch.distributions import Beta
from torch.utils.checkpoint import checkpoint

from lerobot.configs import PreTrainedConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from lerobot.utils.import_utils import _diffusers_available, _transformers_available, require_package

from ..pretrained import PreTrainedPolicy
from .configuration_ego_craft import CANVAS_DIM, EgoCraftConfig, action_mask

if TYPE_CHECKING or _transformers_available:
    from transformers import AutoProcessor, DINOv3ViTModel, Qwen3_5ForConditionalGeneration
else:
    AutoProcessor = DINOv3ViTModel = None
    Qwen3_5ForConditionalGeneration = nn.Module

if TYPE_CHECKING or _diffusers_available:
    from diffusers.models.attention import Attention, FeedForward
    from diffusers.models.embeddings import TimestepEmbedding, Timesteps
else:
    Attention = FeedForward = TimestepEmbedding = Timesteps = None

logger = logging.getLogger(__name__)

# Prefixes of the original training framework, and tensors it carries that EgoCraft does not use.
_CHECKPOINT_PREFIXES = ("model.", "module._task_model._backbone.", "_task_model._backbone.")
_UNUSED_CHECKPOINT_KEYS = (
    "action_model.model.proj_out_1.",
    "action_model.model.proj_out_2.",
    "action_model.action_learnable_tokens.",
    "action_model.state_learnable_tokens.",
)
_GOAL_FLOW_CHECKPOINT_KEYS = ("_target_encoder.", "action_model.img_in_proj.", "action_model.img_out_proj.")
_UNUSED_WITHOUT_GOAL_FLOW = _UNUSED_CHECKPOINT_KEYS + _GOAL_FLOW_CHECKPOINT_KEYS
# transformers>=5.22 nests the DINOv3 encoder layers under `model.`.
_CHECKPOINT_RENAMES = (("_target_encoder.model.layer.", "_target_encoder.model.model.layer."),)


def to_uint8_hwc(image: torch.Tensor | np.ndarray) -> np.ndarray:
    """``CHW`` float in ``[0, 1]`` (or uint8) to ``HWC`` uint8."""
    if isinstance(image, torch.Tensor):
        if image.dtype == torch.bfloat16:
            image = image.float()
        image = image.detach().cpu().numpy()
    if np.issubdtype(image.dtype, np.floating):
        image = np.rint(255 * image).clip(0, 255).astype(np.uint8)
    if image.ndim != 3:
        raise ValueError(f"Expected a single CHW or HWC image, got shape {image.shape}.")
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = np.transpose(image, (1, 2, 0))
    return image


def resize_with_pad(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize ``HWC`` uint8 keeping the aspect ratio, then zero-pad to ``(height, width)``."""
    if image.shape[:2] == (height, width):
        return image
    pil = Image.fromarray(image)
    cur_width, cur_height = pil.size
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized = pil.resize((resized_width, resized_height), resample=Image.BILINEAR)
    canvas = Image.new(resized.mode, (width, height), 0)
    canvas.paste(
        resized, (max(0, int((width - resized_width) / 2)), max(0, int((height - resized_height) / 2)))
    )
    return np.array(canvas)


def color_jitter(images: list[np.ndarray], strength: float) -> list[np.ndarray]:
    """Brightness, contrast and saturation jitter with one factor set shared by all cameras."""
    if strength <= 0:
        return images
    factors = [1 + random.uniform(-strength, strength) for _ in range(3)]
    jittered = []
    for frame in images:
        image = Image.fromarray(frame)
        for operator, factor in zip(
            (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color), factors, strict=True
        ):
            image = operator(image).enhance(factor)
        jittered.append(np.array(image, copy=True))
    return jittered


class Qwen35VLBackbone(Qwen3_5ForConditionalGeneration):
    """``Qwen3_5ForConditionalGeneration`` that always runs under bf16 autocast."""

    def forward(self, **kwargs: Any):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return super().forward(**kwargs)


class QwenVLInterface(nn.Module):
    """Holds the Qwen3.5-VL model (``.model``) and builds its inputs from images and prompts."""

    def __init__(self, model_name: str, attn_implementation: str, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.model = Qwen35VLBackbone.from_pretrained(
            model_name, attn_implementation=attn_implementation, dtype=dtype
        )
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.processor.tokenizer.padding_side = "left"

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.text_config.hidden_size)

    @property
    def num_layers(self) -> int:
        return int(self.model.config.text_config.num_hidden_layers)

    def forward(self, **kwargs: Any):
        return self.model(**kwargs)

    def build_inputs(self, images: list[list[np.ndarray]], prompts: list[str]) -> dict[str, torch.Tensor]:
        """One user turn per sample: its camera images, then the task prompt."""
        messages = [
            [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": image} for image in sample_images]
                    + [{"type": "text", "text": prompt}],
                }
            ]
            for sample_images, prompt in zip(images, prompts, strict=True)
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            padding=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        return inputs.to(self.model.device)


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class DINOv3GoalEncoder(nn.Module):
    """Frozen DINOv3 patch tokens, ``(B, (image_size / patch)^2, hidden)``.

    The CLS and register tokens are dropped so the output is a square grid.
    The module stays in eval mode and never receives gradients.
    """

    def __init__(self, model_name: str, image_size: int = 224):
        super().__init__()
        self.image_size = image_size
        self.register_buffer("_pixel_mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_pixel_std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.model = DINOv3ViTModel.from_pretrained(model_name, dtype=torch.float32)
        config = self.model.config
        grid, remainder = divmod(image_size, int(config.patch_size))
        if remainder:
            raise ValueError(f"image_size={image_size} is not divisible by patch_size={config.patch_size}.")
        self.num_tokens = grid * grid
        self.out_dim = int(config.hidden_size)
        self._num_prefix_tokens = 1 + int(config.num_register_tokens)
        self.eval()
        self.requires_grad_(False)

    def train(self, mode: bool = True) -> DINOv3GoalEncoder:
        return super().train(False)

    @torch.no_grad()
    def encode(self, goal_pixels: Tensor, microbatch_size: int = 64) -> Tensor:
        """Encode ``(B, 3, H, W)`` pixels in ``[0, 1]`` to ``(B, num_tokens, out_dim)``."""
        pixels = goal_pixels.to(dtype=self._pixel_mean.dtype)
        if pixels.shape[-2:] != (self.image_size, self.image_size):
            pixels = F.interpolate(
                pixels,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        pixels = (pixels - self._pixel_mean) / self._pixel_std
        params = next(self.model.parameters())
        chunks = []
        for start in range(0, pixels.shape[0], microbatch_size):
            chunk = pixels[start : start + microbatch_size].to(dtype=params.dtype, device=params.device)
            hidden = self.model(pixel_values=chunk).last_hidden_state
            chunks.append(hidden[:, self._num_prefix_tokens :, :].float())
        return torch.cat(chunks, dim=0).detach()


CHECKPOINT_MODES = ("ffn", "blocks", "none")


def swish(x: Tensor) -> Tensor:
    return x * torch.sigmoid(x)


class SinusoidalPositionalEncoding(nn.Module):
    """Sin/cos encoding of shape ``(B, T, dim)`` for positions of shape ``(B, T)``."""

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps: Tensor) -> Tensor:
        timesteps = timesteps.float()
        half_dim = self.embedding_dim // 2
        exponent = -torch.arange(half_dim, dtype=torch.float, device=timesteps.device) * (
            torch.log(torch.tensor(10000.0)) / half_dim
        )
        freqs = timesteps.unsqueeze(-1) * exponent.exp()
        return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1)


class TimestepEncoder(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timesteps: Tensor) -> Tensor:
        dtype = next(self.parameters()).dtype
        return self.timestep_embedder(self.time_proj(timesteps).to(dtype))


class AdaLayerNorm(nn.Module):
    def __init__(self, embedding_dim: int, norm_eps: float = 1e-5):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, embedding_dim * 2)
        self.norm = nn.LayerNorm(embedding_dim, norm_eps, elementwise_affine=False)

    def forward(self, x: Tensor, temb: Tensor) -> Tensor:
        scale, shift = self.linear(self.silu(temb)).chunk(2, dim=1)
        return self.norm(x) * (1 + scale[:, None]) + shift[:, None]


class BasicTransformerBlock(nn.Module):
    """AdaLN attention block. Cross-attention when ``cross_attention_dim`` is set."""

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        dropout: float,
        cross_attention_dim: int | None = None,
        activation_fn: str = "gelu-approximate",
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.norm1 = AdaLayerNorm(dim, norm_eps)
        self.attn1 = Attention(
            query_dim=dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            dropout=dropout,
            bias=True,
            cross_attention_dim=cross_attention_dim,
            out_bias=True,
        )
        self.norm3 = nn.LayerNorm(dim, norm_eps, elementwise_affine=False)
        self.ff = FeedForward(dim, dropout=dropout, activation_fn=activation_fn, final_dropout=True)
        self.final_dropout = nn.Dropout(dropout)
        self.checkpoint_ffn = False

    def forward(
        self,
        hidden_states: Tensor,
        temb: Tensor,
        encoder_hidden_states: Tensor | None = None,
        encoder_attention_mask: Tensor | None = None,
        conditioning_repeats: int = 1,
    ) -> Tensor:
        norm_hidden_states = self.norm1(hidden_states, temb)

        # Cross-attention queries are independent, so the diffusion repeats of one example
        # are concatenated along the query axis and the VLM keys/values are projected once.
        attention_input = norm_hidden_states
        if conditioning_repeats != 1:
            if encoder_hidden_states is None:
                raise ValueError("Conditioning repeats need encoder_hidden_states.")
            batch, tokens, width = norm_hidden_states.shape
            conditioning_batch = encoder_hidden_states.shape[0]
            if batch != conditioning_batch * conditioning_repeats:
                raise ValueError("Query batch must match the repeated conditioning batch.")
            attention_input = (
                norm_hidden_states.reshape(conditioning_repeats, conditioning_batch, tokens, width)
                .transpose(0, 1)
                .reshape(conditioning_batch, conditioning_repeats * tokens, width)
            )
        attn_output = self.attn1(
            attention_input,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask,
        )
        if conditioning_repeats != 1:
            attn_output = (
                attn_output.reshape(conditioning_batch, conditioning_repeats, tokens, width)
                .transpose(0, 1)
                .reshape(batch, tokens, width)
            )
        hidden_states = self.final_dropout(attn_output) + hidden_states

        norm_hidden_states = self.norm3(hidden_states)
        if self.checkpoint_ffn and self.training and torch.is_grad_enabled():
            ff_output = checkpoint(self.ff, norm_hidden_states, use_reentrant=False)
        else:
            ff_output = self.ff(norm_hidden_states)
        return ff_output + hidden_states


class DiT(nn.Module):
    """Timestep encoder plus the cross-attention blocks, one per VLM layer."""

    def __init__(self, num_layers: int, num_attention_heads: int, attention_head_dim: int, dropout: float):
        super().__init__()
        self.inner_dim = num_attention_heads * attention_head_dim
        self.timestep_encoder = TimestepEncoder(self.inner_dim)
        self.transformer_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    self.inner_dim,
                    num_attention_heads,
                    attention_head_dim,
                    dropout=dropout,
                    cross_attention_dim=self.inner_dim,
                )
                for _ in range(num_layers)
            ]
        )
        self.gradient_checkpointing = False


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    def __init__(self, action_dim: int, hidden_size: int):
        super().__init__()
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions: Tensor, timesteps: Tensor) -> Tensor:
        _, horizon, _ = actions.shape
        timesteps = timesteps.unsqueeze(1).expand(-1, horizon)
        a_emb = self.layer1(actions)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)
        x = swish(self.layer2(torch.cat([a_emb, tau_emb], dim=-1)))
        return self.layer3(x)


def image_position_embedding(num_tokens: int, dim: int) -> Tensor:
    """2D sin-cos encoding over the square goal-token grid, row-major like the encoder output."""
    grid = math.isqrt(num_tokens)
    if grid * grid != num_tokens or dim % 4:
        raise ValueError(f"Need a square token grid and dim divisible by 4, got {num_tokens} and {dim}.")
    slot_ids = torch.arange(num_tokens)
    encoding = SinusoidalPositionalEncoding(dim // 2)
    return torch.cat(
        [
            encoding((slot_ids // grid).unsqueeze(0).float()),
            encoding((slot_ids % grid).unsqueeze(0).float()),
        ],
        dim=-1,
    )


class LayerwiseFlowMatchingHead(nn.Module):
    """Flow-matching action head with one DiT block per VLM layer.

    Every ``self_attention_interval`` cross-attention blocks, an extra self-attention block
    mixes the state, goal-image and action tokens.
    """

    def __init__(
        self,
        *,
        vlm_hidden_dim: int,
        num_vlm_layers: int,
        hidden_dim: int,
        action_dim: int,
        state_dim: int,
        action_horizon: int,
        goal_token_dim: int = 0,
        num_goal_tokens: int = 0,
        attention_head_dim: int = 64,
        dropout: float = 0.2,
        self_attention_interval: int = 4,
        max_seq_len: int = 1024,
        noise_beta_alpha: float = 1.5,
        noise_beta_beta: float = 1.0,
        noise_s: float = 0.999,
        num_timestep_buckets: int = 1000,
        num_inference_steps: int = 4,
        checkpoint_mode: str = "ffn",
        vlm_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if checkpoint_mode not in CHECKPOINT_MODES:
            raise ValueError(f"checkpoint_mode must be one of {CHECKPOINT_MODES}, got {checkpoint_mode!r}.")
        self.input_embedding_dim = hidden_dim
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.num_goal_tokens = num_goal_tokens
        self.goal_token_dim = goal_token_dim
        self.noise_s = noise_s
        self.num_timestep_buckets = num_timestep_buckets
        self.num_inference_steps = num_inference_steps
        self.checkpoint_mode = checkpoint_mode

        self.model = DiT(num_vlm_layers, hidden_dim // attention_head_dim, attention_head_dim, dropout)
        positions = list(range(self_attention_interval, num_vlm_layers + 1, self_attention_interval))
        if not positions or positions[-1] != num_vlm_layers:
            positions.append(num_vlm_layers)
        self._self_attention_after = {position - 1: index for index, position in enumerate(positions)}
        self.action_self_attention_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    hidden_dim, hidden_dim // attention_head_dim, attention_head_dim, dropout
                )
                for _ in positions
            ]
        )

        self.state_encoder = MLP(state_dim, 1024, hidden_dim)
        self.action_encoder = ActionEncoder(action_dim, hidden_dim)
        self.action_decoder = MLP(hidden_dim, 1024, action_dim)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_dim)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        if num_goal_tokens:
            self.img_in_proj = nn.Linear(goal_token_dim, hidden_dim)
            self.img_out_proj = nn.Linear(hidden_dim, goal_token_dim)
            self.register_buffer(
                "img_pos_embed", image_position_embedding(num_goal_tokens, hidden_dim), persistent=False
            )
        # One projection per VLM layer, from the VLM width down to the DiT width.
        self.encoder_proj = nn.ModuleList(
            [nn.Linear(vlm_hidden_dim, hidden_dim, dtype=vlm_dtype) for _ in range(num_vlm_layers)]
        )
        self.beta_dist = Beta(noise_beta_alpha, noise_beta_beta)

    def sample_time(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return self.noise_s * (1 - sample)

    def _run_blocks(
        self,
        hidden_states: Tensor,
        vl_embs_list: list[Tensor],
        encoder_attention_mask: Tensor,
        temb: Tensor,
    ) -> Tensor:
        conditioning_batch = vl_embs_list[0].shape[0]
        repeats, remainder = divmod(hidden_states.shape[0], conditioning_batch)
        if remainder or repeats < 1:
            raise ValueError("The DiT batch must be a multiple of the conditioning batch.")
        if len(vl_embs_list) != len(self.model.transformer_blocks):
            raise ValueError(
                f"Expected {len(self.model.transformer_blocks)} VLM layers, got {len(vl_embs_list)}."
            )
        use_checkpoint = (
            self.training
            and torch.is_grad_enabled()
            and self.model.gradient_checkpointing
            and self.checkpoint_mode != "none"
        )

        def run_block(block: BasicTransformerBlock, hidden_states: Tensor, **kwargs) -> Tensor:
            block.checkpoint_ffn = use_checkpoint and self.checkpoint_mode == "ffn"
            # hidden_states stays positional: checkpoint only restores the CUDA RNG for
            # positional tensors, and dropout must replay the same mask.
            if use_checkpoint and self.checkpoint_mode == "blocks":
                return checkpoint(block, hidden_states, use_reentrant=False, **kwargs)
            return block(hidden_states, **kwargs)

        output = hidden_states
        for layer_idx, layer in enumerate(self.model.transformer_blocks):
            output = run_block(
                layer,
                output,
                temb=temb,
                encoder_hidden_states=vl_embs_list[layer_idx],
                encoder_attention_mask=encoder_attention_mask,
                conditioning_repeats=repeats,
            )
            block_idx = self._self_attention_after.get(layer_idx)
            if block_idx is not None:
                output = run_block(self.action_self_attention_blocks[block_idx], output, temb=temb)
        return output

    def _sequence(
        self, state_features: Tensor, goal_tokens: Tensor | None, action_features: Tensor
    ) -> Tensor:
        positions = torch.arange(action_features.shape[1], dtype=torch.long, device=action_features.device)
        action_features = action_features + self.position_embedding(positions).unsqueeze(0)
        if goal_tokens is None:
            return torch.cat((state_features, action_features), dim=1)
        return torch.cat((state_features, goal_tokens, action_features), dim=1)

    def _embed_goal(self, goal: Tensor) -> Tensor:
        tokens = self.img_in_proj(goal.to(self.img_in_proj.weight.dtype))
        return tokens + self.img_pos_embed.to(tokens.dtype)

    def forward(
        self,
        vl_embs_list: list[Tensor],
        actions: Tensor,
        state: Tensor,
        state_keep_mask: Tensor | None,
        encoder_attention_mask: Tensor,
        action_mask: Tensor,
        goal_tokens: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(action_loss, goal_image_loss)``; the goal loss is zero without goal tokens.

        ``actions`` is ``(B, H, D)`` and ``action_mask`` ``(B, D)``; pad dims stay exactly zero.
        ``vl_embs_list`` may hold the base batch ``B / R`` when ``R`` diffusion repeats share it.
        ``state_keep_mask`` is ``(B, 1, 1)``; ``False`` zeroes the whole state token.
        """
        device = actions.device
        mask = action_mask[:, None, :].to(device=device, dtype=actions.dtype)
        actions = actions * mask
        batch_size = actions.shape[0]

        noise = torch.randn(actions.shape, device=device, dtype=actions.dtype) * mask
        t = self.sample_time(batch_size, device=device, dtype=actions.dtype)[:, None, None]
        noisy_actions = (1 - t) * noise + t * actions
        velocity = actions - noise
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_actions, t_discretized)

        noisy_goal = None
        if goal_tokens is not None:
            goal = goal_tokens.detach().float()
            goal_noise = torch.randn_like(goal)
            noisy_goal = self._embed_goal((1 - t) * goal_noise + t * goal)

        state_features = self.state_encoder(state)
        if state_keep_mask is not None:
            state_features = state_features.masked_fill(~state_keep_mask.to(torch.bool), 0.0)

        sequence = self._sequence(state_features, noisy_goal, action_features)
        temb = self.model.timestep_encoder(t_discretized)
        output = self._run_blocks(sequence, vl_embs_list, encoder_attention_mask, temb)

        pred_actions = self.action_decoder(output)[:, -actions.shape[1] :]
        weights = mask.to(pred_actions.dtype)
        squared = (pred_actions - velocity) ** 2
        action_loss = (squared * weights).sum() / weights.expand_as(squared).sum().clamp(min=1.0)
        if goal_tokens is None:
            return action_loss, torch.zeros((), device=device)

        goal_out = output[:, 1 : 1 + self.num_goal_tokens]
        goal_out = self.img_out_proj(goal_out.to(self.img_out_proj.weight.dtype))
        goal_loss = F.mse_loss(goal_out.float(), (goal - goal_noise).float())
        return action_loss, goal_loss

    @torch.no_grad()
    def predict_action(
        self,
        vl_embs_list: list[Tensor],
        state: Tensor,
        encoder_attention_mask: Tensor,
        action_mask: Tensor,
    ) -> Tensor:
        """Euler-integrate actions and goal-image tokens from noise with ``num_inference_steps``."""
        batch_size = vl_embs_list[0].shape[0]
        device = vl_embs_list[0].device
        dtype = vl_embs_list[0].dtype
        mask = action_mask[:, None, :].to(device=device, dtype=dtype)
        actions = torch.randn((batch_size, self.action_horizon, self.action_dim), dtype=dtype, device=device)
        actions = actions * mask
        goal = None
        if self.num_goal_tokens:
            goal = torch.randn(
                (batch_size, self.num_goal_tokens, self.goal_token_dim), dtype=dtype, device=device
            )
        state_features = self.state_encoder(state)
        dt = 1.0 / self.num_inference_steps
        for step in range(self.num_inference_steps):
            t_discretized = int(step / float(self.num_inference_steps) * self.num_timestep_buckets)
            timesteps = torch.full((batch_size,), t_discretized, device=device, dtype=torch.long)
            action_features = self.action_encoder(actions, timesteps)
            goal_tokens = None if goal is None else self._embed_goal(goal)
            sequence = self._sequence(state_features, goal_tokens, action_features)
            temb = self.model.timestep_encoder(timesteps)
            output = self._run_blocks(sequence, vl_embs_list, encoder_attention_mask, temb)
            velocity = self.action_decoder(output)[:, -self.action_horizon :]
            actions = (actions + dt * velocity) * mask
            if goal is None:
                continue
            goal_velocity = self.img_out_proj(
                output[:, 1 : 1 + self.num_goal_tokens].to(self.img_out_proj.weight.dtype)
            )
            goal = goal + dt * goal_velocity.to(goal.dtype)
        return actions

    @property
    def dtype(self) -> torch.dtype:
        return next(iter(self.parameters())).dtype


class EgoCraftModel(nn.Module):
    """Qwen3.5-VL backbone, optional frozen DINOv3 goal encoder and layerwise flow-matching head."""

    def __init__(self, config: EgoCraftConfig):
        super().__init__()
        self.config = config
        self.qwen_vl_interface = QwenVLInterface(
            config.qwen_model_name, config.attn_implementation, dtype=config.dtype or torch.float32
        )
        self._target_encoder = None
        if config.use_goal_image_flow:
            self._target_encoder = DINOv3GoalEncoder(
                config.dino_model_name, image_size=config.goal_image_size
            )
        self.action_model = LayerwiseFlowMatchingHead(
            vlm_hidden_dim=self.qwen_vl_interface.hidden_size,
            num_vlm_layers=self.qwen_vl_interface.num_layers,
            hidden_dim=config.action_expert_dim,
            action_dim=CANVAS_DIM,
            state_dim=CANVAS_DIM,
            action_horizon=config.chunk_size,
            goal_token_dim=self._target_encoder.out_dim if self._target_encoder else 0,
            num_goal_tokens=self._target_encoder.num_tokens if self._target_encoder else 0,
            num_inference_steps=config.num_inference_steps,
            checkpoint_mode=config.checkpoint_mode,
            vlm_dtype=self.qwen_vl_interface.model.dtype,
        )

    def _vlm_conditioning(self, qwen_inputs: dict[str, Tensor], **kwargs: Any) -> tuple[list[Tensor], Tensor]:
        """Per-layer VLM hidden states projected to the DiT width, and the key padding mask."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.qwen_vl_interface(
                **qwen_inputs, output_attentions=False, output_hidden_states=True, return_dict=True, **kwargs
            )
            hidden_states = outputs.hidden_states[1:]
            layers = [
                proj(hidden)
                for proj, hidden in zip(self.action_model.encoder_proj, hidden_states, strict=True)
            ]
            attention_mask = qwen_inputs["attention_mask"]
            if attention_mask.shape[1] != hidden_states[-1].shape[1]:
                raise RuntimeError("Qwen attention_mask and hidden states have different lengths.")
        return layers, attention_mask.to(dtype=torch.bool)

    def forward(
        self,
        qwen_inputs: dict[str, Tensor],
        goal_pixels: Tensor | None,
        state: Tensor,
        actions: Tensor,
        action_mask: Tensor,
    ) -> dict[str, Tensor]:
        layers, vl_mask = self._vlm_conditioning(qwen_inputs, logits_to_keep=1)
        goal_tokens = None
        if self._target_encoder is not None:
            goal_tokens = self._target_encoder.encode(goal_pixels).repeat(
                self.config.repeated_diffusion_steps, 1, 1
            )
        repeats = self.config.repeated_diffusion_steps
        with torch.autocast("cuda", dtype=torch.float32):
            device = layers[-1].device
            actions = actions.to(device)[:, -self.config.chunk_size :]
            action_mask = action_mask.to(device=device, dtype=torch.bool)
            state = state.to(device)[:, None, :]
            # State dropout is drawn per example and shared by its diffusion repeats.
            keep = None
            dropout_fraction = torch.zeros((), device=device)
            if self.training and self.config.state_dropout_prob > 0:
                keep = torch.rand((state.shape[0], 1, 1), device=device) >= self.config.state_dropout_prob
                dropout_fraction = (~keep).float().mean()
                keep = keep.repeat(repeats, 1, 1)
            action_loss, goal_loss = self.action_model(
                layers,
                actions.repeat(repeats, 1, 1),
                state.repeat(repeats, 1, 1),
                keep,
                vl_mask,
                action_mask.repeat(repeats, 1),
                goal_tokens,
            )
        return {
            "action_loss": action_loss,
            "goal_loss": goal_loss,
            "state_dropout_fraction": dropout_fraction,
        }

    @torch.no_grad()
    def predict_action(self, qwen_inputs: dict[str, Tensor], state: Tensor, action_mask: Tensor) -> Tensor:
        layers, vl_mask = self._vlm_conditioning(qwen_inputs)
        head_dtype = self.action_model.dtype
        state = state.to(device=layers[-1].device, dtype=head_dtype)[:, None, :]
        with torch.autocast("cuda", enabled=False):
            return self.action_model.predict_action(
                [layer.to(dtype=head_dtype) for layer in layers],
                state,
                vl_mask,
                action_mask.to(device=state.device),
            )


class EgoCraftPolicy(PreTrainedPolicy):
    """EgoCraft policy for one embodiment.

    Inputs are the configured cameras, the task string and the canvas state produced by the
    EgoCraft preprocessor. Outputs are normalized canvas actions ``(B, chunk_size, 52)``.
    """

    config_class = EgoCraftConfig
    name = "egocraft"
    _fsdp_wrap_modules = ["Qwen3_5DecoderLayer", "Qwen3_5VisionBlock", "BasicTransformerBlock"]

    def __init__(self, config: EgoCraftConfig, dataset_stats: dict[str, Any] | None = None, **kwargs: Any):
        """
        Args:
            config: Policy configuration class instance.
            dataset_stats: Unused; the canvas statistics live in the processor.
        """
        require_package("transformers", extra="egocraft")
        require_package("diffusers", extra="egocraft")
        require_package("scipy", extra="egocraft")
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.model = EgoCraftModel(config)
        if config.gradient_checkpointing:
            self.model.qwen_vl_interface.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            self.model.action_model.model.gradient_checkpointing = True
        if config.init_checkpoint:
            self._load_init_checkpoint(config.init_checkpoint)
        self.register_buffer(
            "_action_mask", torch.tensor(action_mask(config.embodiment), dtype=torch.bool), persistent=False
        )
        self.reset()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_name_or_path: str | Path,
        *,
        config: EgoCraftConfig | None = None,
        **kwargs: Any,
    ) -> EgoCraftPolicy:
        """Load a LeRobot checkpoint; ``init_checkpoint`` is not applied on top of it."""
        if config is None:
            config = PreTrainedConfig.from_pretrained(pretrained_name_or_path, **kwargs)
        init_checkpoint, config.init_checkpoint = config.init_checkpoint, ""
        try:
            policy = super().from_pretrained(pretrained_name_or_path, config=config, **kwargs)
        finally:
            config.init_checkpoint = init_checkpoint
        return policy

    def reset(self) -> None:
        self._action_queue: deque[Tensor] = deque([], maxlen=self.config.n_action_steps)
        self._frames: deque[dict[str, Tensor]] = deque(
            [], maxlen=1 - self.config.observation_history_offsets[0]
        )

    def get_optim_params(self) -> list[dict[str, Any]]:
        """VLM at 0.4x the base rate without weight decay; action expert at 4x.

        Biases, norm parameters and embedding tables of the action expert get no weight decay.
        """
        base_lr = self.config.optimizer_lr
        weight_decay = self.config.optimizer_weight_decay
        action_model = self.model.action_model
        no_decay = {id(p) for p in action_model.parameters() if p.ndim < 2}
        for module in action_model.modules():
            if isinstance(module, nn.Embedding) or "Norm" in type(module).__name__:
                no_decay.update(id(p) for p in module.parameters(recurse=False))
        vlm = [p for p in self.model.qwen_vl_interface.parameters() if p.requires_grad]
        action = [p for p in action_model.parameters() if p.requires_grad]
        groups: list[dict[str, Any]] = [
            {"params": vlm, "lr": base_lr * 0.4, "weight_decay": 0.0},
            {
                "params": [p for p in action if id(p) not in no_decay],
                "lr": base_lr * 4.0,
                "weight_decay": weight_decay,
            },
            {"params": [p for p in action if id(p) in no_decay], "lr": base_lr * 4.0, "weight_decay": 0.0},
        ]
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if sum(p.numel() for group in groups for p in group["params"]) != trainable:
            raise RuntimeError("EgoCraft optimizer groups do not cover every trainable parameter.")
        return groups

    def forward(self, batch: dict[str, Tensor], reduction: str = "mean") -> tuple[Tensor, dict[str, float]]:
        """Training loss: flow-matching action loss plus the weighted goal-image loss."""
        if reduction != "mean":
            raise NotImplementedError("EgoCraft only supports reduction='mean'.")
        images, goal_images = self._camera_images(batch, training=self.training)
        goal_pixels = None
        if self.config.use_goal_image_flow:
            if goal_images is None:
                raise ValueError(
                    "EgoCraft training needs the future head frame (image_observation_delta_indices)."
                )
            goal_pixels = _goal_pixels(goal_images).to(self._device())
        state = batch[OBS_STATE]
        output = self.model(
            qwen_inputs=self.model.qwen_vl_interface.build_inputs(images, self._prompts(batch, len(images))),
            goal_pixels=goal_pixels,
            state=state,
            actions=batch[ACTION],
            action_mask=self._action_mask.expand(state.shape[0], -1),
        )
        loss = output["action_loss"] + self.config.goal_loss_weight * output["goal_loss"]
        logs = {name: float(value.detach().item()) for name, value in output.items()}
        return loss, logs

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:
        """Normalized canvas actions, ``(B, chunk_size, 52)``."""
        self.eval()
        images, _ = self._camera_images(batch, training=False)
        prompts = self._prompts(batch, len(images))
        state = batch[OBS_STATE]
        batch_size = len(images)
        # Qwen3.5's linear attention only applies the padding mask for batches larger than one.
        if batch_size == 1:
            images, prompts, state = images * 2, prompts * 2, state.repeat(2, 1)
        actions = self.model.predict_action(
            self.model.qwen_vl_interface.build_inputs(images, prompts),
            state,
            self._action_mask.expand(state.shape[0], -1),
        )
        return actions[:batch_size].float()

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:
        self.eval()
        # The history advances on every control step, also while queued actions are executed.
        batch = self._with_history(batch)
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()

    def _with_history(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Stack the configured history offsets of single-frame ``(B, C, H, W)`` cameras.

        Before enough steps have passed, missing frames repeat the oldest one.
        """
        offsets = self.config.observation_history_offsets
        keys = [f"{OBS_IMAGES}.{name}" for name in self.config.cameras]
        if len(offsets) == 1 or batch[keys[0]].ndim != 4:
            return batch
        self._frames.append({key: batch[key] for key in keys})
        latest = len(self._frames) - 1
        batch = dict(batch)
        for key in keys:
            batch[key] = torch.stack(
                [self._frames[max(0, latest + offset)][key] for offset in offsets], dim=1
            )
        return batch

    def _camera_images(
        self, batch: dict[str, Tensor], *, training: bool
    ) -> tuple[list[list[np.ndarray]], list[np.ndarray] | None]:
        """VLM images of every sample and, when loaded, the future head frame.

        Cameras arrive as ``(B, C, H, W)`` or ``(B, T, C, H, W)`` with the history offsets
        first and an optional goal frame after them. The images are the past frames of each
        camera in turn, followed by the current frame of each camera.
        """
        height, width = self.config.image_resolution
        num_frames = len(self.config.observation_history_offsets)
        cameras = [batch[f"{OBS_IMAGES}.{name}"] for name in self.config.cameras]
        images, goals = [], []
        for index in range(cameras[0].shape[0]):
            stacks = [camera[index] if camera.ndim == 5 else camera[index][None] for camera in cameras]
            if any(len(stack) < num_frames for stack in stacks):
                raise ValueError(
                    f"EgoCraft needs {num_frames} frames per camera, see observation_history_offsets."
                )
            frames = [frame for stack in stacks for frame in stack[: num_frames - 1]]
            frames += [stack[num_frames - 1] for stack in stacks]
            sample = [resize_with_pad(to_uint8_hwc(frame), height, width) for frame in frames]
            if len(stacks[0]) > num_frames:
                goals.append(resize_with_pad(to_uint8_hwc(stacks[0][num_frames]), height, width))
            if training:
                sample = color_jitter(sample, self.config.color_jitter)
            images.append(sample)
        return images, goals or None

    @staticmethod
    def _prompts(batch: dict[str, Any], batch_size: int) -> list[str]:
        task = batch.get("task")
        if task is None:
            raise KeyError("EgoCraft uses the dataset task string as its prompt; `task` is missing.")
        if isinstance(task, str):
            return [task] * batch_size
        return [str(item) for item in task]

    def _load_init_checkpoint(self, path: str) -> None:
        file = Path(path)
        if file.is_dir():
            file = file / "model.safetensors"
        if not file.is_file():
            raise FileNotFoundError(f"EgoCraft init checkpoint not found: {file}")
        from safetensors.torch import load_file

        expected = set(self.model.state_dict())
        unused = _UNUSED_CHECKPOINT_KEYS if self.config.use_goal_image_flow else _UNUSED_WITHOUT_GOAL_FLOW
        weights = {}
        for key, value in load_file(str(file)).items():
            key = _checkpoint_key(key, expected)
            if not key.startswith(unused):
                weights[key] = value
        # The release stores a single copy of tied input/output weights.
        embedding = "qwen_vl_interface.model.model.language_model.embed_tokens.weight"
        head = "qwen_vl_interface.model.lm_head.weight"
        if embedding not in weights and head in weights:
            params = self.model.state_dict()
            if params[embedding].data_ptr() == params[head].data_ptr():
                weights[embedding] = weights[head]
        result = self.model.load_state_dict(weights, strict=False)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(
                f"Init checkpoint {file} does not match EgoCraft: "
                f"missing={result.missing_keys[:8]} unexpected={result.unexpected_keys[:8]}"
            )
        logger.info("Loaded EgoCraft init weights from %s (%d tensors).", file, len(weights))

    def _device(self) -> torch.device:
        return self._action_mask.device


def _checkpoint_key(key: str, expected: set[str]) -> str:
    for prefix in _CHECKPOINT_PREFIXES:
        if key.startswith(prefix):
            key = key[len(prefix) :]
            break
    for old, new in _CHECKPOINT_RENAMES:
        if key.startswith(old) and key not in expected and new + key[len(old) :] in expected:
            return new + key[len(old) :]
    return key


def _goal_pixels(goals: list[np.ndarray]) -> Tensor:
    """``(B, 3, H, W)`` float pixels in ``[0, 1]`` from ``HWC`` uint8 frames."""
    pixels = torch.from_numpy(np.ascontiguousarray(np.stack(goals).transpose(0, 3, 1, 2)))
    return pixels.float() / 255.0
