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

# Ported from amazon-far/Ora (Apache-2.0, Copyright Amazon.com, Inc. or its affiliates):
# ora/models/tokenizers/fsq/{model,transformer,quantizer}.py and the `quantile_regularize` action
# normalization of ora/models/base_adapter.py. Module and parameter names are unchanged, so the released
# `action_tokenizer.pt` loads with identical keys. Generalized from the fixed 20-D bimanual layout (two arms of
# 9 motion + 1 gripper dims) to any action dimension with a per-dimension gripper mask.
"""Ora's FSQ action codec: a small transformer autoencoder that turns an action chunk into a few tokens."""

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HFValidationError, RepositoryNotFoundError
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

logger = logging.getLogger(__name__)

CODEC_CONFIG_NAME = "config.json"
CODEC_WEIGHTS_NAME = "model.safetensors"


def mu_law_warp(values: Tensor, mu: float, limit: float) -> Tensor:
    """Signed-log companding on ``[-limit, limit]``, which expands magnitudes near zero."""
    scaled = values.abs() / limit
    return torch.sign(values) * torch.log1p(mu * scaled) / math.log1p(mu) * limit


def mu_law_unwarp(values: Tensor, mu: float, limit: float) -> Tensor:
    """Inverse of `mu_law_warp`."""
    scaled = values.abs() / limit
    return torch.sign(values) * torch.expm1(scaled * math.log1p(mu)) / mu * limit


class TransformerBlock(nn.Module):
    """Pre-norm self-attention followed by a feed-forward block."""

    def __init__(self, width: int, heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(width)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, tokens: Tensor) -> Tensor:
        normed = self.norm_attention(tokens)
        tokens = tokens + self.attention(normed, normed, normed, need_weights=False)[0]
        return tokens + self.mlp(self.norm_mlp(tokens))


class TemporalTransformerEncoder(nn.Module):
    """Encode an action chunk into a fixed number of latent positions."""

    def __init__(
        self, width: int, depth: int, latent_positions: int, chunk_length: int, heads: int, action_dim: int
    ) -> None:
        super().__init__()
        self.latent_positions = latent_positions
        self.input = nn.Linear(action_dim, width)
        self.frame_positions = nn.Parameter(torch.randn(chunk_length, width) * 0.02)
        self.latent_queries = nn.Parameter(torch.randn(latent_positions, width) * 0.02)
        self.blocks = nn.ModuleList(TransformerBlock(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)

    def forward(self, actions: Tensor) -> Tensor:
        frames = self.input(actions) + self.frame_positions
        queries = self.latent_queries.expand(len(actions), -1, -1)
        tokens = torch.cat((queries, frames), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens[:, : self.latent_positions])


class TemporalTransformerDecoder(nn.Module):
    """Decode quantized latent positions back to an action chunk."""

    def __init__(
        self, width: int, depth: int, latent_positions: int, chunk_length: int, heads: int, action_dim: int
    ) -> None:
        super().__init__()
        self.chunk_length = chunk_length
        self.latent_positions_embed = nn.Parameter(torch.randn(latent_positions, width) * 0.02)
        self.frame_queries = nn.Parameter(torch.randn(chunk_length, width) * 0.02)
        self.blocks = nn.ModuleList(TransformerBlock(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, action_dim)

    def forward(self, features: Tensor) -> Tensor:
        latents = features + self.latent_positions_embed
        queries = self.frame_queries.expand(len(features), -1, -1)
        tokens = torch.cat((queries, latents), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return self.output(self.norm(tokens[:, : self.chunk_length]))


class GroupedFSQ(nn.Module):
    """Finite scalar quantization of latent features with independent mixed-radix groups."""

    def __init__(self, width: int, groups: int, levels: list[int]) -> None:
        super().__init__()
        if groups < 1 or any(level < 2 for level in levels):
            raise ValueError(f"FSQ needs groups >= 1 and levels >= 2, got groups={groups}, levels={levels}")
        self.groups = groups
        self.levels = list(levels)
        self.dims_per_group = len(levels)
        self.codebook_size = math.prod(levels)
        self.in_proj = nn.Linear(width, groups * self.dims_per_group)
        self.out_proj = nn.Linear(groups * self.dims_per_group, width)
        half_span = torch.tensor([(level - 1) / 2 for level in levels], dtype=torch.float32)
        grid_shift = torch.tensor([0.5 if level % 2 == 0 else 0.0 for level in levels], dtype=torch.float32)
        radix = torch.tensor([math.prod(levels[i + 1 :]) for i in range(len(levels))], dtype=torch.long)
        self.register_buffer("half_span", half_span)
        self.register_buffer("grid_shift", grid_shift)
        self.register_buffer("radix", radix)

    def quantize(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        """Quantized features (straight-through) and the local codebook id of every group."""
        with torch.autocast(hidden.device.type, enabled=False):
            grouped = self.in_proj(hidden.float()).reshape(
                *hidden.shape[:-1], self.groups, self.dims_per_group
            )
            bounded = torch.tanh(grouped) * self.half_span
            rounded = torch.round(bounded + self.grid_shift) - self.grid_shift
            quantized = bounded + (rounded - bounded).detach()
            token_ids = ((rounded + self.half_span).round().long() * self.radix).sum(dim=-1)
            return self.out_proj(quantized.flatten(-2)), token_ids

    def features_from_ids(self, token_ids: Tensor) -> Tensor:
        """Quantized latent features from local codebook ids of shape (..., groups)."""
        levels = torch.tensor(self.levels, device=token_ids.device)
        digits = (token_ids.long().unsqueeze(-1) // self.radix) % levels
        values = digits.float() - self.half_span
        return self.out_proj(values.flatten(-2))


class OraActionCodec(nn.Module):
    """Frozen action tokenizer of Ora: physical action chunks <-> `tokens_per_chunk` codebook ids.

    Actions are normalized as `(action - offset) / scale`, clipped to `[-clip_value, clip_value]` on motion
    dimensions and to `[0, 1]` on gripper dimensions, mu-law companded on motion dimensions, then encoded. The
    decoder bounds motion outputs with `clip_value * tanh(x / clip_value)` and gripper outputs with a sigmoid
    before inverting the same steps. `offset`, `scale` and `gripper_mask` are buffers, so a codec carries the
    statistics it was trained with.

    config keys: action_dim, chunk_length, width, depth, decoder_depth, heads, latent_positions, fsq_groups,
    fsq_levels, clip_value, mu_law, and optionally motion_offset ("zero" when the motion dimensions are relative
    to the observed state, as upstream's, or "center") and action_names (the dataset names of the action
    dimensions).
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = dict(config)
        self.action_dim = int(config["action_dim"])
        self.chunk_length = int(config["chunk_length"])
        self.latent_positions = int(config["latent_positions"])
        self.clip_value = float(config["clip_value"])
        self.mu_law = float(config["mu_law"])
        width, heads = int(config["width"]), int(config["heads"])
        if width % heads:
            raise ValueError(f"The codec width {width} must be divisible by its {heads} heads.")
        if int(config["fsq_groups"]) != 1:
            # Upstream gives each group its own range of action tokens; Ora's policy samples one shared range.
            raise ValueError(
                f"Ora's action codec has one FSQ group per token, got fsq_groups={config['fsq_groups']}."
            )
        self.encoder = TemporalTransformerEncoder(
            width, int(config["depth"]), self.latent_positions, self.chunk_length, heads, self.action_dim
        )
        self.quantizer = GroupedFSQ(width, int(config["fsq_groups"]), list(config["fsq_levels"]))
        self.decoder = TemporalTransformerDecoder(
            width,
            int(config["decoder_depth"]),
            self.latent_positions,
            self.chunk_length,
            heads,
            self.action_dim,
        )
        self.register_buffer("offset", torch.zeros(self.action_dim))
        self.register_buffer("scale", torch.ones(self.action_dim))
        self.register_buffer("gripper_mask", torch.zeros(self.action_dim, dtype=torch.bool))

    @property
    def codebook_size(self) -> int:
        return self.quantizer.codebook_size * self.quantizer.groups

    @property
    def tokens_per_chunk(self) -> int:
        return self.latent_positions * self.quantizer.groups

    def set_statistics(self, offset: Tensor, scale: Tensor, gripper_mask: Tensor) -> None:
        if not (offset.shape == scale.shape == gripper_mask.shape == (self.action_dim,)):
            raise ValueError(f"Codec statistics must all have shape ({self.action_dim},)")
        if bool((scale <= 0).any()) or not bool(torch.isfinite(scale).all()):
            raise ValueError("The codec scale must be positive and finite.")
        self.offset.copy_(offset)
        self.scale.copy_(scale)
        self.gripper_mask.copy_(gripper_mask.bool())

    def normalize(self, actions: Tensor) -> Tensor:
        normalized = (actions.float() - self.offset) / self.scale
        motion = normalized.clamp(-self.clip_value, self.clip_value)
        return torch.where(self.gripper_mask, normalized.clamp(0.0, 1.0), motion)

    def denormalize(self, normalized: Tensor) -> Tensor:
        return normalized * self.scale + self.offset

    def compand(self, normalized: Tensor) -> Tensor:
        if not self.mu_law:
            return normalized
        return torch.where(
            self.gripper_mask, normalized, mu_law_warp(normalized, self.mu_law, self.clip_value)
        )

    def uncompand(self, warped: Tensor) -> Tensor:
        if not self.mu_law:
            return warped
        return torch.where(self.gripper_mask, warped, mu_law_unwarp(warped, self.mu_law, self.clip_value))

    def bound_output(self, prediction: Tensor) -> Tensor:
        motion = self.clip_value * torch.tanh(prediction / self.clip_value)
        return torch.where(self.gripper_mask, prediction.sigmoid(), motion)

    def reconstruct_warped(self, warped: Tensor) -> tuple[Tensor, Tensor]:
        """Autoencode companded chunks: the bounded reconstruction (still companded) and the codebook ids."""
        features, token_ids = self.quantizer.quantize(self.encoder(warped).float())
        return self.bound_output(self.decoder(features)), token_ids

    def encode(self, actions: Tensor) -> Tensor:
        """Physical chunks (B, chunk_length, action_dim) -> local codebook ids (B, tokens_per_chunk)."""
        if actions.shape[-2:] != (self.chunk_length, self.action_dim):
            raise ValueError(
                f"Expected action chunks (B, {self.chunk_length}, {self.action_dim}), got {tuple(actions.shape)}"
            )
        _, token_ids = self.quantizer.quantize(self.encoder(self.compand(self.normalize(actions))))
        return token_ids.reshape(len(actions), self.tokens_per_chunk)

    def decode(self, token_ids: Tensor) -> Tensor:
        """Local codebook ids (B, tokens_per_chunk) -> physical chunks (B, chunk_length, action_dim)."""
        if bool(((token_ids < 0) | (token_ids >= self.quantizer.codebook_size)).any()):
            raise ValueError(f"Codec token ids must lie in [0, {self.quantizer.codebook_size})")
        local = token_ids.reshape(len(token_ids), self.latent_positions, self.quantizer.groups)
        prediction = self.decoder(self.quantizer.features_from_ids(local))
        return self.denormalize(self.uncompand(self.bound_output(prediction)))


def codec_folder(source: str, revision: str | None = None) -> Path:
    """The folder of the codec at `source`, a local folder or a Hub repository (downloaded)."""
    if Path(source).is_dir():
        return Path(source)
    try:
        patterns = [CODEC_CONFIG_NAME, CODEC_WEIGHTS_NAME]
        return Path(snapshot_download(source, revision=revision, allow_patterns=patterns))
    except (HFValidationError, RepositoryNotFoundError) as error:
        # A LoRA adapter keeps no codec weights: it reloads the codec from where it was trained.
        raise FileNotFoundError(
            f"Ora's action codec {source!r} is neither a folder here nor a Hub repository. "
            "Pass its location with --policy.action_codec."
        ) from error


def save_ora_codec(codec: OraActionCodec, folder: str | Path) -> None:
    """Write a codec as `config.json` + `model.safetensors`, the layout `load_ora_codec` and the policy read."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / CODEC_CONFIG_NAME).write_text(json.dumps(codec.config, indent=2))
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in codec.state_dict().items()}, folder / CODEC_WEIGHTS_NAME
    )


def load_ora_codec(folder: str | Path) -> OraActionCodec:
    folder = Path(folder)
    codec = OraActionCodec(json.loads((folder / CODEC_CONFIG_NAME).read_text()))
    codec.load_state_dict(load_file(folder / CODEC_WEIGHTS_NAME, device="cpu"), strict=True)
    return codec.requires_grad_(False).eval()


def codec_statistics(
    chunks: np.ndarray, gripper_mask: np.ndarray, motion_offset: str
) -> tuple[np.ndarray, np.ndarray]:
    """Offset and scale of the codec normalization, computed from (N, chunk_length, action_dim) chunks.

    Motion dimensions are scaled symmetrically around their offset by the larger of |q01 - offset| and
    |q99 - offset|, as upstream's `quantile_regularize`. Their offset is 0 for relative actions (upstream) or the
    q01/q99 midpoint for absolute ones. Gripper dimensions map q01..q99 to 0..1 (upstream's grippers are already
    in [0, 1], with offset 0 and scale 1).
    """
    flat: np.ndarray = chunks.reshape(-1, chunks.shape[-1]).astype(np.float64)
    q01, q99 = np.quantile(flat, 0.01, axis=0), np.quantile(flat, 0.99, axis=0)
    if motion_offset == "zero":
        offset = np.zeros_like(q01)
    elif motion_offset == "center":
        offset = (q01 + q99) / 2
    else:
        raise ValueError(f"motion_offset must be 'zero' or 'center', got {motion_offset!r}")
    scale = np.maximum(np.abs(q01 - offset), np.abs(q99 - offset))
    offset = np.where(gripper_mask, q01, offset)
    scale = np.where(gripper_mask, q99 - q01, scale)
    scale = np.maximum(scale, 1e-6)
    return offset.astype(np.float32), scale.astype(np.float32)


def train_ora_codec(
    chunks: np.ndarray,
    codec_config: dict[str, Any],
    gripper_mask: np.ndarray,
    *,
    motion_offset: str,
    steps: int,
    batch_size: int,
    lr: float,
    device: str,
    seed: int,
) -> tuple[OraActionCodec, dict[str, float]]:
    """Train a codec on physical action chunks of shape (N, chunk_length, action_dim).

    Upstream does not release the codec's training code. Its straight-through FSQ implies a reconstruction
    autoencoder, so this minimizes the mean squared reconstruction error in the companded space the encoder and
    decoder operate in, with AdamW and a cosine schedule.
    """
    torch.manual_seed(seed)
    codec = OraActionCodec(codec_config)
    offset, scale = codec_statistics(chunks, gripper_mask, motion_offset)
    codec.set_statistics(torch.from_numpy(offset), torch.from_numpy(scale), torch.from_numpy(gripper_mask))
    codec.to(device).train()
    with torch.no_grad():
        data = torch.from_numpy(chunks.astype(np.float32)).to(device)
        warped = codec.compand(codec.normalize(data))
    optimizer = torch.optim.AdamW(codec.parameters(), lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    generator = torch.Generator(device=device).manual_seed(seed)
    # bf16 matmuls on CUDA: fp32 makes the 25M-parameter codec compute-bound (0.3 s a step on a GB10).
    autocast = torch.device(device).type == "cuda"
    for step in range(steps):
        batch = warped[torch.randint(len(warped), (batch_size,), device=device, generator=generator)]
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=autocast):
            reconstruction, _ = codec.reconstruct_warped(batch)
        loss = torch.nn.functional.mse_loss(reconstruction.float(), batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % max(1, steps // 20) == 0 or step == steps - 1:
            logger.info("codec step %d/%d: reconstruction mse %.6f", step + 1, steps, loss.item())
    codec.eval().requires_grad_(False)
    with torch.no_grad():
        decoded = torch.cat([codec.decode(codec.encode(part)) for part in data.split(4096)])
        error = (decoded - data).abs() / codec.scale
        used = torch.cat([codec.encode(part) for part in data.split(4096)]).unique().numel()
    metrics = {
        "normalized_mae": error.mean().item(),
        "normalized_max_error": error.max().item(),
        "codebook_usage": used / codec.quantizer.codebook_size,
    }
    return codec.cpu(), metrics
