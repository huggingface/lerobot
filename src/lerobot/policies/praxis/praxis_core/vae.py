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

"""Wan2.2 codec for Praxis camera windows, including per-environment streaming."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from lerobot.utils.import_utils import _diffusers_available, require_package

if TYPE_CHECKING or _diffusers_available:
    from diffusers import AutoencoderKLWan
    from diffusers.models.autoencoders.autoencoder_kl_wan import patchify

# Latent normalisation constants of the Wan2.2 VAE.
LATENT_MEAN = (
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
)  # fmt: skip
LATENT_STD = (
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
)  # fmt: skip


def to_policy_latent(z: Tensor) -> Tensor:
    """``(B, 48, T, h, w)`` to the policy form ``(B, 192, T, h/2, w/2)``."""
    b, c, t, h, w = z.shape
    z = z.view(b, c, t, h // 2, 2, w // 2, 2)
    return z.permute(0, 1, 4, 6, 2, 3, 5).reshape(b, c * 4, t, h // 2, w // 2)


def from_policy_latent(z: Tensor) -> Tensor:
    """The inverse of ``to_policy_latent``."""
    b, c4, t, h, w = z.shape
    z = z.view(b, c4 // 4, 2, 2, t, h, w)
    return z.permute(0, 1, 4, 5, 2, 6, 3).reshape(b, c4 // 4, t, h * 2, w * 2)


# Wan2.2 uses nested residual blocks, unlike the flat Wan2.1 single-file layout.
_WAN_KEYS = {
    ".conv1.": ".conv_in.",
    ".head.0.": ".norm_out.",
    ".head.2.": ".conv_out.",
    ".middle.0.": ".mid_block.resnets.0.",
    ".middle.1.": ".mid_block.attentions.0.",
    ".middle.2.": ".mid_block.resnets.1.",
    "encoder.downsamples.": "encoder.down_blocks.",
    "decoder.upsamples.": "decoder.up_blocks.",
    ".downsamples.2.": ".downsampler.",
    ".upsamples.3.": ".upsampler.",
    ".downsamples.": ".resnets.",
    ".upsamples.": ".resnets.",
    ".shortcut.": ".conv_shortcut.",
    ".residual.0.": ".norm1.",
    ".residual.2.": ".conv1.",
    ".residual.3.": ".norm2.",
    ".residual.6.": ".conv2.",
}


def _wan_key(key: str) -> str:
    if key.startswith("conv1."):
        return key.replace("conv1.", "quant_conv.")
    if key.startswith("conv2."):
        return key.replace("conv2.", "post_quant_conv.")
    for src, dst in _WAN_KEYS.items():
        key = key.replace(src, dst)
    return key


class StreamEncode:
    """Each camera window owns its causal convolution cache, even when environments interleave."""

    def __init__(self, vae: Autoencoder) -> None:
        self.vae = vae
        self.cache = [None] * vae.model._cached_conv_counts["encoder"]
        self.pending: list[Tensor] = []
        self.chunks: list[Tensor] = []

    @torch.no_grad()
    def add(self, frames: Tensor) -> None:
        model = self.vae.model
        for frame in frames.split(1, dim=2):
            self.pending.append(frame)
            if len(self.pending) == (4 if self.chunks else 1):
                clip = self.vae.pixels(torch.cat(self.pending, dim=2))
                x = patchify(clip, model.config.patch_size)
                encoded = model.encoder(x, feat_cache=self.cache, feat_idx=[0])
                self.chunks.append(encoded)
                self.pending.clear()

    def latent(self) -> Tensor:
        if self.pending or not self.chunks:
            raise RuntimeError("The streamed clip does not end at a causal segment boundary")
        mu = self.vae.model.quant_conv(torch.cat(self.chunks, dim=2)).chunk(2, dim=1)[0]
        return self.vae.normalize(mu)


class Autoencoder(nn.Module):
    """Adapt Wan's 48-channel posterior mode to the 192-channel Praxis window layout."""

    def __init__(self, model: AutoencoderKLWan) -> None:
        super().__init__()
        self.model = model
        self.register_buffer(
            "mean", torch.tensor(model.config.latents_mean).view(1, -1, 1, 1, 1), persistent=False
        )
        self.register_buffer(
            "inv_std",
            torch.tensor(model.config.latents_std).reciprocal().view(1, -1, 1, 1, 1),
            persistent=False,
        )

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str | torch.device = "cuda") -> Autoencoder:
        require_package("diffusers", extra="praxis")
        with torch.device("meta"):
            model = AutoencoderKLWan(
                base_dim=160,
                decoder_base_dim=256,
                z_dim=48,
                in_channels=12,
                out_channels=12,
                is_residual=True,
                patch_size=2,
                scale_factor_spatial=16,
                latents_mean=list(LATENT_MEAN),
                latents_std=list(LATENT_STD),
            )
        state = torch.load(path, map_location="cpu", weights_only=True)
        # Match the two casts used when loading the original Wan checkpoint.
        weights = {_wan_key(k): v.half().bfloat16() for k, v in state.items()}
        model.load_state_dict(weights, strict=True, assign=True)
        return cls(model).to(device).eval().requires_grad_(False)

    def pixels(self, frames: Tensor) -> Tensor:
        return (frames.float() / 255 * 2 - 1).to(self.model.dtype)

    def normalize(self, mu: Tensor) -> Tensor:
        return to_policy_latent(((mu.float() - self.mean) * self.inv_std).to(self.model.dtype))

    @torch.no_grad()
    def encode(self, frames: Tensor) -> Tensor:
        return self.normalize(self.model.encode(self.pixels(frames)).latent_dist.mode())

    def stream_encode(self) -> StreamEncode:
        return StreamEncode(self)

    @torch.no_grad()
    def decode(self, latent: Tensor) -> Tensor:
        z = from_policy_latent(latent.to(self.model.dtype)) / self.inv_std + self.mean
        video = self.model.decode(z.to(self.model.dtype)).sample
        frames = video[0].transpose(0, 1).float().clamp(-1, 1)
        return ((frames * 0.5 + 0.5) * 255).to(torch.uint8)
