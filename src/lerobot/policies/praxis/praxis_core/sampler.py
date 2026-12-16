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

"""Seeded window sampling and asynchronous video precomputation for Praxis."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from .vae import from_policy_latent, to_policy_latent

if TYPE_CHECKING:
    from transformers import PraxisForConditionalGeneration
    from transformers.models.praxis.modeling_praxis import PraxisModelOutput


def guidance_combine(conditional: Tensor, negative: Tensor, scale: float) -> Tensor:
    return negative.float() + scale * (conditional.float() - negative.float())


# ---------------------------------------------------------------------------
# The window joint sampler of the checkpoint
# ---------------------------------------------------------------------------

#: Salt of the video noise and of the action noise (see :func:`seeded_normal`).
VIDEO_SALT = 0
ACTION_SALT = 1


def window_time_grid(num_steps: int, shift: float = 1.0) -> list[float]:
    """Follow the float64 Euler grid used by Transformers sample_actions."""
    times = [step / num_steps for step in range(num_steps, -1, -1)]
    return [shift * t / (1 + (shift - 1) * t) for t in times]


def seeded_normal(shape: Sequence[int], seed: int, salt: int) -> torch.Tensor:
    """Return float32 standard normal noise drawn on the CPU.

    The generator seed is ``(seed * 1000003 + salt) & (2**63 - 1)``. The
    window sampler draws the video noise with salt :data:`VIDEO_SALT` and the
    action noise with salt :data:`ACTION_SALT`, each from its own generator.
    """
    s = (int(seed) * 1000003 + int(salt)) & 0x7FFFFFFFFFFFFFFF
    gen = torch.Generator().manual_seed(s)
    return torch.randn(tuple(shape), generator=gen)


@dataclass(frozen=True)
class SamplerSettings:
    num_steps: int = 2
    t_shift: float = 12.5
    cfg_scale: float = 1.0
    cfg_video_scale: float = 4.0

    def __post_init__(self) -> None:
        for name in ("cfg_scale", "cfg_video_scale"):
            scale = getattr(self, name)
            if not math.isfinite(scale) or scale < 0:
                raise ValueError(f"{name} must be a finite float >= 0, got {scale!r}")

    @property
    def guided(self) -> bool:
        return self.cfg_scale != 1 or self.cfg_video_scale != 1


@dataclass
class TrunkPlan:
    """Video passes saved until the latest proprioceptive state arrives."""

    taps: list[tuple[PraxisModelOutput, PraxisModelOutput | None]]
    video: Tensor | None
    n_chunks: int
    seed: int
    settings: SamplerSettings


class WindowSampler:
    def __init__(self, model: PraxisForConditionalGeneration, settings: SamplerSettings) -> None:
        self.model = model
        self.settings = settings
        model.config.num_inference_steps = settings.num_steps
        model.config.timestep_shift = settings.t_shift
        model.config.action_guidance_scale = settings.cfg_scale
        model.config.video_guidance_scale = settings.cfg_video_scale

    def _action_noise(self, chunks: int, seed: int) -> Tensor:
        cfg = self.model.config
        shape = (1, chunks * cfg.latents_per_chunk, cfg.action_expert_config.action_size)
        return seeded_normal(shape, seed, ACTION_SALT).to(self.model.device, non_blocking=True)

    def _inputs(
        self, text: Tensor, text_uncond: Tensor | None, anchor: Tensor, cleans: list[Tensor], seed: int
    ) -> tuple[Tensor, Tensor | None, Tensor, Tensor | None, Tensor]:
        device, dtype = self.model.device, self.model.dtype
        # Runway draws noise in the patched channel order, including all context chunks.
        frames = (len(cleans) + 1) * self.model.config.latents_per_chunk
        shape = (1, anchor.shape[1], frames, *anchor.shape[-2:])
        noise = seeded_normal(shape, seed, VIDEO_SALT).to(device, non_blocking=True)
        clean = from_policy_latent(torch.cat(cleans, dim=2).to(device, dtype)) if cleans else None
        negative = text_uncond.to(device, dtype) if text_uncond is not None else None
        return (
            text.to(device, dtype),
            negative,
            from_policy_latent(anchor.to(device, dtype)),
            clean,
            from_policy_latent(noise),
        )

    @torch.no_grad()
    def sample_window_joint(
        self,
        text: Tensor,
        text_uncond: Tensor | None,
        anchor: Tensor,
        cleans: list[Tensor],
        proprio_all: Tensor,
        seed: int,
        skip_last_video: bool = False,
    ) -> tuple[Tensor | None, Tensor]:
        text, negative, anchor, clean, noise = self._inputs(text, text_uncond, anchor, cleans, seed)
        result = self.model.sample_actions(
            text_embeds=text,
            negative_text_embeds=negative,
            anchor_latents=anchor,
            clean_latents=clean,
            proprio=proprio_all.reshape(1, len(cleans) + 1, -1).to(self.model.device, torch.float32),
            video_noise=noise,
            action_noise=self._action_noise(len(cleans) + 1, seed),
            return_video=not skip_last_video,
        )
        video = to_policy_latent(result.video_latents) if result.video_latents is not None else None
        return video, result.actions

    @torch.no_grad()
    def plan_window_joint(
        self,
        text: Tensor,
        text_uncond: Tensor | None,
        anchor: Tensor,
        cleans: list[Tensor],
        seed: int,
        skip_last_video: bool = False,
    ) -> TrunkPlan:
        """Run just the video path while the previous action chunk is executing."""
        text, negative, anchor, clean, video = self._inputs(text, text_uncond, anchor, cleans, seed)
        chunks = len(cleans) + 1
        settings = self.settings
        steps = window_time_grid(settings.num_steps, settings.t_shift)
        taps = []
        for time, next_time in zip(steps[:-1], steps[1:], strict=True):
            decode = not skip_last_video or next_time > 0
            timestep = torch.full((1, chunks), time, dtype=self.model.dtype, device=anchor.device)
            args = (anchor, video.to(self.model.dtype), timestep, clean)
            cond = self.model.model(text, *args, decode=decode)
            guide_video = decode and settings.cfg_video_scale != 1
            guide_action = settings.cfg_scale != 1
            other = None
            if negative is not None and (guide_video or guide_action):
                other = self.model.model(negative, *args, decode=guide_video)
            if decode:
                velocity = cond.video_velocity.float()
                if guide_video and other is not None:
                    velocity = guidance_combine(velocity, other.video_velocity, settings.cfg_video_scale)
                video = video + (next_time - time) * velocity
            taps.append((cond, other if guide_action else None))
        last = (
            None if skip_last_video else to_policy_latent(video[:, :, -self.model.config.latents_per_chunk :])
        )
        return TrunkPlan(taps, last, chunks, seed, settings)

    @torch.no_grad()
    def finish_window_joint(self, plan: TrunkPlan, proprio_all: Tensor) -> tuple[Tensor | None, Tensor]:
        actions = self._action_noise(plan.n_chunks, plan.seed)
        proprio = proprio_all.reshape(1, plan.n_chunks, -1).to(actions.device, torch.float32)
        steps = window_time_grid(plan.settings.num_steps, plan.settings.t_shift)
        for (cond, other), time, next_time in zip(plan.taps, steps[:-1], steps[1:], strict=True):
            timestep = torch.full((1, plan.n_chunks), time, device=actions.device, dtype=torch.float32)
            velocity = self.model.action_expert(actions, timestep, proprio, cond).float()
            if other is not None:
                uncond = self.model.action_expert(actions, timestep, proprio, other)
                velocity = guidance_combine(velocity, uncond, plan.settings.cfg_scale)
            actions = actions + (next_time - time) * velocity
        return plan.video, actions[:, -self.model.config.latents_per_chunk :]
