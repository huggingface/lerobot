# Copyright 2026 The LeRobot Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Joint video/action rectified flow on batched Motubrain 2.0 tokens."""

from collections.abc import Callable
from functools import partial

import torch
from einops import rearrange
from torch import Tensor, nn

from .dit_cache import DiTCache, DiTCacheConfig
from .rtc import blend_prefix, prepare_rtc


def _model_action(action: Tensor, mask: Tensor, concat: bool) -> Tensor:
    return torch.cat((action, mask.to(action.dtype)), dim=-1) if concat else action


def _frame_layout(prefixes, future_frames):
    """Index tokens by camera and frame so AdaLN projects once per actual frame."""
    device = prefixes[0].device
    sizes, observed = [], []
    for clip in prefixes:
        prefix, height, width = clip.shape[1:4]
        frames = prefix + future_frames
        sizes.extend([height * width] * frames)
        observed.extend([True] * prefix + [False] * future_frames)
    frame_ids = torch.arange(len(sizes), device=device).repeat_interleave(
        torch.tensor(sizes, device=device), output_size=sum(sizes)
    )
    return frame_ids, torch.tensor(observed, device=device)


def flow_loss(
    dit: nn.Module,
    video: Tensor,
    actions: Tensor,
    text: Tensor,
    *,
    action_mask: Tensor,
    prefix_frames: int,
    text_mask=None,
    action_conditions=None,
    view_ids=None,
    video_valid=None,
    video_frame_positions=None,
    reduction="mean",
    rf_mu=0.0,
    rf_sigma=1.0,
    action_rf_mu=None,
    video_weight=2.0,
    action_weight=1.0,
    cond_noise_prob=0.0,
    cond_noise_range=(0.0, 0.0),
    rtc_training_max_delay=0,
    action_mask_concat=False,
    perceptual_loss: Callable[[Tensor, Tensor, Tensor], dict[str, Tensor]] | None = None,
):
    """Compute LeRobot's scalar or per-example flow loss from clean latents and model-space actions.

    Video has shape [batch, view, time, height, width, patch_features]. Sparse history and the current
    observation occupy its first prefix_frames slots. Per-dimension action validity includes padding.
    """
    if reduction not in ("mean", "none"):
        raise ValueError(f"Unsupported Motubrain 2.0 loss reduction {reduction!r}")
    if video.ndim != 6 or not 1 <= prefix_frames <= video.shape[2]:
        raise ValueError("Expected video [B,V,T,H,W,C] with a nonempty conditioning prefix")
    b, v, t = video.shape[:3]
    if actions.ndim != 3 or actions.shape != action_mask.shape or actions.shape[0] != b:
        raise ValueError("actions and action_mask must both have shape [B,H,D]")
    if not 0 <= rtc_training_max_delay < actions.shape[1]:
        raise ValueError("rtc_training_max_delay must be nonnegative and shorter than the action chunk")

    device = video.device
    action_mask = action_mask.to(device=device, dtype=torch.bool)
    video = video.float()
    actions = actions.to(video).masked_fill(~action_mask, 0)
    video_time = (torch.randn(b, device=device) * rf_sigma + rf_mu).sigmoid()
    action_mu = rf_mu if action_rf_mu is None else action_rf_mu
    action_time = (torch.randn(b, device=device) * rf_sigma + action_mu).sigmoid()

    future = torch.arange(t, device=device) >= prefix_frames
    noise = torch.randn_like(video)
    noisy_video = torch.lerp(video, noise, (video_time[:, None] * future)[:, None, :, None, None, None])
    if cond_noise_prob:
        low, high = cond_noise_range
        if not 0 <= cond_noise_prob <= 1 or not 0 <= low <= high <= 1:
            raise ValueError("Conditional video noise probability and range must lie in [0,1]")
        use_noise = torch.rand(b, device=device) < cond_noise_prob
        amount = torch.empty(b, device=device).uniform_(low, high) * use_noise
        current = prefix_frames - 1
        noisy_video[:, :, current] = torch.lerp(
            video[:, :, current], noise[:, :, current], amount[:, None, None, None, None]
        )

    action_noise = torch.randn_like(actions).masked_fill(~action_mask, 0)
    action_valid = action_mask
    if rtc_training_max_delay:
        delays = torch.randint(rtc_training_max_delay + 1, (b, 1), device=device)
        suffix = torch.arange(actions.shape[1], device=device) >= delays
        action_time = action_time[:, None] * suffix
        action_valid = action_mask & suffix.unsqueeze(-1)
    noisy_action = torch.lerp(actions, action_noise, action_time.reshape(b, -1, 1))
    model_video_time = video_time
    frame_args = {}
    if getattr(getattr(dit, "config", None), "zero_condition_time", False) is True:
        ids, observed = _frame_layout(video[:, :, :prefix_frames].unbind(1), t - prefix_frames)
        frame_args["video_frame_ids"] = ids
        model_video_time = video_time[:, None].expand(-1, len(observed)).masked_fill(observed, 0)
    pred_video, pred_action = dit(
        noisy_video,
        _model_action(noisy_action, action_mask, action_mask_concat),
        text,
        model_video_time,
        action_time,
        caption_mask=text_mask,
        action_conditions=action_conditions,
        view_ids=view_ids,
        video_frame_positions=video_frame_positions,
        **frame_args,
    )
    frame_mask = future
    if video_valid is not None:
        if video_valid.shape == (b, t):
            video_valid = video_valid[:, None, :]
        if video_valid.shape not in ((b, v, t), (b, 1, t)):
            raise ValueError("video_valid must have shape [B,T] or [B,V,T]")
        frame_mask = future & video_valid.to(device=device, dtype=torch.bool)
    # The video objective averages over the full trajectory, including zero-weight conditioning slots.
    err = (pred_video.float() - (noise - video)).square()
    loss_video = err.masked_fill(~frame_mask[..., None, None, None], 0).flatten(1).mean(1) * video_weight
    err = (pred_action.float() - (action_noise - actions)).square().masked_fill(~action_valid, 0)
    loss_action = err.sum((1, 2)) / action_valid.sum((1, 2)).clamp_min(1) * action_weight
    loss = loss_video + loss_action
    metrics = {
        "loss_video": loss_video.detach().mean().item(),
        "loss_action": loss_action.detach().mean().item(),
    }
    if perceptual_loss is not None:
        clean = noisy_video - video_time.view(b, 1, 1, 1, 1, 1) * pred_video.float()
        for name, term in perceptual_loss(clean, video.detach(), frame_mask.expand(b, v, t)).items():
            loss = loss + term
            metrics[f"loss_{name}"] = term.detach().mean().item()
    return (loss.mean() if reduction == "mean" else loss), metrics


def _initial_video(prefix, future, patch_size, generator):
    b, v, _, h, w, features = prefix.shape
    p = patch_size
    if p < 1 or features % (p * p):
        raise ValueError("Video patch features must be divisible by patch_size squared")
    # Draw noise per view before patchifying, including the current frame, to reproduce the seed sequence.
    raw_shape = (features // (p * p), 1 + future, h * p, w * p)
    noise = torch.stack(
        [
            torch.randn(raw_shape, device=prefix.device, dtype=torch.float32, generator=generator)
            for _ in range(b * v)
        ]
    )
    patches = rearrange(noise, "(b v) c t (h p) (w q) -> b v t h w (p q c)", b=b, p=p, q=p)
    return torch.cat((prefix, patches[:, :, 1:]), dim=2)


def _pack_views(prefixes, future, view_ids, rope_mode, generator):
    """Pack independent camera grids in profile order, drawing only the current/future noise."""
    videos, positions, observed, query, ids = [], [], [], [], []
    top = left = 0
    for index, prefix in enumerate(prefixes):
        b, t, h, w, c = prefix.shape
        device = prefix.device
        times, rows, cols = torch.meshgrid(
            torch.arange(t + future, device=device),
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        positions.append(torch.stack((times, rows + top, cols + left), dim=-1).reshape(-1, 3))
        if rope_mode == "hw_offset":
            top += h
            left += w
        observed.append(times.flatten() < t)
        query.append(times.flatten() >= t - 1)
        noise = torch.randn((b, c, (1 + future) * h * w), device=device, generator=generator)
        clean = prefix.float().flatten(1, 3)
        videos.append(torch.cat((clean, noise.transpose(1, 2)[:, h * w :]), dim=1))
        if view_ids is not None:
            ids.append(view_ids[index].expand(times.numel()))
    return (
        torch.cat(videos, dim=1),
        torch.cat(positions),
        torch.cat(observed),
        torch.cat(query).nonzero().flatten(),
        torch.cat(ids) if ids else None,
    )


def _grid(steps, shift, device):
    if shift <= 0:
        raise ValueError("Diffusion timeshifts must be positive")
    t = torch.linspace(1, 0, steps + 1, dtype=torch.float32, device="cpu").double()
    return (shift * t / (1 + (shift - 1) * t)).to(device=device, dtype=torch.bfloat16)


def _step(x, velocity, t, s, sampler, generator, *, noise=None, uniform_steps=None):
    if uniform_steps is not None:
        return x - velocity.float() / uniform_steps
    if sampler == "euler":
        return x + (s - t).float() * velocity.float()
    # Consistency sampling predicts x0, then draws fresh noise at the next level of the grid.
    clean = x - t.float() * velocity.float()
    if noise is None:
        noise = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=generator)
    return (1 - s.float()) * clean + s.float() * noise


@torch.no_grad()
def sample_actions(
    dit: nn.Module,
    video_prefix: Tensor | list[Tensor],
    text: Tensor,
    *,
    action_mask: Tensor,
    future_frames: int,
    action_noise: Tensor | None = None,
    text_mask=None,
    action_conditions=None,
    view_ids=None,
    video_frame_positions=None,
    sampler="euler",
    steps=None,
    video_shift=6.0,
    action_shift=1.0,
    seed=None,
    generator=None,
    prev_chunk_left_over=None,
    inference_delay=0,
    execution_horizon=None,
    rtc_config=None,
    rtc_training_max_delay=0,
    action_mask_concat=False,
    cfg_scale=None,
    video_steps=None,
    patch_size=1,
    return_video: bool = False,
    reference_rtc: bool = False,
    dit_cache: DiTCacheConfig | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Sample model actions and optionally return the packed current/future video tokens."""
    if steps is None:
        steps = 30 if sampler == "euler" else 4
    if sampler not in ("euler", "cm4", "cm") or steps <= 0:
        raise ValueError("Expected an Euler or consistency sampler with a positive step count")
    packed = isinstance(video_prefix, list)
    if packed:
        if not video_prefix or any(clip.ndim != 5 or clip.shape[1] == 0 for clip in video_prefix):
            raise ValueError("Expected a nonempty list of [B,T,H,W,C] camera prefixes")
        first = video_prefix[0]
    else:
        first = video_prefix
    if future_frames < 0 or not packed and (first.ndim != 6 or first.shape[2] == 0):
        raise ValueError("Expected a nonempty video prefix [B,V,T,H,W,C] and nonnegative future_frames")
    if action_mask.ndim != 3 or action_mask.shape[0] != first.shape[0]:
        raise ValueError("action_mask must have shape [B,H,D]")
    b, h, d = action_mask.shape
    if action_noise is not None and (action_noise.shape != (b, d, h) or not action_noise.is_floating_point()):
        raise ValueError(f"Expected floating-point model action noise with shape {(b, d, h)}")
    if video_steps is None:
        video_steps = steps
    if not 0 <= video_steps <= steps:
        raise ValueError("video_steps must lie between 0 and steps")
    device = first.device
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    vg, ag = _grid(steps, video_shift, device), _grid(steps, action_shift, device)
    uniform_steps = None
    frame_conditioned = getattr(getattr(dit, "config", None), "zero_condition_time", False) is True
    if packed and not frame_conditioned and sampler == "euler" and video_shift == action_shift == 1:
        uniform_steps = steps
        vg = ag = torch.tensor([1 - i / steps for i in range(steps + 1)], device=device)
    packed_kwargs = {}
    frame_observed = None
    if frame_conditioned:
        prefixes = video_prefix if packed else first.unbind(1)
        packed_kwargs["video_frame_ids"], frame_observed = _frame_layout(prefixes, future_frames)
    if packed:
        video, positions, observed, query, view_ids = _pack_views(
            video_prefix, future_frames, view_ids, dit.config.multiview_rope_mode, generator
        )
        prefix = video[:, observed]
        packed_kwargs["video_positions"] = positions
    else:
        prefix = first.float()
        video = _initial_video(prefix, future_frames, patch_size, generator)
    action_mask = action_mask.to(device=device, dtype=torch.bool)
    # Keep the RNG sequence for later video/action steps even when callers supply initial action noise.
    action = torch.randn((b, d, h), device=device, dtype=torch.float32, generator=generator)
    if action_noise is not None:
        action.copy_(action_noise)
    action = action.transpose(1, 2)
    previous, weights, locked = prepare_rtc(
        action,
        prev_chunk_left_over,
        inference_delay=inference_delay,
        execution_horizon=execution_horizon,
        config=rtc_config,
        training_max_delay=rtc_training_max_delay,
        reference_rtc=reference_rtc,
    )
    action = blend_prefix(action, previous, weights).masked_fill(~action_mask, 0)
    model_kwargs = {
        "caption_mask": text_mask,
        "action_conditions": action_conditions,
        "view_ids": view_ids,
        "video_frame_positions": video_frame_positions,
        **packed_kwargs,
    }
    cache = DiTCache(dit_cache) if dit_cache is not None and dit_cache.threshold is not None else None

    def predict(inputs: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
        vv, av = dit(*inputs, **model_kwargs)
        if cfg_scale is not None and cfg_scale != 1:
            vv0, av0 = dit(*inputs, **model_kwargs, force_drop_ids=True)
            vv, av = vv0 + cfg_scale * (vv - vv0), av0 + cfg_scale * (av - av0)
        return vv, av

    for i in range(steps):
        video_time = (vg[i] if i < video_steps else vg[0]).expand(b)
        if frame_observed is not None:
            video_time = video_time[:, None].expand(-1, len(frame_observed)).masked_fill(frame_observed, 0)
        action_time = ag[i].expand(b)
        if locked:
            action_time = action_time[:, None].expand(b, h).clone()
            action_time[:, :locked] = 0
        inputs = (
            video,
            _model_action(action, action_mask, action_mask_concat),
            text,
            video_time,
            action_time,
        )
        if cache is None:
            vv, av = predict(inputs)
        else:
            vv, av = cache.step(i, ag[i], partial(predict, inputs), skip_video=i >= video_steps)
        action = _step(
            action.transpose(1, 2),
            av.transpose(1, 2),
            ag[i],
            ag[i + 1],
            sampler,
            generator,
            uniform_steps=uniform_steps,
        )
        action = blend_prefix(action.transpose(1, 2), previous, weights).masked_fill(~action_mask, 0)
        if i < video_steps:
            if packed:
                noise = None
                if sampler != "euler":
                    noise = torch.zeros_like(video)
                    noise[:, query] = torch.randn(
                        (b, len(query), video.shape[-1]), device=device, generator=generator
                    )
                video = _step(
                    video, vv, vg[i], vg[i + 1], sampler, generator, noise=noise, uniform_steps=uniform_steps
                )
                video[:, observed] = prefix
            else:
                video = _step(video, vv, vg[i], vg[i + 1], sampler, generator)
                video[:, :, : prefix.shape[2]] = prefix
    if cache is not None:
        cache.log_stats()
    if return_video:
        if packed:
            tokens = video if len(query) == video.shape[1] else video.index_select(1, query)
        else:
            tokens = video[:, :, prefix.shape[2] - 1 :].flatten(1, 4)
        return action, tokens
    return action
