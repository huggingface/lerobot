# Copyright 2026 The LeRobot Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lerobot.policies.motubrain2.dit_cache import DiTCacheConfig
from lerobot.policies.motubrain2.sampling import sample_actions


@pytest.mark.parametrize("sampler", ["euler", "cm4"])
@pytest.mark.parametrize("supply_noise", [False, True])
def test_sampler_matches_seeded_video_action_trajectory(sampler, supply_noise):
    """Use an independent CTHW reference to catch action/video noise order and patch-layout changes."""
    steps, seed, horizon, dims = 4, 17, 3, 2
    prefix = torch.arange(12.0).reshape(1, 1, 3, 1, 1, 4)
    text = torch.ones(1, 1, 2)
    mask = torch.ones(1, horizon, dims, dtype=torch.bool)
    mask[:, 1, 0] = False
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randn(1, 2, 2, 2, generator=gen)
    future = raw[:, 1:].permute(1, 2, 3, 0).reshape(1, 1, 1, 1, 1, 4)
    video = torch.cat((prefix, future), dim=2)
    action = torch.randn(dims, horizon, generator=gen)
    noise = None
    if supply_noise:
        noise = torch.arange(dims * horizon, dtype=torch.float32).reshape(1, dims, horizon)
        action = noise[0]
    action = action.masked_fill(~mask[0].T, 0)
    grid = torch.linspace(1, 0, steps + 1).bfloat16()
    inputs = []
    for t, s in zip(grid[:-1], grid[1:], strict=True):
        inputs.append((video.clone(), action.T.clone()))
        vv, av = 2 * video, 3 * action
        if sampler == "euler":
            video = video + (s - t).float() * vv
            action = action + (s - t).float() * av
        else:
            action = (1 - s.float()) * (action - t.float() * av) + s.float() * torch.randn(
                dims, horizon, generator=gen
            )
            video = (1 - s.float()) * (video - t.float() * vv) + s.float() * torch.randn(
                video.shape, generator=gen
            )
        video[:, :, :3] = prefix
        action = action.masked_fill(~mask[0].T, 0)

    def predict(v, a, caption, vt, at, **kwargs):
        expected_v, expected_a = inputs.pop(0)
        torch.testing.assert_close(v, expected_v)
        torch.testing.assert_close(a[0, :, :dims], expected_a)
        torch.testing.assert_close(a[..., dims:], mask.float())
        return 2 * v, 3 * a[..., :dims]

    sampled = sample_actions(
        predict,
        prefix,
        text,
        action_mask=mask,
        action_noise=noise,
        future_frames=1,
        sampler=sampler,
        steps=steps,
        video_shift=1,
        seed=seed,
        action_mask_concat=True,
        patch_size=2,
    )
    assert not inputs
    torch.testing.assert_close(sampled[0], action.T)


@pytest.mark.parametrize("video_steps", [0, 1])
def test_video_solver_can_stop_while_action_denoising_continues(video_steps):
    observed = []

    def predict(v, a, text, vt, at, **kwargs):
        observed.append((v.clone(), vt.item(), at.item()))
        return torch.ones_like(v), torch.zeros_like(a)

    sample_actions(
        predict,
        torch.ones(1, 1, 1, 1, 1, 1),
        torch.zeros(1, 1, 1),
        action_mask=torch.ones(1, 2, 1, dtype=torch.bool),
        future_frames=1,
        steps=3,
        video_steps=video_steps,
        video_shift=1,
        seed=17,
    )
    initial, after_one, last = observed
    torch.testing.assert_close(after_one[0], last[0])
    assert after_one[1] == last[1] == 1.0
    assert initial[2] > after_one[2] > last[2]
    assert torch.equal(initial[0], after_one[0]) == (video_steps == 0)


@pytest.mark.parametrize(("video_steps", "expected_forwards"), [(4, 6), (0, 8)])
def test_dit_cache_uses_guided_velocities_and_unlocked_action_time(video_steps, expected_forwards):
    calls = []

    def predict(v, a, text, vt, at, *, force_drop_ids=False, **kwargs):
        # The first RTC waypoint stays clean. Match affine extrapolation only on the action time grid.
        assert at[0, 0] == 0
        t = at[0, -1].float()
        calls.append(force_drop_ids)
        velocity = 1 + 2 * t + int(force_drop_ids)
        # The frozen video predicts a constant direction, but the action changes direction each step.
        direction = -1 if video_steps == 0 and round(t.item() * 4) % 2 == 0 else 1
        return torch.ones_like(v) * velocity, torch.ones_like(a) * velocity * direction

    kwargs = {
        "steps": 4,
        "sampler": "cm4",
        "video_shift": 6,
        "video_steps": video_steps,
        "cfg_scale": 1.5,
        "action_mask": torch.ones(1, 2, 1, dtype=torch.bool),
        "future_frames": 1,
        "prev_chunk_left_over": torch.tensor([[[7.0]]]),
        "inference_delay": 1,
        "reference_rtc": True,
        "seed": 42,
        "return_video": True,
    }
    prefix, text = torch.zeros(1, 1, 1, 1, 1, 1), torch.zeros(1, 1, 1)
    uncached = sample_actions(predict, prefix, text, **kwargs)
    assert calls == [False, True] * 4
    calls.clear()
    cached = sample_actions(
        predict, prefix, text, **kwargs, dit_cache=DiTCacheConfig(threshold=0.95, damping=1.0)
    )
    assert calls == [False, True] * (expected_forwards // 2)
    torch.testing.assert_close(cached, uncached, atol=0, rtol=0)
    assert cached[0][0, 0, 0] == 7
