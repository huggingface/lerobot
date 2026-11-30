# Copyright 2026 The LeRobot Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch import nn

from lerobot.policies.motubrain2.dit_cache import DiTCacheConfig
from lerobot.policies.motubrain2.training import flow_loss, sample_actions


class FlowProbe(nn.Module):
    """For zero clean data, x(t)/t is the exact velocity. Introduce a known per-head error."""

    def __init__(self, dims):
        super().__init__()
        self.dims = dims
        self.error = nn.Parameter(torch.tensor([2.0, 3.0]))
        self.calls = []

    def forward(self, video, action, caption, vt, at, **kwargs):
        self.calls.append((video.clone(), action.clone(), vt.clone(), at.clone(), kwargs))
        b = video.shape[0]
        vv = video / vt.view(b, 1, 1, 1, 1, 1) + self.error[0]
        av = action[..., : self.dims] / at.reshape(b, -1, 1).clamp_min(1e-8) + self.error[1]
        return vv, av


def test_flow_loss_masks_reduction_and_gradient():
    model = FlowProbe(2)
    video = torch.zeros(2, 2, 5, 1, 1, 1)
    actions = torch.zeros(2, 4, 2)
    actions[1] = 99
    text = torch.zeros(2, 1, 3)
    valid = torch.ones(2, 2, 5, dtype=torch.bool)
    valid[1, :, -2:] = False
    valid[1, 0, -1] = True
    mask = torch.zeros_like(actions, dtype=torch.bool)
    mask[0, :3, 0] = True
    args = {
        "prefix_frames": 3,
        "video_valid": valid,
        "action_mask": mask,
        "action_mask_concat": True,
        "video_weight": 2,
        "action_weight": 0.5,
    }
    losses, logs = flow_loss(model, video, actions, text, **args, reduction="none")
    mean, _ = flow_loss(model, video, actions, text, **args)
    # Video MSE includes the three clean slots in its denominator, action MSE counts valid dimensions.
    torch.testing.assert_close(losses, torch.tensor([4 * 0.4 * 2 + 9 * 0.5, 4 * 0.1 * 2]))
    torch.testing.assert_close(mean, losses.mean())
    assert logs == pytest.approx({"loss_video": 2, "loss_action": 2.25})
    mean.backward()
    torch.testing.assert_close(model.error.grad, torch.tensor([2.0, 1.5]))
    noisy, action, _, _, _ = model.calls[0]
    torch.testing.assert_close(noisy[:, :, :3], video[:, :, :3])
    assert action[..., :2][~mask].count_nonzero() == 0
    torch.testing.assert_close(action[..., 2:], mask.float())


def test_perceptual_flow_uses_clean_prediction_and_preserves_per_sample_loss():
    model = FlowProbe(1)
    video = torch.zeros(2, 2, 3, 1, 1, 1)
    actions = torch.zeros(2, 2, 1)
    valid = torch.tensor([[[True, True, False], [True, True, True]], [[True, False, False]] * 2])
    expected = valid.clone()
    expected[:, :, 0] = False

    def perceptual(prediction, target, mask):
        torch.testing.assert_close(mask, expected)
        torch.testing.assert_close(target, video)
        # t=0.5 and the velocity error is +2, so predicted x0 differs by -1.
        torch.testing.assert_close(prediction[mask], -torch.ones_like(prediction[mask]))
        error = (prediction - target).square().flatten(3).mean(-1)
        return {"lpips": error.masked_fill(~mask, 0).sum((1, 2))}

    kwargs = {
        "prefix_frames": 1,
        "action_mask": torch.ones_like(actions, dtype=torch.bool),
        "video_valid": valid,
        "video_weight": 0,
        "action_weight": 0,
        "rf_mu": 0,
        "rf_sigma": 0,
        "perceptual_loss": perceptual,
    }
    text = torch.zeros(2, 1, 1)
    per_sample, _ = flow_loss(model, video, actions, text, reduction="none", **kwargs)
    mean, _ = flow_loss(model, video, actions, text, **kwargs)
    torch.testing.assert_close(per_sample, torch.tensor([3.0, 0.0]))
    torch.testing.assert_close(mean, per_sample.mean())
    mean.backward()
    torch.testing.assert_close(model.error.grad, torch.tensor([1.5, 0.0]))


def test_training_noise_preserves_memory_and_rtc_conditions_only_the_prefix(monkeypatch):
    model = FlowProbe(1)
    video = torch.arange(1.0, 6).view(1, 1, 5, 1, 1, 1).expand(2, -1, -1, -1, -1, -1)
    action = torch.randn(2, 4, 1)
    monkeypatch.setattr(torch, "randint", lambda high, size, device: torch.tensor([[0], [2]], device=device))
    flow_loss(
        model,
        video,
        action,
        torch.ones(2, 1, 1),
        action_mask=torch.ones_like(action, dtype=torch.bool),
        prefix_frames=3,
        rtc_training_max_delay=2,
        action_mask_concat=True,
        cond_noise_prob=1.0,
        cond_noise_range=(0.4, 0.4),
    )
    noisy, inputs, _, action_time, _ = model.calls[0]
    torch.testing.assert_close(noisy[:, :, :2], video[:, :, :2])
    assert not torch.equal(noisy[:, :, 2], video[:, :, 2])
    assert (action_time[0] > 0).all()
    assert action_time[1, :2].count_nonzero() == 0
    torch.testing.assert_close(inputs[1, :2, :1], action[1, :2])
    assert (inputs[..., 1:] == 1).all()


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
