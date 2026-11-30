# Copyright 2026 The LeRobot Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from lerobot.policies.motubrain2.perceptual import VideoPerceptualLoss


class FrameDecoder(nn.Module):
    dtype = torch.float32
    config = SimpleNamespace(latents_mean=[0.0] * 3, latents_std=[1.0] * 3)

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def decode(self, z, *, return_dict):
        assert z.shape[:3] == (1, 3, 1)
        return (self.scale * z,)


class FrameFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))
        self.register_buffer("_resnet_mean", torch.full((1, 1, 3, 1, 1), 0.25))
        self.register_buffer("_resnet_std", torch.full((1, 1, 3, 1, 1), 0.5))
        self.patch_embed = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1), nn.Unflatten(1, (1, 3)))

    def forward(self, images):
        rgb = (images - self._resnet_mean) / self._resnet_std
        tokens = self.patch_embed(rgb.flatten(0, 1)).unsqueeze(0)
        camera = torch.ones_like(tokens)
        return [torch.cat((camera, self.scale * tokens), dim=2), None], 1


def test_decode_reverses_patch_packing_and_channel_normalization():
    vae = FrameDecoder()
    vae.config = SimpleNamespace(latents_mean=[0.125, 0.25, -0.375], latents_std=[0.5, 1.0, 2.0])
    metric = VideoPerceptualLoss(
        vae, None, None, patch_size=2, weights={}, stats_dtype=torch.float32, frame_ratio=1.0
    )
    rgb = torch.linspace(-0.25, 0.25, 2 * 3 * 4 * 6).reshape(2, 3, 4, 6)
    patches = torch.cat([rgb[:, :, i::2, j::2] for i in range(2) for j in range(2)], dim=1)
    result = metric._decode(patches.permute(0, 2, 3, 1))
    expected = rgb * torch.tensor(vae.config.latents_std)[None, :, None, None]
    expected = expected + torch.tensor(vae.config.latents_mean)[None, :, None, None]
    torch.testing.assert_close(result, expected)


def test_weighted_perceptual_terms_exclude_padding_and_freeze_reference():
    metric = VideoPerceptualLoss(
        FrameDecoder(),
        nn.MSELoss(),
        FrameFeatures(),
        weights={"lpips": 2, "vggt": 3, "dino_patch": 4},
        patch_size=1,
        stats_dtype=torch.float32,
        frame_ratio=1.0,
    )
    prediction = torch.zeros(2, 2, 3, 1, 1, 3)
    prediction[..., 0] = torch.tensor([0.0, 0.25, 0.5]).reshape(1, 1, 3, 1, 1)
    valid = torch.tensor([[[False, True, False], [False, True, True]], [[False] * 3] * 2])
    target = torch.zeros_like(prediction).requires_grad_()
    scores = metric(prediction.requires_grad_(), target, valid)

    lpips, geometry = [], []
    for view, mask in zip(prediction[0], valid[0], strict=True):
        rgb = view[mask].flatten(1)
        lpips.append(rgb.square().mean())
        geometry.append((1 - F.cosine_similarity(rgb + 0.5, torch.ones_like(rgb))).mean())
    for key, want in (
        ("lpips", 2 * sum(lpips) / 2),
        ("vggt", 3 * sum(geometry) / 2),
        ("dino_patch", 4 * sum(geometry) / 2),
    ):
        torch.testing.assert_close(scores[key], torch.stack((want, want.new_zeros(()))))
    # Running only the DINO patch encoder must match the patch tap from the full VGGT forward.
    metric.weights = {"dino_patch": 4}
    with torch.no_grad(), patch.object(metric.aggregator, "forward", side_effect=AssertionError):
        torch.testing.assert_close(metric(prediction, target, valid)["dino_patch"], scores["dino_patch"])
    sum(scores.values()).sum().backward()
    assert prediction.grad[valid].abs().sum() > 0
    assert torch.count_nonzero(prediction.grad[~valid]) == 0
    assert target.grad is None
    assert all(not p.requires_grad and p.grad is None for p in metric.parameters())
