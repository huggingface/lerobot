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

from unittest.mock import patch

import pytest
import torch

from .tiny_model import (
    TILE,
    FakeAutoencoder,
    fake_observation,
    fake_so101_observation,
    make_tiny_policy,
    make_tiny_so101_policy,
)


class BufferingEncode:
    """CPU stand-in for the fused streaming encode."""

    def __init__(self, vae: FakeAutoencoder):
        self.vae = vae
        self.frames: list[torch.Tensor] = []

    def add(self, frames: torch.Tensor) -> None:
        self.frames.append(frames)

    def latent(self) -> torch.Tensor:
        return self.vae.encode(torch.cat(self.frames, dim=2))


@pytest.mark.parametrize("context_chunks,action_guidance", [(1, 1.0), (2, 3.0)])
def test_precompute_matches_queued_actions(context_chunks, action_guidance) -> None:
    pytest.importorskip("transformers")
    image_shape = (3, *TILE)
    policy = make_tiny_policy(
        image_shape=image_shape, max_context_chunks=context_chunks, cfg_scale=action_guidance
    )
    observations = [fake_observation(tick, image_shape=image_shape) for tick in range(70)]
    expected = [policy.select_action(obs) for obs in observations]

    policy.reset()
    policy.config.precompute_context = True
    with (
        patch.object(
            policy.vae, "stream_encode", side_effect=lambda: BufferingEncode(policy.vae), create=True
        ),
        patch.object(
            policy.sampler, "finish_window_joint", wraps=policy.sampler.finish_window_joint
        ) as finish,
    ):
        actual = [policy.select_action(obs) for obs in observations]
    assert finish.call_count == 3
    torch.testing.assert_close(torch.stack(actual), torch.stack(expected), rtol=0, atol=0)


@pytest.mark.parametrize("return_prediction", [False, True])
def test_precompute_skips_the_last_video_unless_it_returns_the_prediction(return_prediction) -> None:
    """The plan skips the last step's video as the sampler at refill does: only `return_prediction` reads it.

    The commands and the predicted frames are those of the policy without the precompute.
    """
    pytest.importorskip("transformers")
    image_shape = (3, *TILE)
    policy = make_tiny_policy(image_shape=image_shape, return_prediction=return_prediction)
    observations = [fake_observation(tick, image_shape=image_shape) for tick in range(46)]
    expected = [policy.select_action(obs) for obs in observations]

    policy.reset()
    policy.config.precompute_context = True
    skips: list[bool | None] = []
    plan = policy.sampler.plan_window_joint

    def spy(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        out = plan(*args, **kwargs)
        skips.append(out.video is None)
        return out

    with (
        patch.object(
            policy.vae, "stream_encode", side_effect=lambda: BufferingEncode(policy.vae), create=True
        ),
        patch.object(policy.sampler, "plan_window_joint", side_effect=spy),
        patch.object(
            policy.sampler, "finish_window_joint", wraps=policy.sampler.finish_window_joint
        ) as finish,
    ):
        actual = [policy.select_action(obs) for obs in observations]
    assert finish.call_count == 2
    assert skips == [not return_prediction] * 2
    for got, want in zip(actual, expected, strict=True):
        if not return_prediction:
            torch.testing.assert_close(got, want, rtol=0, atol=0)
            continue
        torch.testing.assert_close(got["action"], want["action"], rtol=0, atol=0)
        assert got["prediction"]["observation"].keys() == want["prediction"]["observation"].keys()
        for key, frames in want["prediction"]["observation"].items():
            assert torch.equal(got["prediction"]["observation"][key], frames)


def test_precompute_discards_a_plan_for_a_different_instruction() -> None:
    pytest.importorskip("transformers")
    image_shape = (3, *TILE)
    policy = make_tiny_policy(image_shape=image_shape)
    observations = [fake_observation(tick, image_shape=image_shape) for tick in range(22)]
    observations[-1]["task"] = ["Move the red cube to the left."]
    expected = [policy.select_action(obs) for obs in observations][-1]

    policy.reset()
    policy.config.precompute_context = True
    with (
        patch.object(
            policy.vae, "stream_encode", side_effect=lambda: BufferingEncode(policy.vae), create=True
        ),
        patch.object(
            policy.sampler, "finish_window_joint", wraps=policy.sampler.finish_window_joint
        ) as finish,
    ):
        for obs in observations[:-1]:
            policy.select_action(obs)
        assert policy.sessions()[0].precompute is not None
        actual = policy.select_action(observations[-1])
    finish.assert_not_called()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("n_views", [1, 2])
def test_so101_precompute_matches_queued_outputs(n_views: int) -> None:
    pytest.importorskip("transformers")
    image_shape = (3, 32, 416)  # A small tile that the SO-101 canvas leaves unchanged.
    policy = make_tiny_so101_policy(n_views=n_views, image_shape=image_shape, return_prediction=True)
    observations = [
        fake_so101_observation(tick, n_views=n_views, image_shape=image_shape) for tick in range(22)
    ]
    expected = [policy.select_action(obs) for obs in observations]

    policy.reset()
    policy.config.precompute_context = True
    with (
        patch.object(
            policy.vae, "stream_encode", side_effect=lambda: BufferingEncode(policy.vae), create=True
        ),
        patch.object(
            policy.sampler, "finish_window_joint", wraps=policy.sampler.finish_window_joint
        ) as finish,
    ):
        actual = [policy.select_action(obs) for obs in observations]

    finish.assert_called_once()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_wan_streams_keep_independent_camera_history() -> None:
    """Two interleaved streams must match independent whole-window VAE calls."""
    from lerobot.policies.praxis.praxis_core.vae import Autoencoder

    wan = pytest.importorskip("diffusers").AutoencoderKLWan(
        base_dim=8,
        decoder_base_dim=8,
        z_dim=4,
        in_channels=12,
        out_channels=12,
        is_residual=True,
        patch_size=2,
        scale_factor_spatial=16,
        latents_mean=[0.1] * 4,
        latents_std=[0.5] * 4,
    )
    vae = Autoencoder(wan.eval())
    frames = torch.randint(0, 256, (2, 1, 3, 9, 32, 64), dtype=torch.uint8)
    streams = [vae.stream_encode(), vae.stream_encode()]
    for chunk in frames.split(3, dim=3):
        for stream, clip in zip(streams, chunk, strict=True):
            stream.add(clip)
    for stream, clip in zip(streams, frames, strict=True):
        expected = vae.encode(clip)
        torch.testing.assert_close(stream.latent(), expected)
        assert vae.decode(expected).shape == (9, 3, 32, 64)
