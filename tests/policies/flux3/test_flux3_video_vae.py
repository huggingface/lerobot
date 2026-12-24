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
"""The attention of the video VAE."""

import itertools
import math
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from lerobot.policies.flux3.f3 import neighborhood, video_vae
from lerobot.policies.flux3.f3.neighborhood import neighborhood_attention
from lerobot.policies.flux3.f3.runtime import random_init_
from lerobot.policies.flux3.f3.video_vae import Natten3D, VideoVAE, ViTNormInference, ViTNormInferenceParams

# The keys each query of one axis attends to, measured on NATTEN 0.21.7:
# (axis size, window, causal) -> keys.
NATTEN_WINDOWS = {
    (6, 4, False): [[0, 1, 2, 3]] * 3 + [[1, 2, 3, 4]] + [[2, 3, 4, 5]] * 2,
    (6, 4, True): [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]],
    (6, 3, True): [[0], [0, 1], [0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]],
}


@pytest.mark.parametrize(("size", "kernel", "causal"), list(NATTEN_WINDOWS))
def test_windows_match_natten(size, kernel, causal):
    # Zero queries attend uniformly, so one-hot values show which keys each query sees.
    q = torch.zeros(1, size, 1, size)
    v = torch.eye(size).reshape(1, size, 1, size)
    out = neighborhood_attention(q, torch.randn(1, size, 1, size), v, [kernel], [causal])[0, :, 0]
    expected = torch.zeros(size, size)
    for query, keys in enumerate(NATTEN_WINDOWS[(size, kernel, causal)]):
        expected[query, keys] = 1 / len(keys)
    torch.testing.assert_close(out, expected)


def test_window_longer_than_its_axis_raises():
    q = torch.zeros(1, 4, 1, 8)
    with pytest.raises(ValueError, match="needs at least 5 positions"):
        neighborhood_attention(q, q, q, [5], [False])


def _reference(q, k, v, kernel_size, is_causal):
    """Softmax attention of each query over the product of its per-axis windows, one query at a time."""
    spatial = q.shape[1:-2]
    out = torch.empty(q.shape, dtype=torch.float64)
    for position in itertools.product(*map(range, spatial)):
        axes = []
        for i, size, kernel, causal in zip(position, spatial, kernel_size, is_causal, strict=True):
            start = min(max(i - (kernel - 1 if causal else kernel // 2), 0), size - kernel)
            axes.append([j for j in range(start, start + kernel) if not causal or j <= i])
        keys = torch.stack([k[(slice(None), *j)] for j in itertools.product(*axes)], -2).double()
        values = torch.stack([v[(slice(None), *j)] for j in itertools.product(*axes)], -2).double()
        query = q[(slice(None), *position)].double().unsqueeze(-1)
        weights = ((keys @ query).squeeze(-1) * q.shape[-1] ** -0.5).softmax(-1)
        out[(slice(None), *position)] = (weights.unsqueeze(-2) @ values).squeeze(-2)
    return out


def test_matches_reference(monkeypatch):
    # Two causal axes, in chunks that may gather the keys of three queries, so they also end within a row.
    spatial, kernel_size, is_causal = (5, 4, 4), (5, 3, 3), (True, True, False)
    target = 3 * 2 * 2 * 8 * math.prod(kernel_size)  # queries x batch x heads x head_dim x window
    gathered, gather = [], neighborhood._neighbors

    def recorded(x, windows):
        keys = gather(x, windows)
        gathered.append(keys.numel())
        return keys

    monkeypatch.setattr(neighborhood, "_neighbors", recorded)
    monkeypatch.setattr(neighborhood, "_NEIGHBORHOOD_CHUNK_ELEMENTS", target)
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 2, *spatial, 2, 8).unbind(0)
    out = neighborhood_attention(q, k, v, kernel_size, is_causal)
    assert max(gathered) == target
    torch.testing.assert_close(out, _reference(q, k, v, kernel_size, is_causal).float())


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")),
    ],
)
def test_computes_in_float32_under_autocast(device):
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 1, 4, 5, 6, 2, 16, device=device).unbind(0)
    expected = neighborhood_attention(q, k, v, [3, 3, 3], [True, False, False])
    with torch.autocast(device, dtype=torch.bfloat16):
        out = neighborhood_attention(q, k, v, [3, 3, 3], [True, False, False])
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not (video_vae._natten_kernels and torch.cuda.is_available()), reason="needs NATTEN and CUDA"
)
@pytest.mark.parametrize(
    ("spatial", "kernel_size", "is_causal"),
    [((7, 9), (5, 5), (False, False)), ((6, 7, 9), (5, 5, 5), (True, False, False))],
)
def test_matches_natten(spatial, kernel_size, is_causal):
    # The VAE's windows against NATTEN's own kernels, so a NATTEN upgrade that changes them shows here.
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 1, *spatial, 4, 64, device="cuda").unbind(0)
    na = video_vae.na2d if len(spatial) == 2 else video_vae.na3d
    expected = na(q, k, v, kernel_size=kernel_size, is_causal=is_causal)
    out = neighborhood_attention(q, k, v, kernel_size, is_causal)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


def test_computes_bfloat16_inputs_in_float32():
    # The VAE runs in bfloat16, and bfloat16 products would round the logits.
    torch.manual_seed(0)
    q, k, v = (4 * torch.randn(3, 1, 4, 5, 6, 2, 16)).bfloat16().unbind(0)
    out = neighborhood_attention(q, k, v, [3, 3, 3], [True, False, False])
    expected = neighborhood_attention(q.float(), k.float(), v.float(), [3, 3, 3], [True, False, False])
    torch.testing.assert_close(out, expected.bfloat16(), rtol=0, atol=0)


class _CudaTensor(torch.Tensor):
    """A CPU tensor that says it is on a CUDA device, so that the test below needs no GPU."""

    is_cuda = True


def test_natten_kernels_get_the_window(monkeypatch):
    calls = []

    def kernel(name, q, k, v, *, kernel_size, is_causal):  # stands in for NATTEN's na2d and na3d
        calls.append((name, q.shape[1:-2], kernel_size, is_causal))
        return neighborhood_attention(q, k, v, kernel_size, is_causal)

    for name in ("na2d", "na3d"):
        monkeypatch.setattr(video_vae, name, partial(kernel, name), raising=False)
    monkeypatch.setattr(video_vae, "_natten_kernels", True)
    block = Natten3D(16, [3, 5, 3], 2)
    video = torch.randn(1, 4, 6, 6, 16).as_subclass(_CudaTensor)
    block(video)
    out = block(video[:, :1])
    # Without the kernels, the plain attention gets the same CUDA tensors.
    monkeypatch.setattr(video_vae, "_natten_kernels", False)
    assert torch.equal(block(video[:, :1]), out)
    assert calls == [
        ("na3d", (4, 6, 6), [3, 5, 3], [True, False, False]),
        ("na2d", (6, 6), [5, 3], [False, False]),
    ]


def test_vae_encodes_a_frame_alone_as_the_first_latent_of_its_clip():
    # A frame checkpoint encodes its current frame alone: right only while the encoder is causal in time.
    # The real VAE with fewer, smaller layers and random weights.
    params = ViTNormInferenceParams(
        embed_dim=16,
        window_size=[3, 3, 3],
        enc_depths=[1, 1, 1, 1],
        dec_depths=[1, 1, 1, 1],
        num_heads=[1, 1, 2, 2],
    )
    model = ViTNormInference(params)
    random_init_(model)
    vae = VideoVAE(model.float())
    torch.manual_seed(0)
    frame = torch.rand(1, 3, 1, 96, 96) * 2 - 1
    clip = torch.cat([frame, torch.full((1, 3, 44, 96, 96), -1.0)], dim=2)  # black padding, as in training
    torch.testing.assert_close(vae.encode_task(frame), vae.encode(clip)[:, :, :1], rtol=0, atol=1e-6)


def test_vae_notes_the_device_of_its_video(monkeypatch):
    # The warning follows the tensors, not the host: a host with a GPU can run the policy on the CPU.
    devices = []
    monkeypatch.setattr(video_vae, "_note_attention", devices.append)
    model = SimpleNamespace(
        chunk_size_frames=45,
        min_chunk_enc=lambda video, target_num_frames: video,
        encode=lambda video, chunked_encode: video,
    )
    video = torch.empty(1, 3, 45, 32, 32, device="meta")
    VideoVAE(model).encode(video)
    VideoVAE(model).encode_task(video)
    assert devices == ["meta", "meta"]
