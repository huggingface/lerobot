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

"""Tests for the pi0.5 vision-path inference optimizations.

Cameras are embedded as one batched vision-tower call at inference and one call each during
training, and the tower runs under bfloat16 autocast at inference only. Both are behavior
that must not leak into the training path, so that is what these assert.
"""

from types import SimpleNamespace

import pytest
import torch

from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PaliGemmaWithExpertModel, PI05Pytorch
from tests.utils import require_cuda

TOKENS_PER_IMAGE = 4
EMBED_DIM = 8


class _RecordingVisionTower:
    """Stands in for ``paligemma_with_expert``, recording the batch size of every call."""

    def __init__(self):
        self.call_batch_sizes: list[int] = []
        self.video_calls: list[dict] = []

    def embed_image(self, image: torch.Tensor, **kwargs) -> torch.Tensor:
        self.call_batch_sizes.append(image.shape[0])
        if image.ndim == 5:
            self.video_calls.append(kwargs)
        # Make the output a recognizable function of the input, so splitting the batched call
        # back into per-camera chunks in the wrong order would show up.
        marker = image.flatten(1).mean(dim=1)
        return marker[:, None, None].expand(image.shape[0], TOKENS_PER_IMAGE, EMBED_DIM).clone()


class _Config:
    memory_temporal_attention_every = 4


class _Harness(torch.nn.Module):
    """Exercises ``PI05Pytorch._embed_images`` without building a 3B backbone."""

    def __init__(self):
        super().__init__()
        self.paligemma_with_expert = _RecordingVisionTower()
        self.gradient_checkpointing_enabled = False
        self.config = _Config()

    checkpoint_vision_embeddings = PI05Pytorch.checkpoint_vision_embeddings
    _apply_checkpoint = PI05Pytorch._apply_checkpoint
    _embed_one_image = PI05Pytorch._embed_one_image
    _embed_images = PI05Pytorch._embed_images


def _distinct_images(count: int, batch: int = 1) -> list[torch.Tensor]:
    return [torch.full((batch, 3, 4, 4), float(i + 1)) for i in range(count)]


def _masks(images: list[torch.Tensor]) -> list[torch.Tensor]:
    return [torch.ones(img.shape[:2] if img.ndim == 5 else img.shape[:1], dtype=torch.bool) for img in images]


def test_inference_embeds_all_cameras_in_one_call():
    harness = _Harness().eval()
    images = _distinct_images(3)

    harness._embed_images(images, _masks(images))  # noqa: SLF001

    assert harness.paligemma_with_expert.call_batch_sizes == [3]


def test_training_keeps_one_call_per_camera():
    # The per-camera loop is what bounds peak activation memory when gradient checkpointing
    # recomputes the vision tower during the backward pass.
    harness = _Harness().train()
    images = _distinct_images(3)

    harness._embed_images(images, _masks(images))  # noqa: SLF001

    assert harness.paligemma_with_expert.call_batch_sizes == [1, 1, 1]


def test_batching_returns_the_same_embeddings_in_the_same_order():
    images = _distinct_images(3, batch=2)

    looped = _Harness().train()._embed_images(images, _masks(images))  # noqa: SLF001
    batched = _Harness().eval()._embed_images(images, _masks(images))  # noqa: SLF001

    assert len(batched) == len(looped) == 3
    for one, many in zip(looped, batched, strict=True):
        assert one.shape == many.shape == (2, TOKENS_PER_IMAGE, EMBED_DIM)
        torch.testing.assert_close(one, many)


def test_a_single_camera_is_not_needlessly_reshaped():
    harness = _Harness().eval()
    images = _distinct_images(1)

    harness._embed_images(images, _masks(images))  # noqa: SLF001

    assert harness.paligemma_with_expert.call_batch_sizes == [1]


def test_mem_video_inputs_stay_per_camera_with_their_frame_masks():
    # MEM video inputs are (B,T,C,H,W) and each carries its own frame mask, so they cannot be
    # concatenated into one call and must keep the existing per-camera path.
    harness = _Harness().eval()
    images = [torch.full((1, 3, 3, 4, 4), float(i + 1)) for i in range(2)]
    masks = _masks(images)
    masks[1][0, 0] = False

    harness._embed_images(images, masks)  # noqa: SLF001

    tower = harness.paligemma_with_expert
    assert tower.call_batch_sizes == [1, 1]
    assert [call["temporal_attention_every"] for call in tower.video_calls] == [4, 4]
    assert torch.equal(tower.video_calls[1]["frame_mask"], masks[1])


def test_mixed_shapes_fall_back_to_one_call_per_camera():
    harness = _Harness().eval()
    images = [torch.ones(1, 3, 4, 4), torch.ones(1, 3, 8, 8)]

    harness._embed_images(images, _masks(images))  # noqa: SLF001

    assert harness.paligemma_with_expert.call_batch_sizes == [1, 1]


def _autocast_stub(precision: torch.dtype, *, training: bool) -> torch.nn.Module:
    stub = torch.nn.Module()
    stub.precision = precision
    stub.train(training)
    return stub


@pytest.mark.parametrize("precision", [torch.float32, torch.bfloat16])
def test_autocast_is_off_during_training(precision):
    # Training numerics must not change: the float32 pin on the vision path exists so optimizer
    # state never sees a parameter dtype change.
    stub = _autocast_stub(precision, training=True)
    image = torch.zeros(1, 3, 4, 4)

    assert PaliGemmaWithExpertModel._vision_autocast(stub, image) is False  # noqa: SLF001


def test_autocast_is_off_for_a_float32_checkpoint():
    # Asking for float32 should get float32, not a silently faster and less exact vision tower.
    stub = _autocast_stub(torch.float32, training=False)
    image = torch.zeros(1, 3, 4, 4)

    assert PaliGemmaWithExpertModel._vision_autocast(stub, image) is False  # noqa: SLF001


def test_autocast_is_off_on_cpu():
    stub = _autocast_stub(torch.bfloat16, training=False)
    image = torch.zeros(1, 3, 4, 4)

    assert PaliGemmaWithExpertModel._vision_autocast(stub, image) is False  # noqa: SLF001


@pytest.mark.parametrize("device_type", ["xpu", "mps"])
def test_autocast_is_not_pinned_to_cuda(device_type):
    # The tower used to autocast only on CUDA, so every other accelerator silently ran it in
    # float32 -- slower, with no warning, on hardware that supports bfloat16 natively.
    if not torch.amp.is_autocast_available(device_type):
        pytest.skip(f"no {device_type} autocast in this torch build")
    stub = _autocast_stub(torch.bfloat16, training=False)
    image = SimpleNamespace(device=torch.device(device_type))

    assert PaliGemmaWithExpertModel._vision_autocast(stub, image) is True  # noqa: SLF001


def test_an_enclosing_autocast_does_not_leak_into_a_float32_tower():
    # Training under `accelerator.autocast()` and `use_amp` inference wrap the whole policy call
    # in autocast. The tower's float32 pin has to hold inside that too, so a run that asked for
    # float32 gets float32 -- not whatever the enclosing context picked.
    seen = {}

    def get_image_features(image):
        seen["autocast"] = torch.is_autocast_enabled(image.device.type)
        return SimpleNamespace(pooler_output=image.flatten(1))

    stub = _autocast_stub(torch.float32, training=True)
    stub.paligemma = SimpleNamespace(model=SimpleNamespace(get_image_features=get_image_features))
    stub._vision_autocast = PaliGemmaWithExpertModel._vision_autocast.__get__(stub)  # noqa: SLF001
    image = torch.zeros(1, 3, 4, 4)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        PaliGemmaWithExpertModel.embed_image(stub, image)

    assert seen["autocast"] is False


def test_autocast_is_off_for_a_backend_that_does_not_support_it():
    # ``torch.autocast`` raises for such a backend even when disabled, so the decision has to be
    # taken before the context manager is built.
    stub = _autocast_stub(torch.bfloat16, training=False)
    image = SimpleNamespace(device=torch.device("meta"))

    assert PaliGemmaWithExpertModel._vision_autocast(stub, image) is False  # noqa: SLF001


@require_cuda
def test_autocast_is_enabled_for_bfloat16_inference_on_cuda():
    image = torch.zeros(1, 3, 4, 4, device="cuda")

    inference = _autocast_stub(torch.bfloat16, training=False)
    assert PaliGemmaWithExpertModel._vision_autocast(inference, image) is True  # noqa: SLF001

    training = _autocast_stub(torch.bfloat16, training=True)
    assert PaliGemmaWithExpertModel._vision_autocast(training, image) is False  # noqa: SLF001


@require_cuda
def test_batched_and_looped_embeddings_match_on_the_real_vision_tower():
    torch.manual_seed(0)
    with torch.device("cuda"):  # initializing the weights on the CPU takes ~30s
        model = PI05Pytorch(PI05Config(paligemma_variant="gemma_300m")).eval()
    images = [torch.rand(1, 3, 224, 224, device="cuda") for _ in range(3)]
    masks = [torch.ones(1, dtype=torch.bool, device="cuda") for _ in images]

    with torch.no_grad():
        batched = model._embed_images(images, masks)  # noqa: SLF001
        model.train()
        looped = model._embed_images(images, masks)  # noqa: SLF001

    for one, many in zip(looped, batched, strict=True):
        # Autocast is on for the eval pass, so this is a bfloat16-vs-float32 comparison.
        torch.testing.assert_close(one, many, rtol=2e-2, atol=2e-2)
