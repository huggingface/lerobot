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

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope


@pytest.mark.parametrize("resize", [(4, 4), None])
def test_prepare_images_normalizes_uint8_inputs_before_resizing(resize):
    policy = SimpleNamespace(
        config=SimpleNamespace(
            image_features={"observation.images.camera": object()},
            resize_imgs_with_padding=resize,
            empty_cameras=0,
        )
    )
    image = torch.tensor([[[[0, 255], [128, 64]]]], dtype=torch.uint8).repeat(1, 3, 1, 1)

    images, image_masks = SmolVLAPolicy.prepare_images(policy, {"observation.images.camera": image})

    assert images[0].dtype == torch.float32
    assert images[0].min() >= -1.0
    assert images[0].max() <= 1.0
    assert image_masks[0].tolist() == [True]
    if resize is None:
        torch.testing.assert_close(images[0], image.float() / 255.0 * 2.0 - 1.0)


def test_apply_rope_rotates_each_pair_by_its_position():
    x, positions = torch.randn(2, 5, 3, 8), torch.arange(10).view(2, 5)
    angles = positions[..., None, None] / 10_000 ** (torch.arange(4) / 4)
    expected = torch.complex(*x.chunk(2, dim=-1)) * torch.exp(1j * angles)
    torch.testing.assert_close(apply_rope(x, positions), torch.cat((expected.real, expected.imag), dim=-1))

    class Rope(nn.Module):
        def forward(self, x, positions):
            return apply_rope(x, positions)

    # ExecuTorch with OpenVINO breaks slice writes and, for one token, a `cat` of the two rotated halves.
    graph = torch.export.export(Rope(), (x, positions), strict=False).graph
    assert not graph.find_nodes(op="call_function", target=torch.ops.aten.copy_.default)
    for cat in graph.find_nodes(op="call_function", target=torch.ops.aten.cat.default):
        assert not {str(node.target) for node in cat.all_input_nodes} & {"aten.add.Tensor", "aten.sub.Tensor"}
