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

import pytest
import torch
from torch import nn

pytest.importorskip("transformers")

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.xvla.configuration_xvla import XVLAConfig  # noqa: E402
from lerobot.policies.xvla.modeling_xvla import XVLAPolicy  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_LANGUAGE_TOKENS, OBS_STATE  # noqa: E402

TINY_FLORENCE = {
    "bos_token_id": 0,
    "eos_token_id": 2,
    "pad_token_id": 1,
    "text_config": {
        "vocab_size": 51289,
        "d_model": 64,
        "encoder_layers": 1,
        "decoder_layers": 1,
        "encoder_attention_heads": 2,
        "decoder_attention_heads": 2,
        "encoder_ffn_dim": 128,
        "decoder_ffn_dim": 128,
        "max_position_embeddings": 64,
    },
    "vision_config": {
        "drop_path_rate": 0.0,
        "dim_embed": [16, 32, 64, 128],
        "num_heads": [2, 2, 4, 4],
        "num_groups": [2, 2, 4, 4],
        "depths": [1, 1, 1, 1],
        "window_size": 2,
        "projection_dim": 64,
    },
}


CAMS = [f"{OBS_IMAGES}.cam{i}" for i in range(3)]


def tiny_policy() -> XVLAPolicy:
    config = XVLAConfig(
        input_features={
            **{cam: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)) for cam in CAMS},
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(8,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(20,))},
        florence_config=TINY_FLORENCE,
        hidden_size=32,
        depth=1,
        num_heads=2,
        chunk_size=4,
        n_action_steps=4,
        num_image_views=3,
        resize_imgs_with_padding=None,
        num_denoising_steps=2,
        device="cpu",
    )
    torch.manual_seed(0)
    return XVLAPolicy(config).eval()


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("present_views", [1, 2, 3])
def test_export_with_a_padding_view_has_fixed_shapes(batch_size, present_views):
    policy = tiny_policy()
    gen = torch.Generator().manual_seed(0)
    ids = torch.randint(3, 1000, (batch_size, 8), generator=gen)
    state = torch.randn(batch_size, 8, generator=gen)
    images = torch.rand(batch_size, present_views, 3, 64, 64, generator=gen)
    noise = torch.randn(batch_size, policy.config.chunk_size, policy.model.dim_action, generator=gen)

    class Predict(nn.Module):
        def __init__(self):
            super().__init__()
            self.policy = policy

        def forward(self, ids, state, images, noise):
            batch = {OBS_LANGUAGE_TOKENS: ids, OBS_STATE: state}
            batch.update({CAMS[i]: images[:, i] for i in range(present_views)})
            return self.policy.predict_action_chunk(batch, noise=noise)

    model = Predict()
    with torch.no_grad():
        ep = torch.export.export(model, (ids, state, images, noise), strict=False)
    # No size depends on tensor values, which many backends cannot run.
    assert not [n for n in ep.graph.nodes if "nonzero" in str(n.target) or "_assert_scalar" in str(n.target)]
    assert not ep.range_constraints
    assert torch.equal(ep.module()(ids, state, images, noise), model(ids, state, images, noise))
    # The cameras come first, and a missing camera has zero features.
    aux = policy.model.forward_vlm(ids, images)["aux_visual_inputs"].unflatten(1, (2, -1))
    assert [bool(view.any()) for view in aux.unbind(1)] == [i < present_views for i in (1, 2)]
