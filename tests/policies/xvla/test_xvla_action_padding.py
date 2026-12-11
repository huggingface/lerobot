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

import lerobot.policies.xvla.modeling_xvla as modeling_xvla  # noqa: E402
from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.xvla.configuration_xvla import XVLAConfig  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_TOKENS, OBS_STATE  # noqa: E402

HIDDEN, STEPS, ACTION_DIM = 16, 8, 6


class _DummyFlorence(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.decoder = nn.Identity()


def _fake_forward_vlm(self, input_ids, pixel_values, image_mask):
    batch_size = input_ids.shape[0]
    return {
        "vlm_features": torch.zeros(batch_size, 5, HIDDEN),
        "aux_visual_inputs": torch.zeros(batch_size, 0, HIDDEN),
    }


def test_padded_actions_are_left_out_of_the_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    """Steps past the episode end (`action_is_pad`) get no gradient and the loss is the mean over the
    valid steps. Florence-2 is stubbed and the transformer predicts zeros, so the loss is closed-form."""
    monkeypatch.setattr(modeling_xvla, "Florence2Model", _DummyFlorence)
    monkeypatch.setattr(modeling_xvla.XVLAModel, "forward_vlm", _fake_forward_vlm)
    config = XVLAConfig(
        chunk_size=STEPS,
        n_action_steps=STEPS,
        hidden_size=32,
        depth=1,
        num_heads=2,
        num_domains=2,
        len_soft_prompts=2,
        dim_time=8,
        max_len_seq=64,
        action_mode="auto",
        max_action_dim=ACTION_DIM,
        max_state_dim=4,
        input_features={
            "observation.images.cam": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 8, 8)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
    )
    config.florence_config = {"vision_config": {}, "text_config": {}}
    config.get_florence_config = lambda: type(
        "C", (), {"vision_config": type("V", (), {"projection_dim": HIDDEN})()}
    )()
    policy = modeling_xvla.XVLAPolicy(config)
    captured = {}

    def zero_prediction(**kwargs):
        captured["pred"] = torch.zeros_like(kwargs["action_with_noise"], requires_grad=True)
        return captured["pred"]

    policy.model.transformer.forward = zero_prediction

    torch.manual_seed(0)
    actions = torch.randn(2, STEPS, ACTION_DIM)
    is_pad = torch.zeros(2, STEPS, dtype=torch.bool)
    is_pad[0, 4:] = True
    actions[0, 4:] = actions[0, 3]  # the dataset repeats the last action past the episode end
    batch = {
        "observation.images.cam": torch.rand(2, 3, 8, 8),
        OBS_STATE: torch.randn(2, 4),
        OBS_LANGUAGE_TOKENS: torch.zeros(2, 3, dtype=torch.long),
        ACTION: actions,
        f"{ACTION}_is_pad": is_pad,
    }
    loss, _ = policy.forward(batch)
    loss.backward()

    valid = ~is_pad
    expected = (actions**2)[valid].mean() * policy.model.action_space.JOINTS_SCALE
    torch.testing.assert_close(loss, expected)
    grad = captured["pred"].grad.abs().sum(-1)
    assert grad[is_pad].eq(0).all()
    assert grad[valid].gt(0).all()
