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
"""XVLA keeps steps past the episode end (`pad.time.action`) out of the loss."""

import pytest
import torch

from lerobot.policies.xvla.action_hub import ACTION_REGISTRY, build_action_space

SPACE_KWARGS = {"auto": {"real_dim": 5, "max_dim": 8}}


@pytest.mark.parametrize("name", sorted(ACTION_REGISTRY))
def test_step_mask_restricts_every_loss_term_to_valid_steps(name: str) -> None:
    space = build_action_space(name, **SPACE_KWARGS.get(name, {}))
    torch.manual_seed(0)
    pred = torch.randn(2, 6, space.dim_action)
    target = torch.rand(2, 6, space.dim_action)  # in [0, 1], valid for the BCE gripper terms
    valid = torch.ones(2, 6, dtype=torch.bool)
    valid[0, 3:] = False  # sample 0 ends after 3 steps

    with space.step_mask(valid):
        masked = space.compute_loss(pred, target)
    # Same as the plain loss over the valid steps alone.
    expected = space.compute_loss(pred[valid][None], target[valid][None])
    assert masked.keys() == expected.keys()
    for key in masked:
        torch.testing.assert_close(masked[key], expected[key])

    # Padded targets no longer matter, and the mask is cleared afterwards.
    changed = target.clone()
    changed[0, 3:] = 1.0 - changed[0, 3:]
    with space.step_mask(valid):
        masked_changed = space.compute_loss(pred, changed)
    for key in masked:
        torch.testing.assert_close(masked_changed[key], masked[key])
    unmasked = space.compute_loss(pred, target)
    assert any(not torch.allclose(unmasked[key], masked[key]) for key in masked)


def test_policy_forward_masks_padded_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """`pad.time.action` from the batch reaches the loss; Florence-2 is stubbed (no weights)."""
    # `XVLAPolicy` needs transformers even with Florence-2 stubbed; the base test tier doesn't have it.
    pytest.importorskip("transformers")
    from torch import nn

    import lerobot.policies.xvla.modeling_xvla as modeling_xvla
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.xvla.configuration_xvla import XVLAConfig
    from lerobot.utils.constants import ACTION, OBS_LANGUAGE_TOKENS, OBS_STATE

    hidden = 16

    class DummyFlorence(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.decoder = nn.Identity()

    def fake_forward_vlm(self, input_ids, pixel_values, image_mask):
        batch_size = input_ids.shape[0]
        return {
            "vlm_features": torch.zeros(batch_size, 5, hidden),
            "aux_visual_inputs": torch.zeros(batch_size, 0, hidden),
        }

    monkeypatch.setattr(modeling_xvla, "Florence2Model", DummyFlorence)
    monkeypatch.setattr(modeling_xvla.XVLAModel, "forward_vlm", fake_forward_vlm)

    steps, action_dim = 8, 6
    config = XVLAConfig(
        chunk_size=steps,
        n_action_steps=steps,
        hidden_size=32,
        depth=1,
        num_heads=2,
        num_domains=2,
        len_soft_prompts=2,
        dim_time=8,
        max_len_seq=64,
        action_mode="auto",
        max_action_dim=action_dim,
        max_state_dim=4,
        input_features={
            "observation.images.cam": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 8, 8)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))},
    )
    config.florence_config = {"vision_config": {}, "text_config": {}}
    config.get_florence_config = lambda: type(
        "C", (), {"vision_config": type("V", (), {"projection_dim": hidden})()}
    )()
    policy = modeling_xvla.XVLAPolicy(config)
    # A zero prediction makes the loss a closed-form function of the targets.
    policy.model.transformer.forward = lambda **kwargs: torch.zeros_like(kwargs["action_with_noise"])

    torch.manual_seed(0)
    actions = torch.randn(2, steps, action_dim)
    actions[0, 4:] = actions[0, 3]  # the dataset repeats the last action past the episode end
    is_pad = torch.zeros(2, steps, dtype=torch.bool)
    is_pad[0, 4:] = True
    batch = {
        "observation.images.cam": torch.rand(2, 3, 8, 8),
        OBS_STATE: torch.randn(2, 4),
        OBS_LANGUAGE_TOKENS: torch.zeros(2, 3, dtype=torch.long),
        ACTION: actions,
        f"pad.time.{ACTION}": is_pad,
    }
    loss, _ = policy.forward(batch)

    valid = ~is_pad
    expected = (actions**2 * valid[..., None]).sum() / (valid.sum() * action_dim)
    torch.testing.assert_close(loss, expected * policy.model.action_space.JOINTS_SCALE)
