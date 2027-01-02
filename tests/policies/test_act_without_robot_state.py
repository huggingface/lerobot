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

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE

# Inputs without a robot state.
INPUT_FEATURES = {
    "camera": {"observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96))},
    "env_state": {OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(4,))},
}


def _policy_without_robot_state(inputs: str, use_vae: bool) -> ACTPolicy:
    config = ACTConfig(
        input_features=INPUT_FEATURES[inputs],
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        pretrained_backbone_weights=None,
        use_vae=use_vae,
        device="cpu",
    )
    return ACTPolicy(config)


def _observation(policy: ACTPolicy, batch_size: int) -> dict[str, torch.Tensor]:
    return {
        key: torch.rand(batch_size, *feature.shape) for key, feature in policy.config.input_features.items()
    }


@pytest.mark.parametrize("use_vae", [True, False])
@pytest.mark.parametrize("inputs", INPUT_FEATURES)
def test_act_selects_actions_without_robot_state(inputs, use_vae):
    """Inference builds the zero latent without looking up a robot state."""
    policy = _policy_without_robot_state(inputs, use_vae).eval()

    with torch.inference_mode():
        action = policy.select_action(_observation(policy, batch_size=1))

    assert action.shape == (1, 6)


@pytest.mark.parametrize("inputs", INPUT_FEATURES)
def test_act_trains_without_robot_state_or_vae(inputs):
    """Training without the VAE also uses the zero latent."""
    policy = _policy_without_robot_state(inputs, use_vae=False).train()
    chunk_size = policy.config.chunk_size
    batch = {
        **_observation(policy, batch_size=2),
        ACTION: torch.randn(2, chunk_size, 6),
        "action_is_pad": torch.zeros(2, chunk_size, dtype=torch.bool),
    }

    loss, _ = policy.forward(batch)
    loss.backward()

    assert torch.isfinite(loss)
