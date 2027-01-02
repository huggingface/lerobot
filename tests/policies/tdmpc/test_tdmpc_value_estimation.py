#!/usr/bin/env python

# Copyright 2027 The HuggingFace Inc. team. All rights reserved.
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

import math

import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.tdmpc.configuration_tdmpc import TDMPCConfig
from lerobot.policies.tdmpc.modeling_tdmpc import TDMPCPolicy
from lerobot.utils.constants import ACTION, OBS_STATE
from tests.utils import DEVICE


@pytest.mark.parametrize(
    "q_values, expected_std",
    [((2.0,), 0.0), ((2.0, 4.0), math.sqrt(2.0))],
)
@torch.no_grad()
def test_tdmpc_uncertainty_penalty(q_values: tuple[float, ...], expected_std: float) -> None:
    config = TDMPCConfig(
        device=DEVICE,
        input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(3,))},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        horizon=2,
        discount=0.5,
        q_ensemble_size=len(q_values),
        uncertainty_regularizer_coeff=1.0,
        state_encoder_hidden_dim=16,
        latent_dim=8,
        mlp_dim=16,
    )
    policy = TDMPCPolicy(config).to(DEVICE).eval()
    # The output weights are initialized to zero, so the biases give constant rewards and Q values.
    policy.model._reward[-1].bias.fill_(1.0)
    for head, value in zip(policy.model._Qs, q_values, strict=True):
        head[-1].bias.fill_(value)

    z = torch.zeros(3, config.latent_dim, device=DEVICE)
    actions = torch.zeros(config.horizon, 3, 2, device=DEVICE)
    values = policy.estimate_value(z, actions)

    # Two rewards and the terminal minimum Q, with disagreement penalized at all three steps.
    expected = (1 + 0.5) * 1.0 + 0.25 * 2.0 - (1 + 0.5 + 0.25) * expected_std
    torch.testing.assert_close(values, torch.full((3,), expected, device=DEVICE))
