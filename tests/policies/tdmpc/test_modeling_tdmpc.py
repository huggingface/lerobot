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

import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.tdmpc.configuration_tdmpc import TDMPCConfig
from lerobot.policies.tdmpc.modeling_tdmpc import TDMPCPolicy
from lerobot.utils.constants import ACTION, OBS_STATE
from tests.utils import DEVICE


@pytest.mark.parametrize(
    "steps, repeats, served, expected_shift",
    [
        (1, 1, 1, 1),
        (3, 1, 3, 3),
        (5, 1, 5, 5),
        (3, 1, 2, 2),  # Discard an unplayed action.
        (1, 3, 3, 1),  # All three commands came from the same plan slot.
        (1, 3, 2, 1),
    ],
)
def test_tdmpc_warm_start(steps: int, repeats: int, served: int, expected_shift: int) -> None:
    torch.manual_seed(0)
    config = TDMPCConfig(
        device=DEVICE,
        input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(3,))},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        horizon=5,
        n_action_steps=steps,
        n_action_repeats=repeats,
        n_pi_samples=0,
        n_gaussian_samples=1,
        n_elites=1,
        cem_iterations=1,
        min_std=0.0,
        max_std=0.1,
        gaussian_mean_momentum=0.0,
        mlp_dim=16,
        latent_dim=8,
    )
    policy = TDMPCPolicy(config).to(DEVICE).eval()
    observation = {OBS_STATE: torch.zeros(2, 3, device=DEVICE)}
    for _ in range(served):
        policy.select_action(observation)
    assert policy.count_queued_actions() == max(steps, repeats) - served
    if policy.count_queued_actions():
        policy.drop_queued_actions()

    # With one noiseless candidate, replanning exposes the warm start directly.
    config.max_std = 0.0
    previous = policy._prev_mean
    assert previous is not None
    expected = torch.cat((previous[expected_shift:], torch.zeros_like(previous[:expected_shift])))
    torch.testing.assert_close(policy.select_action(observation), expected[0])
    torch.testing.assert_close(policy._prev_mean, expected)

    # The new plan has only served its first slot, regardless of the previous shift.
    policy.drop_queued_actions()
    torch.testing.assert_close(policy.select_action(observation), expected[1])

    policy.reset()
    torch.testing.assert_close(policy.select_action(observation), torch.zeros_like(expected[0]))
