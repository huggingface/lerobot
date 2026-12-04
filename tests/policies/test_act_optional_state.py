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

"""Exercise ACT's optional robot-state contract in the VAE training branch."""

import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE


@pytest.mark.parametrize("has_robot_state", [False, True])
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("padded_tail", [False, True])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
        ),
    ],
)
def test_act_vae_training_with_optional_robot_state(
    has_robot_state: bool, batch_size: int, padded_tail: bool, device: str
) -> None:
    """Build the latent mask on the model device, without requiring proprioception."""
    features = {OBS_ENV_STATE: PolicyFeature(FeatureType.ENV, (2,))}
    if has_robot_state:
        features[OBS_STATE] = PolicyFeature(FeatureType.STATE, (2,))
    config = ACTConfig(
        device=device,
        input_features=features,
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (3,))},
        dim_model=16,
        dim_feedforward=32,
        n_heads=4,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_vae_encoder_layers=1,
        latent_dim=4,
        chunk_size=3,
        n_action_steps=1,
        use_vae=True,
        dropout=0.0,
    )
    policy = ACTPolicy(config).to(device).train()
    batch = {key: torch.zeros(batch_size, 2, device=device) for key in features}
    batch[ACTION] = torch.linspace(-0.5, 0.5, batch_size * 3 * 3, device=device).reshape(batch_size, 3, 3)
    batch["action_is_pad"] = torch.zeros(batch_size, 3, dtype=torch.bool, device=device)
    batch["action_is_pad"][:, -1] = padded_tail

    loss, metrics = policy(batch)
    assert torch.isfinite(loss)
    assert "kld_loss" in metrics
    loss.backward()
    gradient = policy.model.vae_encoder_latent_output_proj.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0
