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

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from examples.tutorial.rl.hilserl_example import make_policy_obs
from lerobot.policies import GaussianActorConfig
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy
from lerobot.utils.feature_utils import dataset_to_policy_features, hw_to_dataset_features

pytestmark = pytest.mark.dataset


def test_make_policy_obs_formats_named_cameras() -> None:
    front: NDArray[np.uint8] = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    cameras = {"front": front, "wrist": 255 - front}
    obs = {"agent_pos": np.array([-0.5, 1.25]), "pixels": cameras}

    batch = make_policy_obs(obs, device=torch.device("cpu"))

    assert set(batch) == {"observation.state", "observation.images.front", "observation.images.wrist"}
    torch.testing.assert_close(batch["observation.state"], torch.tensor([[-0.5, 1.25]]))
    for name, frame in cameras.items():
        expected = torch.from_numpy(frame.transpose(2, 0, 1)).unsqueeze(0).float() / 255
        torch.testing.assert_close(batch[f"observation.images.{name}"], expected)


def test_make_policy_obs_feeds_gaussian_actor() -> None:
    frame: NDArray[np.uint8] = np.full((64, 80, 3), 127, dtype=np.uint8)
    joints = {"elbow_flex.pos": float}
    obs_features = hw_to_dataset_features({**joints, "front": frame.shape}, "observation")
    action_features = hw_to_dataset_features(joints, "action")
    policy = GaussianActorPolicy(
        GaussianActorConfig(
            device="cpu",
            input_features=dataset_to_policy_features(obs_features),
            output_features=dataset_to_policy_features(action_features),
        )
    )
    obs = {"agent_pos": np.array([3.5]), "pixels": {"front": frame}}

    action = policy.select_action(make_policy_obs(obs))

    assert action.shape == (1, 1)
    assert torch.isfinite(action).all()


def test_make_policy_obs_without_cameras() -> None:
    obs = {"agent_pos": np.array([3.5]), "pixels": {}, "elbow_flex.pos": np.array(3.5)}

    batch = make_policy_obs(obs)

    assert set(batch) == {"observation.state"}
    torch.testing.assert_close(batch["observation.state"], torch.tensor([[3.5]]))
