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

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import lerobot.policies.factory as policy_factory
from conftest import ACTION_DIM, ACTION_HORIZON, IMAGE_SIZE, NUM_VIDEO_FRAMES, STATE_DIM, make_config
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.vla_jepa.configuration_vla_jepa import VLAJEPAConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE


def test_delta_indices() -> None:
    config = make_config()
    assert list(config.training_sampler.offsets.observation[FeatureType.VISUAL]) == list(
        range(NUM_VIDEO_FRAMES)
    )
    assert list(config.training_sampler.offsets.action) == list(range(ACTION_HORIZON))


def test_n_action_steps_exceeds_chunk_size_raises() -> None:
    with pytest.raises(ValueError, match="n_action_steps"):
        VLAJEPAConfig(chunk_size=4, n_action_steps=8)


def test_zero_inference_timesteps_raises() -> None:
    with pytest.raises(ValueError, match="num_inference_timesteps"):
        VLAJEPAConfig(num_inference_timesteps=0)


def test_too_few_video_frames_raises() -> None:
    with pytest.raises(ValueError, match="video_horizon"):
        VLAJEPAConfig(
            chunk_size=16,
            n_action_steps=16,
            num_video_frames=2,
            jepa_tubelet_size=2,  # needs >= 4 frames (2 for current, 2 for future) to have a window of size > 0
        )


def test_freeze_qwen_warns_about_fixed_embodied_action_readouts(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger="lerobot.policies.vla_jepa.configuration_vla_jepa"):
        config = VLAJEPAConfig(freeze_qwen=True)

    assert not config.enable_world_model
    assert "freeze_qwen=True" in caplog.text
    assert "<|embodied_action|>" in caplog.text
    assert "source checkpoint" in caplog.text
    assert "domain shift" in caplog.text


def test_validate_features_no_image_raises() -> None:
    config = VLAJEPAConfig(
        input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,))},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
    )
    with pytest.raises(ValueError, match="at least one visual input feature"):
        config.validate_features()


def test_validate_features_no_action_raises() -> None:
    config = VLAJEPAConfig(
        input_features={
            f"{OBS_IMAGES}.cam": PolicyFeature(type=FeatureType.VISUAL, shape=(3, IMAGE_SIZE, IMAGE_SIZE)),
        },
        output_features={},
    )
    with pytest.raises(ValueError, match="action output feature"):
        config.validate_features()


def test_validate_features_sets_action_dim_from_feature() -> None:
    config = make_config(action_dim=6, state_dim=10)
    assert config.action_dim == 6
    assert config.state_dim == 10


def test_dataset_metadata_survives_validate_features() -> None:
    """Cross-embodiment fine-tuning: the dataset dims must win over the checkpoint's."""
    config = make_config(action_dim=6, state_dim=10)
    config.set_dataset_feature_metadata(
        {
            OBS_STATE: {"shape": (14,)},
            ACTION: {"shape": (14,), "names": [f"joint_{i}" for i in range(14)]},
        }
    )
    # `make_policy` rebuilds `output_features` from the dataset before the policy is built.
    config.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(14,))}

    config.validate_features()

    assert config.state_dim == 14
    assert config.action_dim == 14
    assert config.input_features[OBS_STATE].shape == (14,)


def test_make_policy_flattens_grouped_action_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """The dataset feature hook must not overwrite the names set by `make_policy` with the group keys."""
    config = make_config(action_dim=3, state_dim=3)
    feature = {"dtype": "float32", "shape": (3,), "names": {"motors": ["shoulder", "gripper", "wrist"]}}
    monkeypatch.setattr(
        policy_factory, "get_policy_class", lambda _: MagicMock(return_value=torch.nn.Linear(1, 1))
    )

    policy_factory.make_policy(
        config, ds_meta=SimpleNamespace(features={OBS_STATE: feature, ACTION: feature}, stats={})
    )

    assert config.action_feature_names == ["shoulder", "gripper", "wrist"]
    assert config.resolved_gripper_dim == 1
