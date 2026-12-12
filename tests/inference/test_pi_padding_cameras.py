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

"""Validate padding-only camera admission and the real image masks, without loading VLM weights."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.inference import FeatureSpec, ObservationSnapshot, PolicyRunner
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.pi0.configuration_pi0 import PI0Config
from lerobot.policies.pi0.modeling_pi0 import PI0Policy
from lerobot.policies.pi0_fast.configuration_pi0_fast import PI0FastConfig
from lerobot.policies.pi0_fast.modeling_pi0_fast import PI0FastPolicy
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.processor import DataProcessorPipeline
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

FRONT = f"{OBS_IMAGES}.front"
WRIST = f"{OBS_IMAGES}.wrist"
POLICIES = [(PI0Config, PI0Policy), (PI05Config, PI05Policy), (PI0FastConfig, PI0FastPolicy)]
DEVICES = [
    "cpu",
    pytest.param(
        "mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
    ),
]


def make_policy(config_type, policy_type, empty_cameras=1, device="cpu"):
    config = config_type(
        device=device,
        empty_cameras=empty_cameras,
        image_resolution=(8, 8),
        input_features={
            OBS_STATE: PolicyFeature(FeatureType.STATE, (3,)),
            FRONT: PolicyFeature(FeatureType.VISUAL, (3, 8, 8)),
            WRIST: PolicyFeature(FeatureType.VISUAL, (3, 8, 8)),
        },
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (3,))},
    )
    config.validate_features()
    # The methods under test only read config and parameter device, not a backbone.
    policy = policy_type.__new__(policy_type)
    nn.Module.__init__(policy)
    policy.config = config
    policy.register_parameter(
        "_device_anchor", nn.Parameter(torch.zeros((), device=device), requires_grad=False)
    )
    return policy


def features(policy, *, padding=False):
    result = [FeatureSpec(OBS_STATE, (3,), "float32", semantics="radians")]
    result.extend(
        FeatureSpec(name, (8, 8, 3), "uint8", kind="rgb", semantics="RGB camera")
        for name in policy.config.image_features
        if padding or name in (FRONT, WRIST)
    )
    return tuple(result)


@pytest.mark.parametrize("config_type,policy_type", POLICIES)
@pytest.mark.parametrize("empty_cameras", [0, 1, 2])
@pytest.mark.parametrize("device", DEVICES)
def test_omitted_padding_slots_keep_false_masks(config_type, policy_type, empty_cameras, device):
    policy = make_policy(config_type, policy_type, empty_cameras, device)
    policy.validate_chunk_input_features(features(policy))
    # A real black camera is present, not padding. Reverse batch key order too.
    batch = {
        WRIST: torch.full((1, 3, 8, 8), 0.75, device=device),
        FRONT: torch.zeros(1, 3, 8, 8, device=device),
    }
    images, masks = policy._preprocess_images(batch)
    assert len(images) == len(masks) == 2 + empty_cameras
    for index, (image, mask) in enumerate(zip(images, masks, strict=True)):
        assert image.device.type == mask.device.type == device
        torch.testing.assert_close(image, torch.full_like(image, 0.5 if index == 1 else -1))
        assert mask.tolist() == [index < 2]


@pytest.mark.parametrize("config_type,policy_type", POLICIES)
def test_explicit_padding_and_partial_padding_remain_accepted(config_type, policy_type):
    policy = make_policy(config_type, policy_type, empty_cameras=2)
    complete = features(policy, padding=True)
    policy.validate_chunk_input_features(complete)
    policy.validate_chunk_input_features(complete[:-1])


@pytest.mark.parametrize("config_type,policy_type", POLICIES)
@pytest.mark.parametrize(
    "invalid", ["missing_state", "missing_camera", "unknown", "state_shape", "image_shape", "image_kind"]
)
def test_padding_exception_does_not_relax_real_input_validation(config_type, policy_type, invalid):
    policy = make_policy(config_type, policy_type)
    supplied = list(features(policy, padding=True))
    if invalid == "missing_state":
        supplied.pop(0)
    elif invalid == "missing_camera":
        supplied.pop(1)
    elif invalid == "unknown":
        supplied.append(FeatureSpec("observation.extra", (3,), "float32", semantics="unknown"))
    elif invalid == "state_shape":
        supplied[0] = replace(supplied[0], shape=(4,))
    elif invalid == "image_shape":
        supplied[1] = replace(supplied[1], shape=(9, 8, 3))
    else:
        supplied[1] = replace(supplied[1], kind="tensor")
    with pytest.raises(ValueError):
        policy.validate_chunk_input_features(tuple(supplied))


def test_feature_name_error_reports_missing_required_and_unexpected_inputs() -> None:
    policy = make_policy(PI0Config, PI0Policy)
    typo = f"{OBS_IMAGES}.wrsit"
    supplied = tuple(
        replace(feature, name=typo) if feature.name == WRIST else feature for feature in features(policy)
    )

    with pytest.raises(ValueError) as exc_info:
        policy.validate_chunk_input_features(supplied)

    missing, _, unexpected = str(exc_info.value).partition("Unexpected")
    assert WRIST in missing
    assert "Missing required" in missing
    assert typo in unexpected
    assert f"{OBS_IMAGES}.empty_camera_0" not in missing


def test_other_policies_still_require_a_padding_named_image():
    config = ACTConfig(
        input_features={
            OBS_STATE: PolicyFeature(FeatureType.STATE, (3,)),
            f"{OBS_IMAGES}.empty_camera_0": PolicyFeature(FeatureType.VISUAL, (3, 8, 8)),
        },
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (3,))},
    )
    policy = ACTPolicy.__new__(ACTPolicy)
    nn.Module.__init__(policy)
    policy.config = config
    with pytest.raises(ValueError):
        policy.validate_chunk_input_features((FeatureSpec(OBS_STATE, (3,), "float32", semantics="radians"),))


@pytest.mark.parametrize("config_type,policy_type", POLICIES)
def test_padding_does_not_admit_an_observation_with_no_camera(config_type, policy_type):
    policy = make_policy(config_type, policy_type)
    del policy.config.input_features[FRONT]
    del policy.config.input_features[WRIST]
    with pytest.raises(ValueError):
        policy.validate_chunk_input_features((FeatureSpec(OBS_STATE, (3,), "float32", semantics="radians"),))


@pytest.mark.parametrize("config_type,policy_type", POLICIES)
def test_runner_keeps_padding_missing_after_canonical_batching(config_type, policy_type):
    policy = make_policy(config_type, policy_type)
    # Exercise the real runner's admission and RGB conversion, not a VLM forward
    # or the policy-specific tokenizer pipeline.
    runner = PolicyRunner(
        policy,
        DataProcessorPipeline(),
        DataProcessorPipeline(),
        action_interval=1 / 30,
        features=features(policy),
        action_feature=FeatureSpec(ACTION, (3,), "float32", semantics="radians"),
        language_enabled=False,
    )
    observation = ObservationSnapshot(
        {
            OBS_STATE: np.zeros(3, dtype=np.float32),
            FRONT: np.zeros((8, 8, 3), dtype=np.uint8),
            WRIST: np.full((8, 8, 3), 192, dtype=np.uint8),
        },
        capture_time=1.0,
        task="camera contract",
    )
    batch = runner._batch(observation)
    assert set(batch) == {OBS_STATE, FRONT, WRIST, "task", "robot_type"}
    images, masks = policy._preprocess_images(batch)
    assert [mask.tolist() for mask in masks] == [[True], [True], [False]]
    torch.testing.assert_close(images[1], torch.full_like(images[1], 192 / 255 * 2 - 1))
    torch.testing.assert_close(images[2], torch.full_like(images[2], -1))
