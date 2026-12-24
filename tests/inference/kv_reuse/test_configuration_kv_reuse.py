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

import dataclasses

import pytest

from lerobot.inference.kv_reuse.configuration_kv_reuse import KVReuseConfig


def test_the_default_configuration_never_approximates():
    # The shipped default has to be one a user can turn on without having calibrated anything:
    # `exact` reuses byte-identical images only, so no threshold has to be right for it to be safe.
    config = KVReuseConfig()

    assert config.reuse_mode == "exact"
    assert config.strict_tau_default == 0.0
    assert config.refresh_every > 0


def test_a_per_camera_threshold_overrides_the_default():
    config = KVReuseConfig(strict_tau={"observation.images.top": 0.46}, strict_tau_default=0.1)

    assert config.tau_for("observation.images.top") == pytest.approx(0.46)
    assert config.tau_for("observation.images.wrist") == pytest.approx(0.1)


def test_the_configuration_is_frozen():
    # A run's settings must not drift mid-episode: the cached features were computed under the
    # settings in force when they were admitted.
    config = KVReuseConfig()

    with pytest.raises(dataclasses.FrozenInstanceError):
        config.reuse_mode = "off"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"reuse_mode": "sparse"}, "reuse_mode must be one of"),
        ({"patch_size": 0}, "patch_size must be positive"),
        ({"refresh_every": -1}, "refresh_every must be non-negative"),
        ({"verify_every": -1}, "verify_every must be non-negative"),
        ({"strict_tau": {"top": -0.1}}, "strict_tau values must be non-negative"),
        ({"strict_tau_default": -0.1}, "strict_tau_default must be non-negative"),
    ],
)
def test_settings_that_would_make_reuse_meaningless_are_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        KVReuseConfig(**kwargs)
