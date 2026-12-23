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

"""MetaWorld integration observations."""

from unittest.mock import MagicMock

import numpy as np

from tests.utils import import_without_simulator


def test_metaworld_observation_size_is_passed_to_the_underlying_env(monkeypatch):
    """A requested observation size reaches MetaWorld, so frames match the declared space."""
    metaworld = import_without_simulator("metaworld", monkeypatch)

    rendered = np.zeros((96, 160, 3), dtype=np.uint8)
    underlying = MagicMock()
    underlying.render.return_value = rendered
    underlying.reset.return_value = (np.zeros(4), {})
    env_class = MagicMock(return_value=underlying)
    mt1 = MagicMock()
    mt1.train_classes = {"push-v3": env_class}
    mt1.train_tasks = [object()]
    monkeypatch.setattr(metaworld.metaworld, "MT1", MagicMock(return_value=mt1))

    env = metaworld.MetaworldEnv(
        task="push-v3",
        obs_type="pixels",
        observation_width=160,
        observation_height=96,
    )
    observation, _ = env.reset()

    env_class.assert_called_once_with(
        render_mode="rgb_array",
        camera_name="corner2",
        width=160,
        height=96,
    )
    assert env.observation_space["pixels"].shape == (96, 160, 3)
    assert observation["pixels"].shape == (96, 160, 3)
