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

import numpy as np
import pytest

pytest.importorskip("metaworld")
mujoco = pytest.importorskip("mujoco")


@pytest.mark.parametrize("task", ["window-open-v3", "drawer-open-v3", "reach-v3"])
def test_metaworld_reset_forwards_derived_positions(task: str) -> None:
    """MetaworldEnv.reset() must sync data.xpos and data.site_xpos before rendering."""
    from lerobot.sim.integrations.metaworld import MetaworldEnv

    env = MetaworldEnv(task=task)
    try:
        env.reset(seed=10000)
        bodies_after_reset = env._env.data.xpos.copy()
        sites_after_reset = env._env.data.site_xpos.copy()

        mujoco.mj_forward(env._env.model, env._env.data)

        np.testing.assert_allclose(env._env.data.xpos, bodies_after_reset, atol=1e-7)
        np.testing.assert_allclose(env._env.data.site_xpos, sites_after_reset, atol=1e-7)
    finally:
        env.close()
