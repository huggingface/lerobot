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

from lerobot.sim.integrations.metaworld import (  # noqa: E402
    STICK_TASKS_WITH_THERMOS,
    THERMOS_SLIDE_JOINTS,
    MetaworldEnv,
)


@pytest.mark.parametrize("task", STICK_TASKS_WITH_THERMOS)
def test_stick_task_thermos_starts_still(task, monkeypatch) -> None:
    env = MetaworldEnv(task)
    # Skip rendering: the check only needs the simulator state.
    monkeypatch.setattr(env, "_format_raw_obs", lambda raw_obs: {})
    try:
        env.reset(seed=1000)
        inner = env._env
        model, data = inner.model, inner.data
        dofs = [int(model.joint(joint).dofadr[0]) for joint in THERMOS_SLIDE_JOINTS]

        # The lock pins MuJoCo 3.3.7 on Linux, where the reset leaves the thermos still. Give it the x
        # velocity that newer MuJoCo leaves after the hand reset, so the test fails without the fix
        # whatever the MuJoCo version.
        reset_hand = inner._reset_hand

        def reset_hand_and_push(*args, **kwargs):
            reset_hand(*args, **kwargs)
            data.qvel[dofs[0]] = 0.6

        monkeypatch.setattr(inner, "_reset_hand", reset_hand_and_push)
        env.reset(seed=1000)
        np.testing.assert_array_equal(data.qvel[dofs], 0.0)

        thermos = int(model.joint(THERMOS_SLIDE_JOINTS[0]).bodyid[0])
        np.testing.assert_array_equal(data.cvel[thermos], 0.0)
        start = data.xpos[thermos].copy()
        for _ in range(50):
            inner.step(np.zeros(4, dtype=np.float32))
        assert np.linalg.norm(data.xpos[thermos] - start) < 1e-3
    finally:
        env.close()
