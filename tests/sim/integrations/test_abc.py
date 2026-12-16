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

"""The ABC integration on a stand-in for abc_sim."""

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

CAMERAS = ("top", "left", "right")


class FakeWorld:
    """abc_sim's env for one task: success on the 4th step, a new instruction from the 2nd."""

    def __init__(self, task, **kwargs):
        self.task, self.kwargs = task, kwargs
        self.prompt = "find the boxed food"
        self.resets, self.actions, self.closed = [], [], False

    def _obs(self):
        height, width = self.kwargs["camera_height"], self.kwargs["camera_width"]
        images = {name: np.full((3, height, width), CAMERAS.index(name), np.uint8) for name in CAMERAS}
        state = np.arange(14, dtype=np.float32) + len(self.actions)
        return {"images": images, "state": state, "prompt": self.prompt}

    def forget_arm_state(self):
        pass

    def reset(self, seed=None, randomize=True):
        self.resets.append(seed)
        self.actions = []
        return self._obs(), {}

    def step(self, action):
        self.actions.append(np.asarray(action).copy())
        if len(self.actions) == 2:
            # A task runtime advancing its instruction mid-episode (multi-drawer search).
            self.prompt = "find the measuring cup"
        success = len(self.actions) >= 4
        return self._obs(), float(success), success, False, {"task_success": success}

    def close(self):
        self.closed = True


@pytest.fixture
def worlds(monkeypatch):
    """Import the integration against a stand-in abc_sim; return the worlds it builds."""
    built = []

    def make_env(task, **kwargs):
        built.append(FakeWorld(task, **kwargs))
        return built[-1]

    abc_sim = ModuleType("abc_sim")
    abc_sim.make_env = make_env
    abc_sim.resolve_task = lambda name: SimpleNamespace(env_task=name)
    abc_sim.list_task_specs = lambda: [
        SimpleNamespace(name=n) for n in ("multi_drawer_search", "put_relative")
    ]
    monkeypatch.setitem(sys.modules, "abc_sim", abc_sim)
    return built


def test_abc_tasks_run_as_lerobot_vector_envs(worlds):
    from lerobot.envs.configs import AbcEnvConfig
    from lerobot.sim import SimSettings
    from lerobot.sim.integrations.abc import JOINT_NAMES
    from lerobot.sim.local_vector_env import LocalVectorEnv

    with pytest.raises(ValueError, match="Unknown ABC tasks"):
        LocalVectorEnv(SimSettings(**AbcEnvConfig(task="make_coffee").sim_settings()))
    config = AbcEnvConfig(
        task="multi_drawer_search", episode_length=10, observation_height=4, observation_width=6
    )
    env = LocalVectorEnv(SimSettings(**config.sim_settings()), num_envs=2)
    try:
        descriptor = env.descriptor
        assert descriptor.tasks == {"multi_drawer_search": [0]}
        assert (descriptor.fps, descriptor.control_mode) == (30, "position")
        assert {f.name: f.shape for f in descriptor.features} == {
            **{f"observation.images.{name}": (4, 6, 3) for name in CAMERAS},
            "observation.state": (14,),
        }
        assert tuple(descriptor.action_feature.names) == JOINT_NAMES

        obs, info = env.reset(seed=[3, 4])
        assert [world.resets for world in worlds] == [[3], [4]]
        assert worlds[0].kwargs["chunk_dim"] == 1 and worlds[0].kwargs["terminate_on_success"]
        assert info["task"] == ("find the boxed food",) * 2
        # abc_sim's CHW frames become HWC images, its state the 14-D joint state.
        np.testing.assert_array_equal(obs["observation.images.right"], np.full((2, 4, 6, 3), 2, np.uint8))
        np.testing.assert_allclose(obs["observation.state"][0], np.arange(14))

        action = np.tile(np.linspace(-1, 1, 14, dtype=np.float32), (2, 1))
        for _ in range(3):
            obs, reward, terminated, truncated, info = env.step(action)
        # Each step plays the joint action as abc_sim takes it, unchanged.
        np.testing.assert_array_equal(worlds[0].actions[-1], action[0])
        assert info["task"] == ("find the measuring cup",) * 2
        assert not terminated.any() and not info["is_success"].any()

        obs, reward, terminated, truncated, info = env.step(action)
        assert terminated.all() and info["is_success"].all()
        np.testing.assert_allclose(info["metrics"]["task_reward"], 1.0)
        # A finished env is not stepped again.
        env.step(action)
        assert len(worlds[0].actions) == 4
    finally:
        env.close()
    assert all(world.closed for world in worlds)
