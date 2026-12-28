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

"""Unit tests for the SIMPLER integration.

SIMPLER runs on SAPIEN (Vulkan), so tests stub the ``simpler_env`` package; the env factories and
observation conversion run without it.
"""

import sys
from types import ModuleType

import gymnasium as gym
import numpy as np
import pytest

from lerobot.envs.configs import SimplerEnvConfig
from lerobot.sim import SimSettings
from tests.utils import resolve_without_simulator


def _stub_simpler_env(monkeypatch):
    """Register a ``simpler_env`` stub whose ``make`` returns SIMPLER-shaped observations."""

    class FakeSIM(gym.Env):
        def __init__(self, task):
            self.task = task
            self.robot_uid = "widowx" if task.startswith("widowx") else "google_robot_static"
            self._step = 0
            self.closed = False

        def _camera(self):
            return "3rd_view_camera" if "widowx" in self.robot_uid else "overhead_camera"

        def reset(self, seed=None, options=None):
            self._step = 0
            return self._obs(success=False), {}

        def _obs(self, success):
            camera = self._camera()
            qpos = np.arange(11 if "google_robot" in self.robot_uid else 8, dtype=np.float32)
            return {
                "image": {camera: {"rgb": np.zeros((256, 256, 3), dtype=np.uint8)}},
                "extra": {"tcp_pose": np.array([0.1, 0.2, 0.3, 0, 0, 0, 1], dtype=np.float32)},
                "agent": {"qpos": qpos},
                "success": success,
            }

        def step(self, action):
            assert action.shape == (7,)
            self._step += 1
            success = self._step >= 2
            return self._obs(success), float(success), success, False, {"success": success}

        def get_language_instruction(self):
            return "pick up the cube"

        def close(self):
            self.closed = True

    stub = ModuleType("simpler_env")
    stub.ENVIRONMENTS = ["google_robot_pick_coke_can", "widowx_stack_cube"]
    stub.make = lambda task, **kwargs: FakeSIM(task)

    monkeypatch.setitem(sys.modules, "simpler_env", stub)
    return stub


def test_simpler_env_config_defaults():
    cfg = SimplerEnvConfig()
    assert cfg.task == "google_robot_pick_coke_can"
    assert cfg.fps == 3
    assert cfg.type == "simpler"


def test_simpler_rejects_nonpositive_fps():
    with pytest.raises(ValueError, match="fps must be positive"):
        SimplerEnvConfig(fps=0)


def test_simpler_settings_name_the_robot_and_action():
    settings = SimplerEnvConfig(task="widowx_stack_cube").sim_settings()
    assert settings["kwargs"]["camera_name"] is None
    sim = resolve_without_simulator(SimSettings(**settings), pytest.MonkeyPatch(), "widowx_stack_cube")
    assert (sim.control_mode, sim.robot_type) == ("delta", "widowx")
    assert sim.action_names[0] == "eef.x"
    assert sim.fps == 3


@pytest.fixture
def simpler_env_config(monkeypatch):
    _stub_simpler_env(monkeypatch)
    return SimplerEnvConfig


def test_simpler_env_end_to_end(simpler_env_config, monkeypatch):
    from lerobot.envs.factory import make_env

    envs = make_env(SimplerEnvConfig(task="google_robot_pick_coke_can", episode_length=80), n_envs=1)
    env = envs["google_robot_pick_coke_can"][0]
    obs, _info = env.reset()
    assert obs["observation.images.image"].shape == (1, 256, 256, 3)
    assert obs["observation.state"].shape == (1, 8)
    assert env.latest.task == ("pick up the cube",)

    obs, reward, terminated, truncated, info = env.step(np.zeros((1, 7), dtype=np.float32))
    assert reward.shape == (1,)
    assert info["is_success"].tolist() == [False]
    env.close()


def test_simpler_camera_mapping_and_widowx_state(simpler_env_config):
    from lerobot.envs.factory import make_env

    envs = make_env(
        SimplerEnvConfig(
            task="widowx_stack_cube",
            camera_name_mapping={"3rd_view_camera": "image2"},
        ),
        n_envs=1,
    )
    env = envs["widowx_stack_cube"][0]
    obs, _info = env.reset()
    assert obs["observation.images.image2"].shape == (1, 256, 256, 3)
    assert obs["observation.state"].shape == (1, 8)
    # The two finger joint positions are the last two entries of the WidowX qpos.
    np.testing.assert_allclose(obs["observation.state"][0, 6:], [6.0, 7.0])
    env.close()
