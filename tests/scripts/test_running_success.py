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

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("datasets")

from lerobot.processor import PolicyProcessorPipeline
from lerobot.processor.factory import make_policy_processor_pipelines
from lerobot.scripts import lerobot_eval
from lerobot.utils.constants import OBS_STATE

pytestmark = pytest.mark.dataset


@pytest.mark.parametrize("first_success", [False, True])
def test_running_success_ignores_autoreset_episodes(monkeypatch, first_success):
    """A short slot's next episode must not change the displayed success of its first episode."""

    class Env(gym.Env):
        task = "move"
        task_description = "move"
        _max_episode_steps = 5
        observation_space = gym.spaces.Dict({"agent_pos": gym.spaces.Box(-10, 10, (6,), np.float32)})
        action_space = gym.spaces.Box(-1, 1, (6,), np.float32)

        def __init__(self, short):
            self.short = short
            self.episode = -1

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.episode += 1
            self.tick = 0
            return {"agent_pos": np.zeros(6, np.float32)}, {}

        def step(self, action):
            self.tick += 1
            terminal = self.tick == (2 if self.short else 5)
            success = (self.episode > 0 or first_success) if self.short else terminal
            return {"agent_pos": np.zeros(6, np.float32)}, 0.0, terminal, False, {"is_success": success}

    class Policy(nn.Module):
        def reset(self):
            pass

        def select_action(self, observation):
            return torch.zeros((observation[OBS_STATE].shape[0], 6))

    class Progress:
        disable = False

        def __init__(self):
            self.rates = []

        def set_postfix(self, value):
            self.rates.append(value["running_success_rate"])

        def update(self):
            pass

        def close(self):
            pass

    progress = Progress()
    monkeypatch.setattr(lerobot_eval, "trange", lambda *args, **kwargs: progress)
    preprocessor, postprocessor = make_policy_processor_pipelines([], [])
    env = gym.vector.SyncVectorEnv([lambda: Env(True), lambda: Env(False)])
    try:
        result = lerobot_eval.rollout(
            env,
            Policy(),
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            env_preprocessor=PolicyProcessorPipeline(steps=[]),
            env_postprocessor=PolicyProcessorPipeline(steps=[]),
            seeds=[0, 1],
        )
    finally:
        env.close()

    expected = ["50.0%"] * 4 + ["100.0%"] if first_success else ["0.0%"] * 4 + ["50.0%"]
    assert progress.rates == expected
    # Preserve raw rollout data; only the displayed accumulator excludes the reset episode.
    assert result["success"][0, 3].item() is True
    assert result["done"].tolist() == [
        [False, True, True, True, True],
        [False, False, False, False, True],
    ]
