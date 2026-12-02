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

"""Replay a two-camera episode through the evaluator, from an exported policy bundle."""

import json
import sys

import gymnasium as gym
import numpy as np
import pytest
import torch


class _MemoryEnv(gym.Env):
    task = "reach"
    task_description = "reach for the cup"
    _max_episode_steps = 5
    cameras = ("front", "wrist")
    observation_space = gym.spaces.Dict(
        {"pixels": gym.spaces.Dict({key: gym.spaces.Box(0, 255, (4, 4, 3), np.uint8) for key in cameras})}
    )
    action_space = gym.spaces.Box(-1000, 1000, (4,), np.float32)
    metadata = {"render_fps": 10}

    def __init__(self):
        self.actions = {}

    def render(self):
        return self._observation()["pixels"]["front"]

    def _observation(self):
        return {
            "pixels": {
                key: np.full((4, 4, 3), self.tick + i * 64, np.uint8) for i, key in enumerate(self.cameras)
            }
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.seed = 0 if seed is None else seed
        self.actions[str(self.seed)] = []
        self.tick = self.seed
        self.end = self.tick + self._max_episode_steps
        return self._observation(), {}

    def step(self, action):
        self.actions[str(self.seed)].append(action.tolist())
        self.tick += 1
        return self._observation(), 0.0, self.tick >= self.end, False, {}


@pytest.mark.dataset
def test_exported_policy_replays_episode_through_eval(
    tmp_path, monkeypatch, restore_torch_backend_flags, tiny_bundle, encoders
):
    pytest.importorskip("datasets")
    from lerobot.policies.motubrain2.modeling_motubrain2 import Motubrain2Policy
    from lerobot.scripts import lerobot_eval
    from tests.fixtures.toy_env import ToyEnvConfig

    sim = _MemoryEnv()
    monkeypatch.setattr(
        lerobot_eval, "make_env", lambda *a, **kw: {"reach": {0: gym.vector.SyncVectorEnv([lambda: sim])}}
    )
    evaluation = tmp_path / "eval"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lerobot-eval",
            f"--policy.path={tiny_bundle}",
            "--policy.device=cpu",
            f"--env.type={ToyEnvConfig().type}",
            "--eval.batch_size=1",
            "--eval.n_episodes=2",
            f"--output_dir={evaluation}",
            "--seed=4",
        ],
    )
    lerobot_eval.eval_main()
    metrics = json.loads((evaluation / "eval_info.json").read_text())
    assert metrics["overall"]["n_episodes"] == 2
    assert encoders.tasks == [_MemoryEnv.task_description] * 6
    # Three replans per episode, two VAE clips per camera, retaining the capture-time Memory.
    for ep, seed in enumerate((4, 5)):
        for replan, tick in enumerate((0, 2, 4)):
            i = 4 * (ep * 3 + replan)
            for camera_index, base in enumerate((seed, seed + 64)):
                current, history = encoders.videos[i + 2 * camera_index : i + 2 * camera_index + 2]
                frames = ((history[0, 0, :, 0, 0] + 1) * 127.5).round().tolist()
                assert frames == [base] + [base + max(0, tick + offset) for offset in (-4, -3, -2, -1)]
                assert round((current[0, 0, 0, 0, 0].item() + 1) * 127.5) == base + tick

    # Replay through the same exported policy with the same seed, controller units, queue and episode reset.
    restored = Motubrain2Policy.from_pretrained(tiny_bundle, device="cpu")
    for seed in (4, 5):
        restored.reset()
        for tick, actual_action in enumerate(sim.actions[str(seed)]):
            batch = {
                "task": [_MemoryEnv.task_description],
                **{
                    f"observation.images.{name}": torch.full(
                        (1, 3, 4, 4), seed + tick + 64 * i, dtype=torch.uint8
                    )
                    for i, name in enumerate(_MemoryEnv.cameras)
                },
            }
            expected = restored.select_action(batch)
            torch.testing.assert_close(torch.tensor(actual_action), expected[0])
        assert len(sim.actions[str(seed)]) == _MemoryEnv._max_episode_steps
