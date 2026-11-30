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

"""Replay a two-camera episode through the evaluator, from a fine-tuned checkpoint."""

import json
import sys
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from safetensors.torch import load_file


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
def test_train_save_load_and_eval(tmp_path, monkeypatch, restore_torch_backend_flags, tiny_bundle, encoders):
    pytest.importorskip("datasets")
    pytest.importorskip("accelerate")
    from lerobot.configs.accelerator import FSDPConfig
    from lerobot.datasets import LeRobotDataset
    from lerobot.distributed import set_fsdp_wrap_modules
    from lerobot.policies.motubrain2.modeling_motubrain2 import Motubrain2Policy
    from lerobot.scripts import lerobot_eval
    from lerobot.scripts.lerobot_train import train
    from tests.fixtures.toy_env import ToyEnvConfig

    def check_wrap_units(accelerator, policy):
        plugin = FSDPConfig().build_plugin()
        set_fsdp_wrap_modules(SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin)), policy)
        plugin.set_auto_wrap_policy(policy)
        assert plugin.transformer_cls_names_to_wrap == [type(policy.dit.blocks[0]).__name__]
        set_fsdp_wrap_modules(accelerator, policy)

    monkeypatch.setattr("lerobot.scripts.lerobot_train.set_fsdp_wrap_modules", check_wrap_units)
    root = tmp_path / "dataset"
    images = {
        f"observation.images.{v}": {
            "dtype": "image",
            "shape": (4, 4, 3),
            "names": ["height", "width", "channels"],
        }
        for v in _MemoryEnv.cameras
    }
    data = LeRobotDataset.create(
        "test/motubrain2",
        fps=10,
        root=root,
        use_videos=False,
        features={**images, "action": {"dtype": "float32", "shape": (4,), "names": ["a", "b", "c", "d"]}},
    )
    for tick in range(8):
        data.add_frame(
            {
                **{key: np.full((4, 4, 3), tick, np.uint8) for key in images},
                "task": _MemoryEnv.task_description,
                "action": np.ones(4, np.float32),
            }
        )
    data.save_episode()
    data.finalize()

    output = tmp_path / "train"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lerobot-train",
            f"--policy.path={tiny_bundle}",
            "--policy.device=cpu",
            "--policy.push_to_hub=false",
            f"--dataset.root={root}",
            "--dataset.repo_id=test/motubrain2",
            f"--output_dir={output}",
            "--num_workers=0",
            "--batch_size=2",
            "--steps=2",
            "--save_freq=2",
            "--env_eval_freq=0",
        ],
    )
    train()
    saved = output / "checkpoints/last/pretrained_model"
    initial = load_file(tiny_bundle / "model.safetensors")["action_output.output.weight"]
    learned = load_file(saved / "model.safetensors")["action_output.output.weight"]
    assert not torch.equal(initial, learned)
    assert encoders.tasks and set(encoders.tasks) == {_MemoryEnv.task_description}
    # The dataset provides a current + future clip and a separate anchor + history clip.
    assert all(clip.shape == (2, 3, 5, 4, 4) for clip in encoders.videos)
    encoders.videos.clear()
    encoders.tasks.clear()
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
            f"--policy.path={saved}",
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

    # Replay through the saved policy with the same seed, controller units, queue and episode reset.
    restored = Motubrain2Policy.from_pretrained(saved, device="cpu")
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
