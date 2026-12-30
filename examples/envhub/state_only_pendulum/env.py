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

"""Local state-only EnvHub with native RGB rendering; no Hub repository or credentials required.

Run from the LeRobot checkout (pygame-ce supplies Gymnasium's renderer):
    uv run --extra pygame-dep python examples/envhub/state_only_pendulum/env.py
    uv run --extra pygame-dep python examples/envhub/state_only_pendulum/env.py --async-envs
"""

import argparse
from functools import partial
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from lerobot.envs import HubEnvConfig, make_env as make_lerobot_env
from lerobot.utils.constants import OBS_STATE


class StateOnlyPendulum(gym.ObservationWrapper):
    """Keep all three Pendulum state values, exposed as `agent_pos`, without image observations."""

    def __init__(self, max_episode_steps: int) -> None:
        super().__init__(
            gym.make("Pendulum-v1", render_mode="rgb_array", max_episode_steps=max_episode_steps)
        )
        self.observation_space = gym.spaces.Dict({"agent_pos": self.env.observation_space})

    def observation(self, observation: np.ndarray) -> dict[str, np.ndarray]:
        return {"agent_pos": observation}


def sim_settings(task: str, **kwargs: Any) -> dict[str, Any]:
    """Declare the state and action features; rendering does not add an observation feature."""
    return {"fps": 20, "features": {OBS_STATE: (3,), "action": (1,)}}


def make_env(n_envs: int = 1, use_async_envs: bool = False) -> dict:
    """EnvHub entry point: the first slot ends at step 1, the others at step 5."""
    factories = [partial(StateOnlyPendulum, 1 if index == 0 else 5) for index in range(n_envs)]
    vector_cls = gym.vector.AsyncVectorEnv if use_async_envs else gym.vector.SyncVectorEnv
    return {"pendulum": {0: vector_cls(factories)}}


def verify(use_async_envs: bool = False) -> None:
    """Check the real LeRobot factory against plain Gymnasium, including the terminal frames."""
    config = HubEnvConfig(hub_path=str(Path(__file__).parent.resolve()), trust_remote_code=True)
    env = make_lerobot_env(config, n_envs=2, use_async_envs=use_async_envs)["pendulum"][0]
    references = [
        gym.make("Pendulum-v1", render_mode="rgb_array", max_episode_steps=limit) for limit in (1, 5)
    ]
    try:
        seeds = [3, 4]
        expected = np.stack([ref.reset(seed=seed)[0] for ref, seed in zip(references, seeds, strict=True)])
        obs, _ = env.reset(seed=seeds)
        assert set(obs) == {OBS_STATE}
        assert obs[OBS_STATE].dtype == np.float32
        np.testing.assert_array_equal(obs[OBS_STATE], expected)
        initial_obs = obs[OBS_STATE].copy()
        initial_frames = tuple(frame.copy() for frame in env.render())
        assert len(initial_frames) == 2
        assert all(frame.shape == (500, 500, 3) and frame.dtype == np.uint8 for frame in initial_frames)
        for actual, ref in zip(initial_frames, references, strict=True):
            np.testing.assert_array_equal(actual, ref.render())

        actions = np.full((2, 1), 2.0, dtype=np.float32)
        terminal_frame = None
        previous_frames = initial_frames
        for step in range(1, 6):
            expected_rewards = []
            for index, (ref, limit) in enumerate(zip(references, (1, 5), strict=True)):
                if step <= limit:
                    expected[index], reward, _, _, _ = ref.step(actions[index])
                else:
                    reward = 0.0
                expected_rewards.append(reward)
            obs, reward, terminated, truncated, info = env.step(actions)
            assert set(obs) == {OBS_STATE}
            np.testing.assert_array_equal(obs[OBS_STATE], expected)
            np.testing.assert_allclose(reward, expected_rewards, rtol=1e-6)
            assert not terminated.any()
            assert truncated.tolist() == [True, step == 5]
            assert info["elapsed_steps"].tolist() == [1, step]
            frames = env.render()
            for actual, ref in zip(frames, references, strict=True):
                np.testing.assert_array_equal(actual, ref.render())
            if step == 1:
                terminal_frame = frames[0].copy()
                assert not np.array_equal(terminal_frame, initial_frames[0])
            else:
                np.testing.assert_array_equal(frames[0], terminal_frame)
                assert not np.array_equal(frames[1], previous_frames[1])
            previous_frames = frames

        obs, _ = env.reset(seed=seeds)
        assert set(obs) == {OBS_STATE}
        np.testing.assert_array_equal(obs[OBS_STATE], initial_obs)
        for actual, initial in zip(env.render(), initial_frames, strict=True):
            np.testing.assert_array_equal(actual, initial)
        mode = "async" if use_async_envs else "sync"
        print(
            f"{mode}: state preserved; 2 x 500x500 RGB uint8 frames; terminal frame retained; seeded reset OK"
        )
    finally:
        env.close()
        for ref in references:
            ref.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--async-envs", action="store_true", help="Run LeRobot's independent worker processes"
    )
    verify(parser.parse_args().async_envs)
