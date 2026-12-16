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

"""ABC: bimanual YAM manipulation tasks in MuJoCo, from `abc_sim` (Tonghe-Zhang/abc-rigor, Apache-2.0).

Each task is its own suite of one task id. An env is abc_sim's own env: it takes abc_sim's 14-D joint action, steps
its physics at abc_sim's control rate, and scores the episode with abc_sim's evaluator.

Install: the ``abc_native`` stage of docker/Dockerfile.sim (abc_sim, its MuJoCo and the assets).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .utils import canonical_observation

__all__ = ["canonical_observation", "env_fns", "sim_settings"]

FPS = 30
# ABC's own sim eval horizon: 236 chunks of 15 actions (abc_minimal/config.py, SimEvalConfig.num_chunks).
EPISODE_LENGTH = 236 * 15
CAMERAS = ("top", "left", "right")
# abc_sim's 14-D state and action: per arm six joint positions (radians) and the gripper opening (0 closed, 1 open).
JOINT_NAMES = tuple(
    f"{arm}_{name}.pos"
    for arm in ("left", "right")
    for name in (*(f"joint{i}" for i in range(1, 7)), "gripper")
)


class AbcEnv(gym.Env):
    """One ABC task, as abc_sim runs it.

    The episode ends when abc_sim's evaluator reports success (terminated, successful), a failure the task can't
    recover from (terminated), or after `episode_length` steps (truncated).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": FPS}

    def __init__(
        self,
        task: str,
        episode_length: int = EPISODE_LENGTH,
        observation_height: int = 480,
        observation_width: int = 640,
    ) -> None:
        super().__init__()
        self.task = task
        self._max_episode_steps = episode_length
        self._size = (observation_height, observation_width)
        self.observation_space = spaces.Dict(
            {
                "pixels": spaces.Dict(
                    {name: spaces.Box(0, 255, (*self._size, 3), np.uint8) for name in CAMERAS}
                ),
                "agent_pos": spaces.Box(-np.inf, np.inf, (len(JOINT_NAMES),), np.float32),
            }
        )
        self.action_space = spaces.Box(-np.inf, np.inf, (len(JOINT_NAMES),), np.float32)
        self._env: Any = None
        self._steps = 0

    @property
    def task_description(self) -> str:
        """abc_sim's live prompt: a task can change it mid-episode (multi-drawer search)."""
        return str(self._env.prompt) if self._env is not None else self.task.replace("_", " ")

    def _ensure_env(self, seed: int | None) -> None:
        """Build the task's world on first use, so a worker process doesn't inherit a GL context."""
        if self._env is not None:
            return
        import abc_sim

        # In-hand transfer draws its object while it builds: seed that draw with the episode's seed.
        options = {"seed": seed} if abc_sim.resolve_task(self.task).env_task == "inhand_transfer" else {}
        self._env = abc_sim.make_env(
            task=self.task,
            render_cameras=True,
            camera_backend="mujoco",
            camera_height=self._size[0],
            camera_width=self._size[1],
            chunk_dim=1,
            terminate_on_success=True,
            **options,
        )

    def _observation(self, obs: dict[str, Any]) -> dict[str, Any]:
        pixels = {
            name: np.ascontiguousarray(np.asarray(obs["images"][name]).transpose(1, 2, 0)) for name in CAMERAS
        }
        return {"pixels": pixels, "agent_pos": np.asarray(obs["state"], dtype=np.float32)}

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Sample the task's scene for `seed`, with the arms at their start pose."""
        super().reset(seed=seed)
        self._ensure_env(seed)
        self._env.forget_arm_state()
        obs, _ = self._env.reset(seed=seed, randomize=True)
        self._steps = 0
        return self._observation(obs), {"is_success": False}

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Play the joint action `action` for one control period."""
        obs, reward, terminated, _, info = self._env.step(np.asarray(action, dtype=np.float32))
        self._steps += 1
        success = bool(info.get("task_success", False))
        truncated = self._steps >= self._max_episode_steps and not terminated
        info = {"is_success": success, "metrics": {"task_reward": float(reward)}}
        return self._observation(obs), float(reward), bool(terminated), truncated, info

    def close(self) -> None:
        """Release the world."""
        if self._env is not None:
            self._env.close()
            self._env = None


def _tasks(task: str) -> list[str]:
    import abc_sim

    available = [spec.name for spec in abc_sim.list_task_specs()]
    names = [name.strip() for name in task.split(",") if name.strip()] or available
    unknown = [name for name in names if name not in available]
    if unknown:
        raise ValueError(f"Unknown ABC tasks: {unknown}. Available tasks: {available}")
    return names


def env_fns(
    task: str,
    n_envs: int,
    episode_length: int = EPISODE_LENGTH,
    observation_height: int = 480,
    observation_width: int = 640,
) -> dict[str, dict[int, list[Callable[[], AbcEnv]]]]:
    """Return `n_envs` env factories per ABC task, as `{task: {0: [factory, ...]}}`.

    Args:
        task: Comma-separated abc_sim task names, or empty for all of them.
        n_envs: Envs per task, each its own MuJoCo world.
        episode_length: Steps before an episode is truncated.
        observation_height, observation_width: Camera frame size.
    """
    if not isinstance(n_envs, int) or n_envs <= 0:
        raise ValueError(f"n_envs must be a positive int; got {n_envs}.")
    make = partial(
        AbcEnv,
        episode_length=episode_length,
        observation_height=observation_height,
        observation_width=observation_width,
    )
    return {name: {0: [partial(make, name)] * n_envs} for name in _tasks(task)}


def sim_settings(
    task: str, observation_height: int = 480, observation_width: int = 640, **kwargs: Any
) -> dict[str, Any]:
    """Return ABC's control rate, joint position control, state and action names and features."""
    cameras = {f"observation.images.{name}": (observation_height, observation_width, 3) for name in CAMERAS}
    return {
        "fps": FPS,
        "control_mode": "position",
        "state_names": JOINT_NAMES,
        "action_names": JOINT_NAMES,
        "features": {**cameras, "observation.state": (len(JOINT_NAMES),), "action": (len(JOINT_NAMES),)},
    }
