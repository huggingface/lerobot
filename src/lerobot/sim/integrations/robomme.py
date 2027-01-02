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

"""RoboMME environment wrapper for LeRobot evaluation.

Wraps RoboMME's ``BenchmarkEnvBuilder`` in a Gymnasium env for LeRobot simulation.

RoboMME tasks:
  Counting:    BinFill, PickXtimes, SwingXtimes, StopCube
  Permanence:  VideoUnmask, VideoUnmaskSwap, ButtonUnmask, ButtonUnmaskSwap
  Reference:   PickHighlight, VideoRepick, VideoPlaceButton, VideoPlaceOrder
  Imitation:   MoveCube, InsertPeg, PatternLock, RouteStick

Dataset: lerobot/robomme (LeRobot v3.0, 1,600 episodes)
Install: the ``robomme_native`` stage of docker/Dockerfile.sim (Linux only; mani-skill and numpy pins clash)
Benchmark: https://github.com/RoboMME/robomme_benchmark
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

ROBOMME_TASKS = [
    "BinFill",
    "PickXtimes",
    "SwingXtimes",
    "StopCube",
    "VideoUnmask",
    "VideoUnmaskSwap",
    "ButtonUnmask",
    "ButtonUnmaskSwap",
    "PickHighlight",
    "VideoRepick",
    "VideoPlaceButton",
    "VideoPlaceOrder",
    "MoveCube",
    "InsertPeg",
    "PatternLock",
    "RouteStick",
]


class RoboMMEGymEnv(gym.Env):
    """Thin Gymnasium wrapper around a single RoboMME episode env."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        task: str = "PickXtimes",
        action_space_type: str = "joint_angle",
        dataset: str = "test",
        episode_idx: int = 0,
        max_steps: int = 300,
        front_camera_name: str = "camera1",
        wrist_camera_name: str = "camera2",
    ):
        super().__init__()
        from robomme.env_record_wrapper import BenchmarkEnvBuilder

        self._task = task
        self.task = task
        self.task_description = task
        self._action_space_type = action_space_type
        self._dataset = dataset
        self._episode_idx = episode_idx
        self._max_steps = max_steps
        self._max_episode_steps = max_steps
        self._front_camera_name = front_camera_name
        self._wrist_camera_name = wrist_camera_name

        self._builder = BenchmarkEnvBuilder(
            env_id=task,
            dataset=dataset,
            action_space=action_space_type,
            gui_render=False,
            max_steps=max_steps,
        )
        self._env = None
        self._last_raw_obs: dict | None = None

        action_dim = 8 if action_space_type == "joint_angle" else 7
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(action_dim,), dtype=np.float32)
        # `pixels` must be a nested Dict so `canonical_observation()` in
        # sim/integrations/utils.py picks it up and maps each camera to
        # `observation.images.<cam>`. A flat layout (`pixels/image`,
        # `pixels/wrist_image`) silently drops every image from the batch.
        self.observation_space = spaces.Dict(
            {
                "pixels": spaces.Dict(
                    {
                        front_camera_name: spaces.Box(0, 255, shape=(256, 256, 3), dtype=np.uint8),
                        wrist_camera_name: spaces.Box(0, 255, shape=(256, 256, 3), dtype=np.uint8),
                    }
                ),
                "agent_pos": spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32),
            }
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # A wrapper may be reset more than once when n_episodes > n_envs. Close
        # the previous SAPIEN environment before replacing it; otherwise every
        # reset retains Vulkan file descriptors and fence allocations.
        self.close()
        self._env = self._builder.make_env_for_episode(
            episode_idx=self._episode_idx,
            max_steps=self._max_steps,
        )
        try:
            obs, info = self._env.reset()
        except BaseException:
            self.close()
            raise
        self._last_raw_obs = obs
        task_goal = info.get("task_goal")
        if isinstance(task_goal, list | tuple):
            task_goal = task_goal[0] if task_goal else ""
        self.task_description = str(task_goal or self._task)
        return self._convert_obs(obs), self._convert_info(info)

    def close(self):
        """Release the underlying ManiSkill/SAPIEN environment immediately."""
        if self._env is not None:
            try:
                self._env.close()
            finally:
                self._env = None
        self._last_raw_obs = None

    def step(self, action):
        if self._env is None:
            raise RuntimeError("RoboMMEGymEnv must be reset before calling step().")
        obs, reward, terminated, truncated, info = self._env.step(action)
        self._last_raw_obs = obs

        terminated_bool = bool(terminated.item()) if hasattr(terminated, "item") else bool(terminated)
        truncated_bool = bool(truncated.item()) if hasattr(truncated, "item") else bool(truncated)

        status = info.get("status", "ongoing")
        is_success = status == "success"
        conv_info = self._convert_info(info)
        conv_info["is_success"] = is_success

        return self._convert_obs(obs), float(reward), terminated_bool, truncated_bool, conv_info

    def render(self) -> np.ndarray | None:
        """Return the front camera image from the last observation for video recording."""
        if self._last_raw_obs is None:
            return np.zeros((256, 256, 3), dtype=np.uint8)
        front = self._last_raw_obs.get("front_rgb_list")
        if front is None or (isinstance(front, list | tuple) and len(front) == 0):
            return np.zeros((256, 256, 3), dtype=np.uint8)
        frame = front[-1] if isinstance(front, list | tuple) else front
        return np.asarray(frame, dtype=np.uint8)

    def _convert_obs(self, obs: dict) -> dict:
        front_rgb = (
            obs["front_rgb_list"][-1] if isinstance(obs["front_rgb_list"], list) else obs["front_rgb_list"]
        )
        wrist_rgb = (
            obs["wrist_rgb_list"][-1] if isinstance(obs["wrist_rgb_list"], list) else obs["wrist_rgb_list"]
        )
        joint_state = (
            obs["joint_state_list"][-1]
            if isinstance(obs["joint_state_list"], list)
            else obs["joint_state_list"]
        )
        gripper_state = (
            obs["gripper_state_list"][-1]
            if isinstance(obs["gripper_state_list"], list)
            else obs["gripper_state_list"]
        )

        front_rgb = np.asarray(front_rgb, dtype=np.uint8)
        wrist_rgb = np.asarray(wrist_rgb, dtype=np.uint8)
        joint = np.asarray(joint_state, dtype=np.float32).flatten()[:7]
        gripper = np.asarray(gripper_state, dtype=np.float32).flatten()[:1]
        state = np.concatenate([joint, gripper])

        front_camera_name = getattr(self, "_front_camera_name", "camera1")
        wrist_camera_name = getattr(self, "_wrist_camera_name", "camera2")
        return {
            "pixels": {front_camera_name: front_rgb, wrist_camera_name: wrist_rgb},
            "agent_pos": state,
        }

    def _convert_info(self, info: dict) -> dict:
        return {
            "status": info.get("status", "ongoing"),
            "task_goal": info.get("task_goal", ""),
        }


def _make_env_fns(
    *,
    task: str,
    n_envs: int,
    action_space_type: str,
    dataset: str,
    episode_length: int,
    task_id: int,
    front_camera_name: str,
    wrist_camera_name: str,
) -> list[Callable[[], RoboMMEGymEnv]]:
    """Build n_envs factory callables for one RoboMME task id."""

    def _make_one(episode_index: int) -> RoboMMEGymEnv:
        return RoboMMEGymEnv(
            task=task,
            action_space_type=action_space_type,
            dataset=dataset,
            episode_idx=episode_index,
            max_steps=episode_length,
            front_camera_name=front_camera_name,
            wrist_camera_name=wrist_camera_name,
        )

    return [partial(_make_one, task_id + i) for i in range(n_envs)]


def env_fns(
    task: str,
    n_envs: int = 1,
    action_space_type: str = "joint_angle",
    dataset: str = "test",
    episode_length: int = 300,
    task_ids: list[int] | None = None,
    front_camera_name: str = "camera1",
    wrist_camera_name: str = "camera2",
) -> dict[str, dict[int, list[Callable[[], Any]]]]:
    """Return `n_envs` env factories per RoboMME task, as `{suite: {task_id: [factory, ...]}}`.

    `task` may be a single RoboMME task name (e.g. "PickXtimes") or a
    comma-separated list (e.g. "PickXtimes,BinFill,StopCube"). Each task
    becomes its own suite in the returned mapping.
    """
    if isinstance(n_envs, bool) or not isinstance(n_envs, int) or n_envs <= 0:
        raise ValueError(f"n_envs must be a positive int; got {n_envs}.")
    if isinstance(episode_length, bool) or not isinstance(episode_length, int) or episode_length <= 0:
        raise ValueError(f"episode_length must be a positive int; got {episode_length}.")

    if task_ids is None:
        task_ids = [0]
    elif len(task_ids) == 0:
        raise ValueError("`task_ids` must contain at least one task id.")

    task_names = [t.strip() for t in task.split(",") if t.strip()]
    if not task_names:
        raise ValueError("`task` must contain at least one RoboMME task name.")
    return {
        task_name: {
            task_id: _make_env_fns(
                task=task_name,
                n_envs=n_envs,
                action_space_type=action_space_type,
                dataset=dataset,
                episode_length=episode_length,
                task_id=task_id,
                front_camera_name=front_camera_name,
                wrist_camera_name=wrist_camera_name,
            )
            for task_id in task_ids
        }
        for task_name in task_names
    }


def sim_settings(task: str, **kwargs: Any) -> dict[str, Any]:
    """Return RoboMME's default fps, control mode, and state and action names."""
    joints = (*(f"joint_{i}.pos" for i in range(7)), "gripper.pos")
    joint_actions = kwargs.get("action_space_type", "joint_angle") == "joint_angle"
    return {
        "fps": 10,
        "control_mode": "position" if joint_actions else "eef_pose",
        "state_names": joints,
        "action_names": joints if joint_actions else (),
    }
