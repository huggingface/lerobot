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

"""SIMPLER: real-to-sim evaluation environments for Google Robot and WidowX (ManiSkill2/SAPIEN).

SIMPLER's environments are registered by importing ``simpler_env``. Each one exposes one or two
cameras and a 7-D action: end-effector delta position (3), axis-angle delta rotation (3) and a
normalised gripper command (1). ``tcp_pose`` (position + xyzw quaternion) is part of every
observation; it is converted to LeRobot's 8-D state (position + axis-angle + gripper command).

Install: ``pip install -e ".[simpler]"`` (see docs/source/simpler.mdx).
Benchmark: https://github.com/simpler-env/SimplerEnv
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .utils import canonical_observation as _canonical_observation, parse_camera_names

__all__ = ["canonical_observation", "env_fns", "sim_settings"]

logger = logging.getLogger(__name__)

# SIMPLER actions are deltas of the end-effector pose and a gripper command in [-1, 1].
ACTION_DIM = 7
ACTION_LOW = -1.0
ACTION_HIGH = 1.0

# Native SIMPLER control rate. Most tasks run at 3 Hz; put-on-table (WidowX) tasks at 5 Hz.
DEFAULT_FPS = 3
PUT_ON_FPS = 5

CAMERAS_BY_ROBOT = {
    "google_robot": "overhead_camera",
    "widowx": "3rd_view_camera",
}


def _robot_of(task: str) -> str:
    """Name the robot a SIMPLER task runs, from its task name."""
    if task.startswith("google_robot"):
        return "google_robot"
    if task.startswith("widowx"):
        return "widowx"
    raise ValueError(f"Unknown SIMPLER robot in task {task!r}; expected a google_robot or widowx task.")


def _quat_to_axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternions to axis-angle, like robosuite's ``quat2axisangle``."""
    quat = np.asarray(quat, dtype=np.float32)
    w = np.clip(quat[..., 3], -1, 1)
    den = np.sqrt(np.maximum(1 - w * w, 0))
    scale = np.divide(2 * np.arccos(w), den, out=np.zeros_like(den), where=den > 1e-10)
    return (quat[..., :3] * scale[..., None]).astype(np.float32)


def canonical_observation(obs: dict[str, Any]) -> dict[str, np.ndarray]:
    """Map a SIMPLER observation to LeRobot keys.

    SIMPLER's raw observation has ``image`` cameras (``rgb`` key per camera), ``agent`` (robot
    joints) and ``extra`` (``tcp_pose``). The wrapper's ``_convert_obs`` flattens it to
    ``pixels`` plus ``agent_pos`` so it can be passed to the shared adapter.
    """
    return _canonical_observation(obs)


def sim_settings(task: str, **kwargs: Any) -> dict[str, Any]:
    """Return SIMPLER's control rate, delta end-effector control and state names."""
    robot = _robot_of(task)
    pose = ("eef.x", "eef.y", "eef.z", "eef.axis_angle.x", "eef.axis_angle.y", "eef.axis_angle.z")
    fps = PUT_ON_FPS if "_on_" in task and robot == "widowx" else DEFAULT_FPS
    return {
        "fps": kwargs.get("fps", fps),
        "control_mode": "delta",
        "state_names": (*pose, "gripper.left.pos", "gripper.right.pos"),
        "action_names": (*pose, "gripper.command"),
        "robot_type": robot,
    }


class SimplerEnv(gym.Env):
    """Gymnasium wrapper around one SIMPLER environment task."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": DEFAULT_FPS}

    def __init__(
        self,
        task: str,
        episode_length: int | None = None,
        observation_height: int = 256,
        observation_width: int = 256,
        camera_name: str | Sequence[str] | None = None,
        camera_name_mapping: dict[str, str] | None = None,
        rgb_overlay_path: str | None = None,
        render_mode: str = "rgb_array",
        n_envs: int = 1,
    ):
        super().__init__()
        if n_envs <= 0:
            raise ValueError(f"n_envs must be positive, got {n_envs}")
        self.task = task
        self.robot = _robot_of(task)
        self.render_mode = render_mode
        self.observation_height = observation_height
        self.observation_width = observation_width
        self.rgb_overlay_path = rgb_overlay_path
        if camera_name is None:
            camera_name = CAMERAS_BY_ROBOT[self.robot]
        self.camera_name = parse_camera_names(camera_name)
        self.camera_name_mapping = camera_name_mapping or {
            name: ("image" if index == 0 else f"image{index + 1}")
            for index, name in enumerate(self.camera_name)
        }
        self._episode_length = episode_length
        self._env: gym.Env | None = None
        self._last_raw_obs: dict[str, Any] | None = None
        self._max_episode_steps = episode_length or 80
        self.task_description = task

        images = {
            self.camera_name_mapping[name]: spaces.Box(
                low=0,
                high=255,
                shape=(observation_height, observation_width, 3),
                dtype=np.uint8,
            )
            for name in self.camera_name
        }
        self.observation_space = spaces.Dict(
            {
                "pixels": spaces.Dict(images),
                "agent_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32),
            }
        )
        self.action_space = spaces.Box(
            low=ACTION_LOW, high=ACTION_HIGH, shape=(ACTION_DIM,), dtype=np.float32
        )

    def _make_simulator(self) -> gym.Env:
        import simpler_env

        kwargs: dict[str, Any] = {"obs_mode": "rgbd"}
        if self.rgb_overlay_path is not None:
            kwargs["rgb_overlay_path"] = self.rgb_overlay_path
        env = simpler_env.make(self.task, **kwargs)
        if self._episode_length is not None:
            env = gym.wrappers.TimeLimit(env, max_episode_steps=self._episode_length)
        return env

    def _ensure_env(self) -> None:
        if self._env is None:
            self._env = self._make_simulator()

    def _format_raw_obs(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        images = {
            self.camera_name_mapping[name]: np.asarray(raw_obs["image"][name]["rgb"], dtype=np.uint8)
            for name in self.camera_name
        }
        tcp_pose = raw_obs.get("extra", {}).get("tcp_pose")
        if tcp_pose is None:
            tcp_pose = raw_obs.get("tcp_pose")
        if tcp_pose is None:
            raise ValueError(
                f"SIMPLER observation for task {self.task!r} has no tcp_pose; "
                "the LeRobot adapter needs the end-effector pose as state."
            )
        tcp_pose = np.asarray(tcp_pose, dtype=np.float32)
        position = tcp_pose[..., :3]
        quat = tcp_pose[..., 3:7]
        # The two finger joints are the last arm joints before the head joints on Google Robot and
        # the final two joints on WidowX (the order matches `get_gripper_closedness` upstream).
        agent = raw_obs.get("agent", {})
        qpos = np.asarray(agent.get("qpos", []), dtype=np.float32).reshape(-1)
        if self.robot == "google_robot" and qpos.size >= 11:
            gripper = qpos[-4:-2]
        elif self.robot == "widowx" and qpos.size >= 8:
            gripper = qpos[-2:]
        else:
            gripper = np.zeros(2, dtype=np.float32)
        state = np.concatenate(
            [position, _quat_to_axisangle(quat), np.asarray(gripper, dtype=np.float32)], axis=-1
        ).astype(np.float32)
        return {"pixels": images, "agent_pos": state}

    def reset(self, *, seed=None, options=None):
        self._ensure_env()
        assert self._env is not None
        super().reset(seed=seed)
        raw_obs, _info = self._env.reset(seed=seed)
        self._last_raw_obs = raw_obs
        self.task_description = self._instruction()
        return self._format_raw_obs(raw_obs), {}

    def _get_base_env(self) -> gym.Env:
        env = self._env
        while isinstance(env, gym.Wrapper):
            env = env.env
        return env

    def _instruction(self) -> str:
        get_instruction = getattr(self._get_base_env(), "get_language_instruction", None)
        instruction = get_instruction() if callable(get_instruction) else self.task
        if instruction:
            self.task_description = str(instruction)
        return self.task_description

    def step(self, action: np.ndarray):
        self._ensure_env()
        assert self._env is not None
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (ACTION_DIM,):
            raise ValueError(f"SIMPLER expects a ({ACTION_DIM},) action, got {action.shape}")
        raw_obs, reward, terminated, truncated, info = self._env.step(action)
        self._last_raw_obs = raw_obs
        self._instruction()
        is_success = bool(info.get("success", terminated))
        info = dict(info)
        info["is_success"] = is_success
        return self._format_raw_obs(raw_obs), float(reward), bool(terminated), bool(truncated), info

    def render(self) -> np.ndarray | None:
        if self._last_raw_obs is None:
            return None
        pixels = self._format_raw_obs(self._last_raw_obs)["pixels"]
        return next(iter(pixels.values()))

    def close(self):
        if self._env is not None:
            try:
                self._env.close()
            finally:
                self._env = None
        self._last_raw_obs = None


def env_fns(
    task: str,
    n_envs: int,
    episode_length: int | None = None,
    observation_height: int = 256,
    observation_width: int = 256,
    camera_name: str | None = None,
    camera_name_mapping: dict[str, str] | None = None,
    rgb_overlay_path: str | None = None,
) -> dict[str, dict[int, list[Callable[[], Any]]]]:
    """Return ``n_envs`` SIMPLER factories per task, as ``{task: {0: [factory, ...]}}``.

    ``task`` may be a single SIMPLER environment name or a comma-separated list; each becomes its
    own suite. SIMPLER has no per-task integer IDs, so every suite uses task id ``0``.
    """
    if not isinstance(n_envs, int) or n_envs <= 0:
        raise ValueError(f"n_envs must be a positive int; got {n_envs}.")
    task_names = [name.strip() for name in str(task).split(",") if name.strip()]
    if not task_names:
        raise ValueError("task must contain at least one SIMPLER environment name.")
    for name in task_names:
        _robot_of(name)
    make = partial(
        SimplerEnv,
        episode_length=episode_length,
        observation_height=observation_height,
        observation_width=observation_width,
        camera_name=camera_name,
        camera_name_mapping=camera_name_mapping,
        rgb_overlay_path=rgb_overlay_path,
    )
    return {name: {0: [partial(make, task=name) for _ in range(n_envs)]} for name in task_names}
