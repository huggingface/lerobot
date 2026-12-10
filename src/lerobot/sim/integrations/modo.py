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

"""Modo Push-T: push a T-shaped block onto a target in MuJoCo (https://github.com/CLICKPCLICK/modo-sim).

The env is `modo_sim.integrations.lerobot.ModoPushTLeRobotEnv` from the `modo-sim` package. It already
returns LeRobot's observation keys, so the shared `canonical_observation` adapter maps them:

| env key             | LeRobot key                       | value                                       |
| ------------------- | --------------------------------- | ------------------------------------------- |
| `pixels`            | `observation.image`               | overhead camera, HWC `uint8` (128x128)      |
| `agent_pos`         | `observation.state`               | pusher x, y in metres                       |
| `environment_state` | `observation.environment_state`   | pusher x, y, vx, vy; T-block x, y, cos yaw, |
|                     |                                   | sin yaw, vx, vy, yaw rate (11 values)       |

The action is the pusher's target position in [-1, 1] (the workspace spans +/-0.315 m), or with
`action_mode="delta"` a move of up to 0.02 m per step. The env steps at 50 Hz, reports success in
`info["is_success"]` (the block covers 95% of the target) and the coverage and IoU in `info["metrics"]`.
"""

from collections.abc import Callable
from functools import partial
from typing import Any

import gymnasium as gym
from modo_sim.integrations.lerobot import make_env as make_modo_env

from .utils import canonical_observation

__all__ = ["canonical_observation", "env_fns", "sim_settings"]

TASK = "ModoPushT-v0"
OBS_TYPES = (
    "pixels",
    "pixels_agent_pos",
    "environment_state_agent_pos",
    "pixels_environment_state_agent_pos",
)
STATE_NAMES = ("pusher_x", "pusher_y")
ACTION_NAMES = {"position": ("target_x", "target_y"), "delta": ("dx", "dy")}


def _make_env(gym_kwargs: dict[str, Any], instruction: str | None) -> gym.Env:
    return make_modo_env(TASK, instruction=instruction, **gym_kwargs)


def env_fns(
    task: str,
    n_envs: int,
    gym_kwargs: dict[str, Any] | None = None,
    instruction: str | None = None,
) -> dict[str, dict[int, list[Callable[[], gym.Env]]]]:
    """Return `n_envs` factories of the Modo Push-T env, as `{"ModoPushT-v0": {0: [factory, ...]}}`.

    `instruction`, when given, replaces the env's own task description (the dataset's instruction).
    """
    if task and task != TASK:
        raise ValueError(f"Unknown Modo task {task!r}; available: {TASK!r}")
    factory = partial(_make_env, dict(gym_kwargs or {}), instruction)
    return {TASK: {0: [factory] * n_envs}}


def sim_settings(task: str, gym_kwargs: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
    """Return Modo's fps, control mode, state and action names, robot type and feature shapes."""
    gym_kwargs = gym_kwargs or {}
    action_mode = gym_kwargs.get("action_mode", "position")
    obs_type = gym_kwargs.get("obs_type", "pixels_agent_pos")
    if action_mode not in ACTION_NAMES:
        raise ValueError(f"Unknown Modo action_mode {action_mode!r}; expected one of {sorted(ACTION_NAMES)}")
    if obs_type not in OBS_TYPES:
        raise ValueError(f"Unknown Modo obs_type {obs_type!r}; expected one of {OBS_TYPES}")
    height = int(gym_kwargs.get("observation_height", 128))
    width = int(gym_kwargs.get("observation_width", 128))
    features: dict[str, tuple[int, ...]] = {}
    if obs_type.startswith("pixels"):
        features["observation.image"] = (height, width, 3)
    if obs_type.endswith("agent_pos"):
        features["observation.state"] = (len(STATE_NAMES),)
    if "environment_state" in obs_type:
        features["observation.environment_state"] = (11,)
    features["action"] = (2,)
    return {
        "fps": 50,
        "control_mode": action_mode,
        "state_names": STATE_NAMES,
        "action_names": ACTION_NAMES[action_mode],
        "robot_type": "modo_pusher",
        "features": features,
    }
