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


"""LIBERO-PRO's pre-generated perturbations, using the LIBERO observation and control conventions."""

from collections.abc import Callable
from functools import partial
from typing import Any

from libero.libero.envs.bddl_utils import get_problem_info

from .libero import LiberoEnv, canonical_observation, env_fns as _env_fns, sim_settings

__all__ = ["canonical_observation", "env_fns", "sim_settings"]

# Episode budgets from LIBERO-PRO. Only these four perturbations ship with paired initial states.
_MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
_VARIANTS = ("lan", "object", "swap", "task")


def _make_pro_env(make_env: Callable[[], LiberoEnv]) -> LiberoEnv:
    env = make_env()
    # PRO keeps the original filename even when the goal changes. Read the same instruction as
    # OffScreenRenderEnv before the vector environment collects its metadata, without starting EGL.
    instruction = get_problem_info(env._task_bddl_file)["language_instruction"].strip()
    if not instruction:
        raise ValueError(f"Missing LIBERO-PRO instruction in {env._task_bddl_file}")
    env.task_description = instruction
    return env


def env_fns(
    task: str,
    n_envs: int,
    episode_length: int | None = None,
    is_libero_plus: bool = False,
    **kwargs: Any,
) -> dict[str, dict[int, list[Callable[[], LiberoEnv]]]]:
    """Build factories for one or more full PRO suite names, e.g. `libero_goal_lan,libero_10_task`."""
    if is_libero_plus:
        raise ValueError("LIBERO-PRO and LIBERO-plus require separate simulator installations.")
    suites = [name.strip() for name in task.split(",") if name.strip()]
    if not suites:
        raise ValueError("Specify a LIBERO-PRO suite, e.g. 'libero_goal_lan'.")

    result: dict[str, dict[int, list[Callable[[], LiberoEnv]]]] = {}
    for name in suites:
        base, _, variant = name.rpartition("_")
        if base not in _MAX_STEPS or variant not in _VARIANTS:
            raise ValueError(
                f"Unknown LIBERO-PRO suite '{name}'. Use one of {', '.join(_MAX_STEPS)} "
                f"with a suffix from {', '.join(_VARIANTS)}, e.g. 'libero_goal_task'."
            )
        steps = _MAX_STEPS[base] if episode_length is None else episode_length
        factories = _env_fns(task=name, n_envs=n_envs, episode_length=steps, **kwargs)
        result[name] = {
            task_id: [partial(_make_pro_env, make_env) for make_env in group]
            for task_id, group in factories[name].items()
        }
    return result
