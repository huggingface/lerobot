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

"""RoboWild: 239 household manipulation tasks in 38 scenes, for mobile manipulators on Isaac Lab.

Each task is one suite of one task id. Isaac Lab steps every env of a task in one GPU world, so this integration
defines ``vector_env_fns``. The robot takes absolute joint-position targets (RoboWild's ``joint_position`` control
mode); episodes follow RoboWild's own low-level runner (``robowild.bench.env.IsaacLabEnvWrapper``): the same reset
warmup, a 600-step limit and success once the task's evaluator holds for 10 consecutive steps.

Install: the ``robowild_native`` stage of docker/Dockerfile.sim (Isaac Sim 6.0.1, Isaac Lab 3.0 beta 2).
Benchmark: https://github.com/xlang-ai/RoboWild
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from functools import partial
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from gymnasium.vector.utils import batch_space
from isaaclab.app import AppLauncher
from robowild.bench.env.isaaclab_env import _deactivate_asset_dome_lights
from robowild.robots import support_height
from robowild.tasks import list_tasks, load_task, make_env, make_env_cfg, prepare_task
from robowild.utils.extensions import ROBOWILD_EXTENSION_KIT_ARGS
from robowild.utils.isaaclab_compat import as_torch

from .utils import canonical_observation

# isaaclab.sim, Isaac Lab's action terms and robowild.envs load USD, which must come after Kit starts (or Kit's
# PhysX extensions fail to load): the methods that use them import them, as _update_app does omni.kit.app.

__all__ = ["canonical_observation", "sim_settings", "vector_env_fns"]

TASK_GROUP = "robowild"
CONTROL_MODE = "joint_position"
# RoboWild's IsaacLabEnvWrapper: an episode's step limit, and how many consecutive successful steps end it.
EPISODE_LENGTH = 600
SUCCESS_STEPS = 10
# Warmup steps after a reset, for robots without a settling base (RoboWild's IsaacLabEnvWrapper).
WARMUP_STEPS = 5
WARMUP_RENDERS = 10
SETUP_TIMEOUT_S = 300

# Physics runs at 240 Hz, with 48 physics steps per action (5 Hz). The pinned tasks 03-01 to 03-11 set a 120 Hz
# physics step and keep the 48 steps, so they act at 2.5 Hz.
PHYSICS_DT = 1 / 240
DECIMATION = 48
PHYSICS_120HZ_TASKS = frozenset(f"03-{i:02d}" for i in range(1, 12))

# Each robot's cameras (native height and width) and action layout under joint_position control, in
# Isaac Lab's action-term order. The state has the same names: each action term read back from the robot, in the
# term's own units.
ROBOTS: dict[str, dict[str, Any]] = {
    "Dexmate": {
        "cameras": {"head_cam": (400, 640), "wrist_cam_left": (400, 640), "wrist_cam_right": (400, 640)},
        "names": (
            *(f"L_arm_j{i}.pos" for i in range(1, 8)),
            "L_gripper_j1.pos",
            *(f"R_arm_j{i}.pos" for i in range(1, 8)),
            "R_gripper_j1.pos",
            "torso_j1.pos",
            "torso_j2.pos",
            "torso_j3.pos",
            "base.x",
            "base.y",
            "base.yaw",
            "head_j1.pos",
            "head_j2.pos",
            "head_j3.pos",
        ),
    },
    "Aloha": {
        "cameras": {"mid_cam": (480, 640), "wrist_cam_fl": (480, 640), "wrist_cam_fr": (480, 640)},
        "names": (
            *(f"fl_joint{i}.pos" for i in range(1, 7)),
            "gripper_left.pos",
            *(f"fr_joint{i}.pos" for i in range(1, 7)),
            "gripper_right.pos",
            "base.x",
            "base.y",
            "base.yaw",
        ),
    },
    "franka_mobile": {
        "cameras": {"left_cam": (480, 640), "right_cam": (480, 640), "wrist_cam": (480, 640)},
        "names": (
            *(f"panda_joint{i}.pos" for i in range(1, 8)),
            "gripper.pos",
            "joint_torso_height.pos",
            "base.x",
            "base.y",
            "base.yaw",
        ),
    },
}

# The Kit app Isaac Lab runs in: started once per process, on the first env, and kept for the next task's env.
_APP: Any = None


def _task_ids() -> list[str]:
    """Return RoboWild's task ids, from its task catalog (no Isaac Sim needed)."""
    return [task.task_id for task in list_tasks(TASK_GROUP)]


def _launch_app() -> None:
    global _APP
    if _APP is None:
        root = logging.getLogger()
        levels = {handler: handler.level for handler in root.handlers}
        _APP = AppLauncher(headless=True, enable_cameras=True, kit_args=ROBOWILD_EXTENSION_KIT_ARGS).app
        # Isaac Lab raises the handlers already installed to WARNING, which hides LeRobot's own logs.
        for handler, level in levels.items():
            handler.setLevel(level)


def _cameras(robot: str, cameras: str) -> list[str]:
    """Return the selected camera names of ``robot``: all of them when ``cameras`` is empty."""
    if robot not in ROBOTS:
        raise ValueError(
            f"Unknown RoboWild robot {robot!r}; joint-position control supports {sorted(ROBOTS)}"
        )
    available = list(ROBOTS[robot]["cameras"])
    names = [name.strip() for name in cameras.split(",") if name.strip()] or available
    unknown = [name for name in names if name not in available]
    if unknown:
        raise ValueError(f"RoboWild's {robot} has no cameras {unknown}; it has {available}")
    return names


def _update_app(count: int) -> None:
    import omni.kit.app

    app = omni.kit.app.get_app()
    for _ in range(count):
        app.update()


class RoboWildVectorEnv(gym.vector.VectorEnv):
    """``num_envs`` envs of one RoboWild task in one Isaac Lab world, with no autoreset.

    An env ends terminated once the task's evaluator has reported success for ``SUCCESS_STEPS`` consecutive steps.
    At the step limit, its success is the evaluator's result at that step. A finished env is frozen: it is held at
    its last command and left out of the evaluator's history until the next reset.
    """

    def __init__(
        self,
        task: str,
        num_envs: int,
        robot: str = "Dexmate",
        cameras: str = "",
        observation_height: int | None = None,
        observation_width: int | None = None,
        episode_length: int = EPISODE_LENGTH,
    ) -> None:
        _launch_app()
        prepared = prepare_task(load_task(TASK_GROUP, task))
        cfg = make_env_cfg(
            prepared, device="cuda:0", num_envs=num_envs, robot_type=robot, control_mode=CONTROL_MODE
        )
        # LeRobot owns the episode: no time out (it would reset before the evaluation) and no HDF5 recordings.
        cfg.terminations.time_out = None
        cfg.recorders = None
        self.env = make_env(prepared, cfg)
        _deactivate_asset_dome_lights(self.env.scene.stage, self.env.scene.env_prim_paths)
        _update_app(10)
        self._render(5)

        self.task_description = prepared.task.instruction
        self.num_envs = num_envs
        self.metadata = {
            "autoreset_mode": gym.vector.AutoresetMode.DISABLED,
            "render_fps": 1 / (cfg.sim.dt * cfg.decimation),
        }
        self._max_episode_steps = episode_length
        self._terms = [
            (name, self.env.action_manager.get_term(name)) for name in self.env.action_manager.active_terms
        ]
        names = self._names()
        if names != ROBOTS[robot]["names"]:
            raise RuntimeError(
                f"RoboWild's {robot} has the action layout {names}, not {ROBOTS[robot]['names']}"
            )
        self._cameras = _cameras(robot, cameras)
        self._image_size = (
            (observation_height, observation_width) if observation_height and observation_width else None
        )
        native = self.env.scene[self._cameras[0]].cfg
        height, width = self._image_size or (int(native.height), int(native.width))
        self.single_observation_space = spaces.Dict(
            {
                "pixels": spaces.Dict(
                    {name: spaces.Box(0, 255, (height, width, 3), np.uint8) for name in self._cameras}
                ),
                "agent_pos": spaces.Box(-np.inf, np.inf, (len(names),), np.float32),
            }
        )
        self.single_action_space = spaces.Box(-np.inf, np.inf, (len(names),), np.float32)
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self.action_space = batch_space(self.single_action_space, num_envs)
        self._last_action: Any = None
        self._steps: np.ndarray = np.zeros(num_envs, dtype=int)
        self._streak: np.ndarray = np.zeros(num_envs, dtype=int)
        self._done: np.ndarray = np.zeros(num_envs, dtype=bool)

    def _names(self) -> tuple[str, ...]:
        """Name each action dimension: joints by joint, the mobile base by axis."""
        from robowild.envs.actions import GripperClosureAction, PlanarBasePoseAction

        names: list[str] = []
        for name, term in self._terms:
            if isinstance(term, PlanarBasePoseAction):
                names += ["base.x", "base.y", "base.yaw"]
            elif isinstance(term, GripperClosureAction):
                names.append(f"{name.replace('_action', '')}.pos")
            else:
                names += [f"{joint}.pos" for joint in term._joint_names]
        return tuple(names)

    def _render(self, count: int) -> None:
        for _ in range(count):
            self.env.sim.render()

    def _state(self) -> Any:
        """Each action term read back from the robot, in the term's own units: what a command would hold."""
        from robowild.envs.actions import GripperClosureAction, PlanarBasePoseAction

        joint_pos = as_torch(self.env.scene["robot"].data.joint_pos)
        parts = []
        for _, term in self._terms:
            if isinstance(term, PlanarBasePoseAction):
                parts.append(term.odometry_pose)
            elif isinstance(term, GripperClosureAction):
                span = term._close_command - term._open_command
                closure = ((joint_pos[:, term._joint_ids] - term._open_command) * span).sum(1, keepdim=True)
                parts.append((closure / span.square().sum()).clamp(0.0, 1.0))
            else:
                parts.append((joint_pos[:, term._joint_ids] - term._offset) / term._scale)
        return torch.cat(parts, dim=1)

    def _hold_action(self) -> Any:
        """RoboWild's warmup command under joint_position control: hold the arms, torso, grippers and head."""
        from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
        from robowild.envs.actions import GripperClosureAction

        robot = self.env.scene["robot"]
        joint_pos = as_torch(robot.data.joint_pos)
        parts = []
        for name, term in self._terms:
            hold = torch.zeros(self.num_envs, term.action_dim, device=self.env.device)
            if name.startswith(("arm_action", "torso_action")):
                hold = joint_pos[:, term._joint_ids]
            elif name.startswith("gripper_action") and isinstance(term, GripperClosureAction):
                hold = term.hold_command()
            elif name.startswith("gripper_action") and isinstance(term, JointPositionAction):
                targets = as_torch(robot.data.joint_pos_target)[:, term._joint_ids]
                hold = ((targets - term._offset) / term._scale).clamp(0.0, 1.0)
            elif name == "head_action":
                hold = term.processed_actions.clone()
            parts.append(hold)
        return torch.cat(parts, dim=1)

    def _observation(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Return batched NumPy observations from Isaac Lab's CUDA tensors."""
        pixels = {}
        for name in self._cameras:
            images = obs["rgb_camera"][name][..., :3]
            if self._image_size is not None:
                images = torch.nn.functional.interpolate(
                    images.permute(0, 3, 1, 2).float(), self._image_size, mode="bilinear", antialias=True
                )
                images = images.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
            pixels[name] = images.cpu().numpy()
        return {"pixels": pixels, "agent_pos": self._state().float().cpu().numpy()}

    def reset(
        self, *, seed: int | list[int | None] | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset every env with its own seed, then settle it as RoboWild's runner does before an episode."""
        seeds = seed if isinstance(seed, list) else [seed] * self.num_envs
        if self.num_envs == 1:
            self.env.reset(seed=seeds[0])
        else:
            for index, env_seed in enumerate(seeds):
                self.env.reset(seed=env_seed, env_ids=[index])
        robot = self.env.scene["robot"]
        joint = support_height.height_joint_id(
            robot.joint_names, self.env.cfg.robot_root_pose_joint_names or ()
        )
        settle = None if joint is None else support_height.begin_settle(robot, joint, range(self.num_envs))
        warmup = WARMUP_STEPS if settle is None else support_height.SETTLE_STEPS + support_height.LATCH_STEPS
        for step in range(warmup):
            if settle is not None and step == support_height.SETTLE_STEPS:
                support_height.latch(robot, settle)
            obs, *_ = self.env.step(self._hold_action())
        self._render(WARMUP_RENDERS)
        _update_app(5)
        self.env.begin_evaluation_episode()
        self._last_action = self._hold_action()
        self._steps[:] = 0
        self._streak[:] = 0
        self._done[:] = False
        return self._observation(obs), {}

    def step(
        self, actions: np.ndarray
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Step the running envs; finished envs hold their last command and are not evaluated."""
        running = np.flatnonzero(~self._done)
        action = torch.as_tensor(actions, dtype=torch.float32, device=self.env.device)
        action = torch.where(
            torch.as_tensor(self._done, device=self.env.device)[:, None], self._last_action, action
        )
        self._last_action = action
        obs, *_ = self.env.step(action, active_env_ids=torch.as_tensor(running, device=self.env.device))
        success: np.ndarray = np.zeros(self.num_envs, dtype=bool)
        if running.size:
            live = self.env.evaluate(env_ids=torch.as_tensor(running, device=self.env.device))["success"]
            success[running] = live.cpu().numpy()
        self._steps[running] += 1
        self._streak[running] = np.where(success[running], self._streak[running] + 1, 0)
        terminated = self._streak >= SUCCESS_STEPS
        truncated = (self._steps >= self._max_episode_steps) & ~terminated
        is_success = terminated | (truncated & success)
        self._done |= terminated | truncated
        info = {"is_success": is_success}
        return self._observation(obs), is_success.astype(np.float32), terminated, truncated, info

    def close(self, **kwargs: Any) -> None:
        """Close the task's world and start a new stage; the Kit app stays up for the next task."""
        from isaaclab.sim import SimulationContext
        from isaaclab.sim.utils import stage as stage_utils

        scene = self.env.scene
        owners = [
            owner
            for collection in (
                scene.articulations,
                scene.deformable_objects,
                scene.rigid_objects,
                scene.rigid_object_collections,
                scene.sensors,
                scene.surface_grippers,
            )
            for owner in collection.values()
        ]
        self.env.close()
        for owner in owners:
            owner._clear_callbacks()
        if SimulationContext.instance() is not None:
            SimulationContext.clear_instance()
        stage_utils.create_new_stage()
        _update_app(8)


def vector_env_fns(
    task: str,
    n_envs: int,
    robot: str = "Dexmate",
    cameras: str = "",
    observation_height: int | None = None,
    observation_width: int | None = None,
    episode_length: int = EPISODE_LENGTH,
) -> dict[str, dict[int, Callable[[], gym.vector.VectorEnv]]]:
    """Return one factory per RoboWild task, as ``{task_id: {0: factory}}``.

    Args:
        task: Comma-separated task ids (e.g. ``"01-01"``), or empty for all 239.
        n_envs: Envs per task, all in one Isaac Lab world.
        robot: ``Dexmate``, ``Aloha`` or ``franka_mobile``.
        cameras: Comma-separated camera names of the robot, or empty for all of them.
        observation_height, observation_width: Resize camera frames on the GPU to this size; native if unset.
        episode_length: Steps before an episode is truncated.
    """
    _cameras(robot, cameras)
    if not os.environ.get("ASSETS_DIR"):
        raise RuntimeError(
            "RoboWild reads its assets from ASSETS_DIR: set it to a checkout of the xlangai/RoboWild dataset, "
            "or serve RoboWild from its Docker image (docker/sim/configs/robowild.yaml)"
        )
    known = _task_ids()
    names = [name.strip() for name in task.split(",") if name.strip()] or known
    unknown = [name for name in names if name not in known]
    if unknown:
        raise ValueError(f"Unknown RoboWild tasks: {unknown}. Available tasks: {known}")
    make = partial(
        RoboWildVectorEnv,
        num_envs=n_envs,
        robot=robot,
        cameras=cameras,
        observation_height=observation_height,
        observation_width=observation_width,
        episode_length=episode_length,
    )
    return {name: {0: partial(make, name)} for name in names}


def _control_fps(task: str) -> float:
    """Return the task's control rate, without reading RoboWild (which a client describing it may not have)."""
    dt = 1 / 120 if task in PHYSICS_120HZ_TASKS else PHYSICS_DT
    return 1 / (dt * DECIMATION)


def sim_settings(
    task: str,
    robot: str = "Dexmate",
    cameras: str = "",
    observation_height: int | None = None,
    observation_width: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Return the robot's control rate, joint-position control, its state and action names, and its features."""
    selected = _cameras(robot, cameras)
    names = ROBOTS[robot]["names"]
    resize = (observation_height, observation_width) if observation_height and observation_width else None
    features = {
        f"observation.images.{name}": (*(resize or ROBOTS[robot]["cameras"][name]), 3) for name in selected
    }
    return {
        "fps": _control_fps(task),
        "control_mode": "position",
        "state_names": names,
        "action_names": names,
        "robot_type": robot,
        "features": {**features, "observation.state": (len(names),), "action": (len(names),)},
        # Isaac Sim's start and RoboWild's scene build take minutes when a session first opens a task.
        "setup_timeout_s": SETUP_TIMEOUT_S,
    }
