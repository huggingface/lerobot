# Copyright 2026 Amazon.com, Inc. or its affiliates and The HuggingFace Inc. team. All rights reserved.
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

"""ABC: 29 bimanual YAM manipulation tasks in MuJoCo, as Ora's headless ABC suite runs them.

Each task is its own suite of one task id. An env takes an absolute end-effector pose target per arm at 30 Hz,
solves inverse kinematics for it and plays the joint targets as a first-order hold at the native MuJoCo timestep,
like Ora's ABC station (``ora/playground/stations/abc_da.py``). The end-effector frame, the IK costs and the
playback start ramp are ported from Ora (``ora/robot/controllers.py``, ``ora/robot/yamctl.c``,
``serving/sglang/omni_yam/kinematics.py``, amazon-far/Ora@a5a61e68, Apache-2.0). Scenes, randomization and success
come from ``abc_sim`` (Tonghe-Zhang/abc-rigor@254140d8, Apache-2.0).

Install: the ``abc_native`` stage of docker/Dockerfile.sim (abc_sim, MuJoCo 4.0.1, mink 1.3.0 and the assets).
Benchmark: https://github.com/amazon-far/Ora
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .utils import canonical_observation

__all__ = ["canonical_observation", "env_fns", "sim_settings"]

# Ora's ABC suite (ora/playground/suites/abc_crank.json): its tasks and its budget of 5-step action chunks.
TASKS = (
    "throw_plastic_bottles_in_bin",
    "put_plastic_bottles_in_bin",
    "turn_mug_right_side_up",
    "load_plates_into_dish_rack",
    "sweep_away_paper_scraps_from_table",
    "hang_mug_on_mug_rack",
    "count_into_opaque_box",
    "count_one_into_opaque_box",
    "count_two_into_opaque_box",
    "count_three_into_opaque_box",
    "count_four_into_opaque_box",
    "put_relative",
    "grab_specific_object_from_clutter",
    "ball_tray_balancing",
    "inhand_transfer_item_to_other_side",
    "multi_drawer_search",
    "pouring",
    "sort_nuts_and_bolts",
    "sort_lego_blocks",
    "set_up_chess_pieces_on_board",
    "spell_cat",
    "spell_dog",
    "spell_fish",
    "spell_bair",
    "spell_xdof",
    "spell_abc",
    "spell_yam",
    "spell_agi",
    "conveyor_pick",
)
CHUNK_STEPS = 5
EPISODE_CHUNKS = 768
LONG_TASK_CHUNKS = {
    "sort_nuts_and_bolts": 2304,
    "sort_lego_blocks": 2304,
    "multi_drawer_search": 2304,
    "set_up_chess_pieces_on_board": 2304,
}
# Ora's instructions for three tasks (ora/sim/abc/tasks/eval_defaults.py); the others use abc_sim's live prompt.
PROMPT_OVERRIDES = {
    "turn_mug_right_side_up": "turn the mug right side up",
    "load_plates_into_dish_rack": "load the plates into the dish rack",
    "hang_mug_on_mug_rack": "hang the mug on the mug rack",
}

FPS = 30
CAMERAS = ("top", "left", "right")
ARMS = ("left", "right")
# The YAM station frame: each arm's base frame, translated to where the station mounts it.
FRAME_ORIGINS = np.array([[0.2525, 0.31, 0.75], [0.2525, -0.31, 0.75]])
# Ora's grasp site on link 6 (MuJoCo wxyz); abc_sim's own grasp site is turned 90 degrees from it.
GRASP_SITE_QUAT = (0.0, 0.0, 0.0, 1.0)
# A gripper's finger travel in meters: abc_sim's open command and state are a fraction of it.
GRIPPER_TRAVEL = 0.0475
# Joint-space layout of abc_sim and of the playback: six arm joints and a gripper per arm.
GRIPPERS = (6, 13)
ARM_SLICES = (slice(0, 6), slice(7, 13))
# Ora's VirtualLeaderEefController at 30 Hz (kinematics.py: continuity_cost=0.3 / (30 * control_dt)).
IK_POSITION_COST = 2.0
IK_ORIENTATION_COST = 1.0
IK_LM_DAMPING = 1.0
IK_CONTINUITY_COST = 0.3
IK_MAX_EVALUATIONS = 24

STATE_NAMES = tuple(
    f"{arm}_{name}"
    for arm in ARMS
    for name in (
        *(f"eef.{axis}" for axis in "xyz"),
        *(f"eef.r{row}{col}" for col in range(2) for row in range(3)),
        "gripper.closure",
    )
)


def episode_steps(task: str) -> int:
    """Return the suite's step budget for `task`: its chunk budget times five steps per chunk."""
    return LONG_TASK_CHUNKS.get(task, EPISODE_CHUNKS) * CHUNK_STEPS


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """Return the rotation whose first two columns are closest to `rot6d` (Gram-Schmidt), as Ora decodes it."""
    first, second = rot6d[:3], rot6d[3:6]
    if (
        np.linalg.norm(first) <= np.finfo(np.float64).eps
        or np.linalg.norm(second) <= np.finfo(np.float64).eps
    ):
        raise ValueError(f"A Rot6D rotation needs two nonzero columns, got {rot6d}")
    col0 = first / np.linalg.norm(first)
    normal = np.cross(col0, second / np.linalg.norm(second))
    if np.linalg.norm(normal) <= 8 * np.finfo(np.float64).eps:
        raise ValueError(f"A Rot6D rotation needs two independent columns, got {rot6d}")
    col2 = normal / np.linalg.norm(normal)
    col1 = np.cross(col2, col0)
    col1 /= np.linalg.norm(col1)
    return np.column_stack((col0, col1, np.cross(col0, col1)))


def pose_state(positions: np.ndarray, rotations: np.ndarray, grippers: np.ndarray) -> np.ndarray:
    """Return the 20-D state: per arm the position, the first two rotation columns and the gripper closure."""
    parts = [
        np.concatenate([positions[arm], rotations[arm][:, 0], rotations[arm][:, 1], grippers[arm : arm + 1]])
        for arm in range(2)
    ]
    return np.concatenate(parts).astype(np.float32)


def start_ramp_duration(start: np.ndarray, target: np.ndarray, period: float) -> float:
    """Return how long Ora's playback takes to reach a chunk's first target after a reset (yc_ramp_init, speed 1)."""
    distance = np.abs(target - start)
    arm = float(np.delete(distance, GRIPPERS).max())
    grip = float(distance[list(GRIPPERS)].max())
    return max(period, 1.875 * arm / 6.0, np.sqrt((10.0 / np.sqrt(3.0)) * arm / 60.0), 1.875 * grip / 2.0)


def minimum_jerk(fraction: float) -> float:
    """Return the quintic minimum-jerk blend of Ora's start ramp at `fraction` of its duration."""
    return fraction**3 * (10.0 + fraction * (-15.0 + 6.0 * fraction))


class YamKinematics:
    """Forward and inverse kinematics of the two YAM arms in the station frame, as Ora's ABC station solves them.

    Each arm is i2rt's YAM model (abc_sim's copy) with Ora's grasp site; a pose in the station frame is a pose in the
    arm's base frame plus the arm's frame origin. IK is Ora's ``VirtualLeaderEefController``: mink pose IK with a
    joint-continuity cost, seeded by the previous target, keeping the best of at most 24 refinements.
    """

    def __init__(self, arm_xml: Path) -> None:
        import mink
        import mujoco

        self._mink = mink
        spec = mujoco.MjSpec.from_file(str(arm_xml))
        spec.site("grasp_site").quat = GRASP_SITE_QUAT
        self.model = spec.compile()
        self._fk_data = mujoco.MjData(self.model)
        self._mujoco = mujoco
        joints = [self.model.joint(f"joint{i}") for i in range(1, 7)]
        self._qpos = np.array([int(self.model.jnt_qposadr[joint.id]) for joint in joints])
        self._dofs = np.array([int(self.model.jnt_dofadr[joint.id]) for joint in joints])
        self.joint_bounds = np.array([joint.range for joint in joints], dtype=np.float64)
        self._site = self.model.site("grasp_site").id
        self._base_q = self.model.qpos0.copy()
        self._configurations = [mink.Configuration(self.model) for _ in ARMS]
        self._frame_tasks = []
        self._continuity_tasks = []
        for _ in ARMS:
            self._frame_tasks.append(
                mink.FrameTask(
                    frame_name="grasp_site",
                    frame_type="site",
                    position_cost=IK_POSITION_COST,
                    orientation_cost=IK_ORIENTATION_COST,
                    lm_damping=IK_LM_DAMPING,
                )
            )
            costs = np.zeros(self.model.nv)
            costs[self._dofs] = IK_CONTINUITY_COST
            self._continuity_tasks.append(mink.PostureTask(self.model, cost=costs))
        self._limits = [mink.ConfigurationLimit(self.model)]

    def bounds(self) -> np.ndarray:
        """Return the (14, 2) command bounds: arm joint limits, grippers in [0, 1]."""
        arm = self.joint_bounds
        return np.concatenate([arm, [[0.0, 1.0]], arm, [[0.0, 1.0]]])

    def forward(self, joints: np.ndarray) -> np.ndarray:
        """Return the 20-D state of 14 joint positions with canonical grippers (1 = closed)."""
        positions, rotations = [], []
        for arm, arm_slice in enumerate(ARM_SLICES):
            self._fk_data.qpos[:] = self._base_q
            self._fk_data.qpos[self._qpos] = joints[arm_slice]
            self._mujoco.mj_kinematics(self.model, self._fk_data)
            positions.append(self._fk_data.site_xpos[self._site] + FRAME_ORIGINS[arm])
            rotations.append(self._fk_data.site_xmat[self._site].reshape(3, 3).copy())
        return pose_state(np.array(positions), np.array(rotations), joints[list(GRIPPERS)])

    def inverse(self, target: np.ndarray, seed: np.ndarray) -> np.ndarray:
        """Return 14 joint targets reaching the 20-D pose `target` from the joint targets `seed`.

        The grippers pass through, clipped to [0, 1]. An unreachable pose returns the best candidate found.
        """
        mink = self._mink
        knot: np.ndarray = seed.astype(np.float64).copy()
        for arm, arm_slice in enumerate(ARM_SLICES):
            row: np.ndarray = target[10 * arm : 10 * arm + 10].astype(np.float64)
            goal = mink.SE3.from_rotation_and_translation(
                rotation=mink.SO3.from_matrix(rot6d_to_matrix(row[3:9])),
                translation=row[:3] - FRAME_ORIGINS[arm],
            )
            knot[arm_slice] = self._solve(arm, goal, seed[arm_slice])
        knot[list(GRIPPERS)] = np.clip(target[[9, 19]], 0.0, 1.0)
        return knot

    def _solve(self, arm: int, goal: Any, seed: np.ndarray) -> np.ndarray:
        mink = self._mink
        config, frame_task, continuity = (
            self._configurations[arm],
            self._frame_tasks[arm],
            self._continuity_tasks[arm],
        )
        tasks = (frame_task, continuity)
        frame_task.set_target(goal)
        whole = self._base_q.copy()
        whole[self._qpos] = np.clip(seed, self.joint_bounds[:, 0], self.joint_bounds[:, 1])
        config.update(whole)
        continuity.set_target(whole)
        best_q, best_cost = config.q.copy(), _objective(config, tasks)
        for _ in range(IK_MAX_EVALUATIONS):
            velocity = mink.solve_ik(
                config, tasks, dt=1.0, solver="daqp", limits=self._limits, safety_break=True
            )
            config.integrate_inplace(velocity, dt=1.0)
            if not np.isfinite(config.q).all():
                raise ValueError("Nonfinite inverse kinematics candidate")
            config.check_limits(safety_break=True)
            whole = config.q.copy()
            whole[self._qpos] = np.clip(whole[self._qpos], self.joint_bounds[:, 0], self.joint_bounds[:, 1])
            config.update(whole)
            cost = _objective(config, tasks)
            if cost < best_cost:
                best_q, best_cost = config.q.copy(), cost
            if np.linalg.norm(velocity[self._dofs]) <= 1e-8:
                break
        config.update(best_q)
        return best_q[self._qpos]


def _objective(configuration: Any, tasks: tuple[Any, ...]) -> float:
    residuals = [task.cost * task.compute_error(configuration) for task in tasks]
    return sum(float(residual @ residual) for residual in residuals)


class AbcEnv(gym.Env):
    """One ABC task, stepped at 30 Hz with absolute end-effector pose targets.

    A step solves IK for the target and plays a first-order hold from the previous joint targets to the new ones over
    one control period, at the native timestep. The first step after a reset plays Ora's start ramp instead: a
    minimum-jerk move to the first targets, one period or longer for a far target. The episode ends when abc_sim's
    evaluator reports success (terminated, successful) or a failure the task can't recover from (terminated).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": FPS}

    def __init__(
        self,
        task: str,
        episode_length: int | None = None,
        observation_height: int = 450,
        observation_width: int = 600,
    ) -> None:
        super().__init__()
        self.task = task
        self._max_episode_steps = episode_length or episode_steps(task)
        self._size = (observation_height, observation_width)
        self.observation_space = spaces.Dict(
            {
                "pixels": spaces.Dict(
                    {name: spaces.Box(0, 255, (*self._size, 3), np.uint8) for name in CAMERAS}
                ),
                "agent_pos": spaces.Box(-np.inf, np.inf, (len(STATE_NAMES),), np.float32),
            }
        )
        # Per arm: position in meters, rotation-matrix entries, gripper closure.
        low = np.tile(np.array([-np.inf] * 3 + [-1.0] * 6 + [0.0], dtype=np.float32), 2)
        high = np.tile(np.array([np.inf] * 3 + [1.0] * 6 + [1.0], dtype=np.float32), 2)
        self.action_space = spaces.Box(low, high, dtype=np.float32)
        self._env: Any = None
        self._kinematics: YamKinematics | None = None
        self._renderer: Any = None
        self._render_data: Any = None
        self._steps = 0

    @property
    def task_description(self) -> str:
        """The task's instruction: abc_sim's live prompt (a task can change it mid-episode), or Ora's wording."""
        if self.task in PROMPT_OVERRIDES:
            return PROMPT_OVERRIDES[self.task]
        return str(self._env.prompt) if self._env is not None else self.task.replace("_", " ")

    def _ensure_env(self, seed: int | None) -> None:
        """Build the task's world on first use, so a worker process doesn't inherit a GL context."""
        if self._env is not None:
            return
        import abc_sim

        # in-hand transfer draws its object while it builds; Ora seeds that draw with the episode's seed.
        options = {"seed": seed} if abc_sim.resolve_task(self.task).env_task == "inhand_transfer" else {}
        self._env = abc_sim.make_env(
            task=self.task,
            render_cameras=False,
            chunk_dim=1,
            control_decimation=1,
            terminate_on_success=True,
            terminate_on_failure=True,
            **options,
        )
        arm_xml = Path(abc_sim.__file__).parent / "models" / "assets" / "i2rt_yam" / "yam.xml"
        self._kinematics = YamKinematics(arm_xml)
        self._bounds = self._kinematics.bounds()

    def _measured(self) -> np.ndarray:
        """Return the 14 measured joint positions, grippers as closure (1 = closed)."""
        joints = np.asarray(self._env.get_state(), dtype=np.float64).copy()
        joints[list(GRIPPERS)] = 1.0 - joints[list(GRIPPERS)]
        return joints

    def _observation(self) -> dict[str, Any]:
        import mujoco

        model = self._env.model
        if self._renderer is None or self._renderer.model is not model:
            # A randomized reset can compile a new scene: render it with Ora's camera settings.
            if self._renderer is not None:
                self._renderer.close()
            model.vis.quality.offsamples = 2
            model.light_castshadow[:] = False
            self._renderer = mujoco.Renderer(model, *self._size)
            self._render_data = mujoco.MjData(model)
        mujoco.mj_copyData(self._render_data, model, self._env.data)
        mujoco.mj_forward(model, self._render_data)
        pixels = {}
        for name in CAMERAS:
            self._renderer.update_scene(self._render_data, camera=name)
            pixels[name] = self._renderer.render().copy()
        assert self._kinematics is not None
        return {"pixels": pixels, "agent_pos": self._kinematics.forward(self._measured())}

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Sample the task's scene for `seed` and put the arms at their start pose."""
        super().reset(seed=seed)
        self._ensure_env(seed)
        self._env.forget_arm_state()
        self._env.reset(seed=seed, randomize=True)
        self._command = self._measured()
        self._time = 0.0
        self._tick = 0
        self._steps = 0
        return self._observation(), {"is_success": False}

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Reach the pose `action` over one control period (the start ramp on the first step)."""
        assert self._kinematics is not None
        target = np.asarray(action, dtype=np.float64).reshape(len(STATE_NAMES))
        knot = np.clip(
            self._kinematics.inverse(target, self._command), self._bounds[:, 0], self._bounds[:, 1]
        )
        start, period = self._command, 1.0 / FPS
        ramp = self._steps == 0
        duration = start_ramp_duration(start, knot, period) if ramp else period
        dt = float(self._env.model.opt.timestep)
        end_tick = int(np.ceil((self._time + duration) / dt - 1e-9))
        reward, terminated, info = 0.0, False, {}
        while self._tick < end_tick:
            fraction = min(max((self._tick * dt - self._time) / duration, 0.0), 1.0)
            blend = minimum_jerk(fraction) if ramp else fraction
            command = np.clip(start + blend * (knot - start), self._bounds[:, 0], self._bounds[:, 1])
            command[list(GRIPPERS)] = 1.0 - command[list(GRIPPERS)]
            _, reward, terminated, _, info = self._env.step(command, render_obs=False)
            self._tick += 1
            if terminated:
                break
        self._time += duration
        self._command = knot
        self._steps += 1
        success = bool(info.get("task_success", False))
        truncated = self._steps >= self._max_episode_steps and not terminated
        info = {"is_success": success, "metrics": {"task_reward": float(reward)}}
        return self._observation(), float(reward), bool(terminated), truncated, info

    def close(self) -> None:
        """Release the renderer and the world."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._env is not None:
            self._env.close()
            self._env = None


def _tasks(task: str) -> list[str]:
    names = [name.strip() for name in task.split(",") if name.strip()] or list(TASKS)
    unknown = [name for name in names if name not in TASKS]
    if unknown:
        raise ValueError(f"Unknown ABC tasks: {unknown}. Available tasks: {list(TASKS)}")
    return names


def env_fns(
    task: str,
    n_envs: int,
    episode_length: int | None = None,
    observation_height: int = 450,
    observation_width: int = 600,
) -> dict[str, dict[int, list[Callable[[], AbcEnv]]]]:
    """Return `n_envs` env factories per ABC task, as `{task: {0: [factory, ...]}}`.

    Args:
        task: Comma-separated task names, or empty for all 29 tasks of Ora's ABC suite.
        n_envs: Envs per task, each its own MuJoCo world.
        episode_length: Steps before an episode is truncated; unset, the suite's budget for the task.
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
    task: str, observation_height: int = 450, observation_width: int = 600, **kwargs: Any
) -> dict[str, Any]:
    """Return ABC's control rate, end-effector pose control, state and action names, robot type and features."""
    cameras = {f"observation.images.{name}": (observation_height, observation_width, 3) for name in CAMERAS}
    return {
        "fps": FPS,
        "control_mode": "eef_pose",
        "state_names": STATE_NAMES,
        "action_names": STATE_NAMES,
        "robot_type": "bi_yam_follower",
        "features": {**cameras, "observation.state": (len(STATE_NAMES),), "action": (len(STATE_NAMES),)},
    }
