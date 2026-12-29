#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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
from __future__ import annotations

import logging
import os
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from .utils import RobotObservation, canonical_observation as _canonical_observation, parse_camera_names

__all__ = ["canonical_observation", "env_fns", "sim_settings"]

logger = logging.getLogger(__name__)


def _quat_to_axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternions to axis-angle like robosuite's `quat2axisangle`: zeros near the identity."""
    quat = np.asarray(quat, dtype=np.float32)
    w = np.clip(quat[..., 3], -1, 1)
    den = np.sqrt(np.maximum(1 - w * w, 0))
    scale = np.divide(2 * np.arccos(w), den, out=np.zeros_like(den), where=den > 1e-10)
    return (quat[..., :3] * scale[..., None]).astype(np.float32)


def canonical_observation(obs: Mapping) -> dict[str, np.ndarray]:
    """Map a LIBERO observation to LeRobot keys, rotating images by 180 degrees and building the 8-D state."""
    adapted = dict(obs)
    state = adapted.pop("robot_state", None)
    if state is not None:
        adapted["agent_pos"] = np.concatenate(
            (state["eef"]["pos"], _quat_to_axisangle(state["eef"]["quat"]), state["gripper"]["qpos"]),
            axis=-1,
        ).astype(np.float32)
    return _canonical_observation(adapted, flip_images=True)


def _get_suite(name: str) -> benchmark.Benchmark:
    """Instantiate a LIBERO suite by name with clear validation."""
    bench = benchmark.get_benchmark_dict()
    if name not in bench:
        raise ValueError(f"Unknown LIBERO suite '{name}'. Available: {', '.join(sorted(bench.keys()))}")
    suite = bench[name]()
    if not getattr(suite, "tasks", None):
        raise ValueError(f"Suite '{name}' has no tasks.")
    return suite


def _select_task_ids(total_tasks: int, task_ids: Iterable[int] | None) -> list[int]:
    """Validate/normalize task ids. If None → all tasks."""
    if task_ids is None:
        return list(range(total_tasks))
    ids = sorted({int(t) for t in task_ids})
    for t in ids:
        if t < 0 or t >= total_tasks:
            raise ValueError(f"task_id {t} out of range [0, {total_tasks - 1}].")
    return ids


# LIBERO-plus perturbation variants encode the perturbation in the filename
# but on disk only the base `.pruned_init` exists — strip the suffix to match
# LIBERO-plus's own suite.get_task_init_states() (we reimplement it here so we
# can pass weights_only=False for PyTorch 2.6+ numpy pickles).
_LIBERO_PERTURBATION_SUFFIX_RE = re.compile(r"_(?:language|view|light)_[^.]*|_(?:table|tb)_\d+")


def _load_initial_states(path: Path) -> np.ndarray:
    """Load a task's initial states, from the converted `.npy` file next to `path` when there is one."""
    portable = path.with_suffix(path.suffix + ".npy")
    if portable.exists():
        return np.load(portable, allow_pickle=False)
    if os.environ.get("LEROBOT_SIM_REQUIRE_NUMPY") == "1":
        raise FileNotFoundError(f"Convert initial-state asset before serving: {portable}")
    # Only the original torch-pickle assets need torch; sim Docker images ship converted .npy files.
    import torch

    return np.asarray(torch.load(path, weights_only=False))  # nosec B614


def get_task_init_states(task_suite: Any, i: int, is_libero_plus: bool = False) -> np.ndarray:
    task = task_suite.tasks[i]
    filename = Path(task.init_states_file)
    root = Path(get_libero_path("init_states"))

    if not is_libero_plus:
        init_states_path = root / task.problem_folder / filename.name
        return _load_initial_states(init_states_path)

    # LIBERO-plus: `_add_` / `_level` variants store extra-object layouts under
    # libero_newobj/ as a flat array that must be reshaped to (1, -1).
    if "_add_" in filename.name or "_level" in filename.name:
        init_states_path = root / "libero_newobj" / task.problem_folder / filename.name
        init_states = _load_initial_states(init_states_path)
        return init_states.reshape(1, -1)

    # LIBERO-plus perturbation variants encode the perturbation in the filename
    # but on disk only the base `.pruned_init` exists — strip the suffix to match.
    stripped = _LIBERO_PERTURBATION_SUFFIX_RE.sub("", filename.stem) + filename.suffix
    init_states_path = root / task.problem_folder / stripped
    return _load_initial_states(init_states_path)


#: LIBERO renders through robosuite, whose depth buffer is neither metric nor in
#: the orientation a pinhole model expects. Both corrections are measured rather
#: than assumed, by projecting known object positions into the image and reading
#: the depth back at that pixel (see `depth_to_metres` and `DEPTH_IMAGE_ORIGIN`).
DEPTH_IMAGE_ORIGIN = "bottom-left"


def depth_to_metres(depth: np.ndarray, sim: Any) -> np.ndarray:
    """Convert robosuite's normalised depth buffer to metres.

    robosuite returns the raw OpenGL depth buffer, which is normalised to
    [0, 1] and non-linear. Converting needs the near and far planes, which
    MuJoCo stores as fractions of the model extent.

    The numbers are worth stating because they are surprising: on
    ``libero_spatial`` the near plane is 0.011 m and the far plane is 530 m, so
    a tabletop scene occupies roughly the top 1.6% of the buffer (raw values
    0.984 to 0.997). That looks like it must cost precision and does not:
    ``dz/dd`` is about ``z**2 / near``, so at 1 m a float32 ULP of ~6e-8 is
    about 6 micrometres.

    Args:
        depth: raw ``{camera}_depth`` array from robosuite, normalised.
        sim: the MuJoCo sim, for the near and far planes.

    Returns:
        Depth in metres, same shape.
    """
    extent = sim.model.stat.extent
    near = sim.model.vis.map.znear * extent
    far = sim.model.vis.map.zfar * extent
    return near / (1.0 - depth * (1.0 - near / far))


def orient_depth(depth: np.ndarray) -> np.ndarray:
    """Put robosuite's depth buffer into standard top-left image origin.

    robosuite's buffers start at the bottom-left, so unprojecting one with
    ordinary intrinsics mirrors the reconstruction vertically. Nothing
    downstream reports that: the cloud is still a plausible cloud.

    Established by projecting each object's known world position to a pixel and
    reading the stored depth there. Only the correct orientation puts the
    sampled depth just in FRONT of the object centre, which is what a camera
    sees, and it does so for every object at once:

        flip v (this)          44.4 mm median error, correct sign every object
        flip both (180 deg)   112.1 mm
        as stored             234.7 mm
        flip u                308.1 mm

    The residual is the surface-to-centre offset and is one-sided, which is the
    signature that distinguishes a correct convention from a merely low score.

    The trailing channel is squeezed first, deliberately. robosuite returns
    depth as ``(H, W, 1)``, so a spelling like ``depth[..., ::-1, :]`` flips
    WIDTH rather than height. That was the first version of this function, and
    it is the "flip u" row of the table above: the end-to-end check measured
    316 mm against that row's 308 mm, which is how it was found.
    """
    if depth.ndim >= 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    # A flipped view has a negative stride, which torch.from_numpy rejects.
    return np.ascontiguousarray(np.flip(depth, axis=-2))


def get_libero_dummy_action():
    """Get dummy/no-op action, used to roll out the simulation while the robot does nothing."""
    return [0, 0, 0, 0, 0, 0, -1]


ACTION_DIM = 7
ACTION_LOW = -1.0
ACTION_HIGH = 1.0
TASK_SUITE_MAX_STEPS: dict[str, int] = {
    "libero_spatial": 280,  # longest training demo has 193 steps
    "libero_object": 280,  # longest training demo has 254 steps
    "libero_goal": 300,  # longest training demo has 270 steps
    "libero_10": 520,  # longest training demo has 505 steps
    "libero_90": 400,  # longest training demo has 373 steps
}


class LiberoEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 80}

    def __init__(
        self,
        task_suite: Any,
        task_id: int,
        task_suite_name: str,
        episode_length: int | None = None,
        camera_name: str | Sequence[str] = "agentview_image,robot0_eye_in_hand_image",
        obs_type: str = "pixels",
        render_mode: str = "rgb_array",
        observation_width: int = 256,
        observation_height: int = 256,
        visualization_width: int = 640,
        visualization_height: int = 480,
        init_states: bool = True,
        episode_index: int = 0,
        n_envs: int = 1,
        camera_name_mapping: dict[str, str] | None = None,
        num_steps_wait: int = 10,
        control_freq: int = 20,
        control_mode: str = "relative",
        is_libero_plus: bool = False,
        hard_reset: bool = True,
        use_depth: bool = False,
    ):
        super().__init__()
        if control_freq <= 0:
            raise ValueError(f"control_freq must be positive, got {control_freq}")
        if not hard_reset and not init_states:
            raise ValueError("hard_reset=False requires init_states=True")
        self.task_id = task_id
        self.is_libero_plus = is_libero_plus
        self.use_depth = use_depth
        self.obs_type = obs_type
        self.render_mode = render_mode
        self.observation_width = observation_width
        self.observation_height = observation_height
        self.visualization_width = visualization_width
        self.visualization_height = visualization_height
        self.init_states = init_states
        self.camera_name = parse_camera_names(
            camera_name
        )  # agentview_image (main) or robot0_eye_in_hand_image (wrist)

        # Map raw camera names to "image1" and "image2".
        # `canonical_observation` will then prefix these with `observation.images.*`,
        # following the LeRobot convention (e.g., `observation.images.image`, `observation.images.image2`).
        # This ensures the policy consistently receives observations in the
        # expected format regardless of the original camera naming.
        if camera_name_mapping is None:
            camera_name_mapping = {
                "agentview_image": "image",
                "robot0_eye_in_hand_image": "image2",
            }
        self.camera_name_mapping = camera_name_mapping
        self.num_steps_wait = num_steps_wait
        self.control_freq = control_freq
        self.hard_reset = hard_reset
        self.episode_index = episode_index
        self.episode_length = episode_length
        # Load once and keep
        self._init_states = (
            get_task_init_states(task_suite, self.task_id, is_libero_plus=self.is_libero_plus)
            if self.init_states
            else None
        )
        self._reset_stride = n_envs  # when performing a reset, append `_reset_stride` to `init_state_id`.

        self.init_state_id = self.episode_index  # tie each sub-env to a fixed init state

        # Extract task metadata without allocating GPU resources (safe before fork).
        task = task_suite.get_task(task_id)
        self.task = task.name
        self.task_description = task.language
        self._task_bddl_file = os.path.join(
            get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
        )
        self._env: OffScreenRenderEnv | None = (
            None  # deferred — created on first reset() inside the worker subprocess
        )

        default_steps = 500
        self._max_episode_steps = (
            TASK_SUITE_MAX_STEPS.get(task_suite_name, default_steps)
            if self.episode_length is None
            else self.episode_length
        )
        self.control_mode = control_mode
        images: dict[str, gym.Space] = {}
        for cam in self.camera_name:
            images[self.camera_name_mapping[cam]] = spaces.Box(
                low=0,
                high=255,
                shape=(self.observation_height, self.observation_width, 3),
                dtype=np.uint8,
            )

        if self.use_depth:
            for cam in self.camera_name:
                images[f"{self.camera_name_mapping[cam]}_depth"] = spaces.Box(
                    low=0.0,
                    high=np.inf,
                    shape=(self.observation_height, self.observation_width),
                    dtype=np.float32,
                )

        if self.obs_type == "state":
            raise NotImplementedError(
                "The 'state' observation type is not supported in LiberoEnv. "
                "Please switch to an image-based obs_type (e.g. 'pixels', 'pixels_agent_pos')."
            )

        elif self.obs_type == "pixels":
            self.observation_space = spaces.Dict(
                {
                    "pixels": spaces.Dict(images),
                }
            )
        elif self.obs_type == "pixels_agent_pos":
            self.observation_space = spaces.Dict(
                {
                    "pixels": spaces.Dict(images),
                    "robot_state": spaces.Dict(
                        {
                            "eef": spaces.Dict(
                                {
                                    "pos": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float64),
                                    "quat": spaces.Box(
                                        low=-np.inf, high=np.inf, shape=(4,), dtype=np.float64
                                    ),
                                    "mat": spaces.Box(
                                        low=-np.inf, high=np.inf, shape=(3, 3), dtype=np.float64
                                    ),
                                }
                            ),
                            "gripper": spaces.Dict(
                                {
                                    "qpos": spaces.Box(
                                        low=-np.inf, high=np.inf, shape=(2,), dtype=np.float64
                                    ),
                                    "qvel": spaces.Box(
                                        low=-np.inf, high=np.inf, shape=(2,), dtype=np.float64
                                    ),
                                }
                            ),
                            "joints": spaces.Dict(
                                {
                                    "pos": spaces.Box(low=-np.inf, high=np.inf, shape=(7,), dtype=np.float64),
                                    "vel": spaces.Box(low=-np.inf, high=np.inf, shape=(7,), dtype=np.float64),
                                }
                            ),
                        }
                    ),
                }
            )

        self.action_space = spaces.Box(
            low=ACTION_LOW, high=ACTION_HIGH, shape=(ACTION_DIM,), dtype=np.float32
        )

    def _ensure_env(self) -> None:
        """Create the underlying OffScreenRenderEnv on first use.

        Called inside the worker subprocess after fork(), so each worker gets
        its own clean EGL context rather than inheriting a stale one from the
        parent process (which causes EGL_BAD_CONTEXT crashes with AsyncVectorEnv).
        """
        if self._env is not None:
            return
        env = OffScreenRenderEnv(
            bddl_file_name=self._task_bddl_file,
            camera_heights=self.observation_height,
            camera_widths=self.observation_width,
            camera_depths=self.use_depth,
            control_freq=self.control_freq,
            # Soft resets skip LIBERO's model and renderer rebuild. They are opt-in
            # because settle steps can make their observations differ from hard resets.
            hard_reset=self.hard_reset,
        )
        env.reset()
        self._env = env

    def render(self):
        self._ensure_env()
        raw_obs = self._env.env._get_observations()
        pixels = self._format_raw_obs(raw_obs)["pixels"]
        image = next(iter(pixels.values()))
        image = image[::-1, ::-1]  # flip both H and W for visualization
        return image

    def camera_intrinsics(self, camera: str) -> np.ndarray:
        """3x3 pinhole intrinsics for one camera, at the rendered resolution.

        Depth without intrinsics cannot be unprojected, so a policy that
        consumes 3D needs these alongside the depth map.

        Args:
            camera: raw robosuite camera name, e.g. ``"agentview"``.

        Returns:
            ``(3, 3)`` float32 intrinsic matrix.
        """
        from robosuite.utils.camera_utils import get_camera_intrinsic_matrix

        self._ensure_env()
        return np.asarray(
            get_camera_intrinsic_matrix(
                self._env.sim, camera, self.observation_height, self.observation_width
            ),
            dtype=np.float32,
        )

    def _format_raw_obs(self, raw_obs: RobotObservation) -> RobotObservation:
        assert self._env is not None, "_format_raw_obs called before _ensure_env()"
        images = {}
        for camera_name in self.camera_name:
            image = raw_obs[camera_name]
            images[self.camera_name_mapping[camera_name]] = image

        depths: dict[str, np.ndarray] = {}
        intrinsics: dict[str, np.ndarray] = {}
        if self.use_depth:
            for camera_name in self.camera_name:
                # camera_name carries the "_image" suffix; robosuite keys depth
                # off the bare camera name.
                bare = camera_name.removesuffix("_image")
                raw_depth = raw_obs.get(f"{bare}_depth")
                if raw_depth is None:
                    continue
                metric = depth_to_metres(np.asarray(raw_depth, dtype=np.float32), self._env.sim)
                name = self.camera_name_mapping[camera_name]
                depths[f"{name}_depth"] = orient_depth(metric)
                intrinsics[name] = self.camera_intrinsics(bare)

        eef_pos = raw_obs.get("robot0_eef_pos")
        eef_quat = raw_obs.get("robot0_eef_quat")

        # rotation matrix from controller
        eef_mat = self._env.robots[0].controller.ee_ori_mat if eef_pos is not None else None
        gripper_qpos = raw_obs.get("robot0_gripper_qpos")
        gripper_qvel = raw_obs.get("robot0_gripper_qvel")
        joint_pos = raw_obs.get("robot0_joint_pos")
        joint_vel = raw_obs.get("robot0_joint_vel")
        obs = {
            "pixels": images,
            "robot_state": {
                "eef": {
                    "pos": eef_pos,  # (3,)
                    "quat": eef_quat,  # (4,)
                    "mat": eef_mat,  # (3, 3)
                },
                "gripper": {
                    "qpos": gripper_qpos,  # (2,)
                    "qvel": gripper_qvel,  # (2,)
                },
                "joints": {
                    "pos": joint_pos,  # (7,)
                    "vel": joint_vel,  # (7,)
                },
            },
        }
        if depths:
            # Depth goes in the same dict as the RGB streams, under
            # "<name>_depth", which is the convention koch_follower and the
            # hope_jr arms already use for their depth cameras.
            obs["pixels"].update(depths)
            obs["intrinsics"] = intrinsics

        if self.obs_type == "pixels":
            pixels = images.copy()
            pixels.update(depths)
            return {"pixels": pixels, **({"intrinsics": intrinsics} if intrinsics else {})}

        if self.obs_type == "pixels_agent_pos":
            # Validate required fields are present
            if eef_pos is None or eef_quat is None or gripper_qpos is None:
                raise ValueError(
                    f"Missing required robot state fields in raw observation. "
                    f"Got eef_pos={eef_pos is not None}, eef_quat={eef_quat is not None}, "
                    f"gripper_qpos={gripper_qpos is not None}"
                )
            return obs

        raise NotImplementedError(
            f"The observation type '{self.obs_type}' is not supported in LiberoEnv. "
            "Please switch to an image-based obs_type (e.g. 'pixels', 'pixels_agent_pos')."
        )

    def reset(self, seed=None, **kwargs):
        self._ensure_env()
        super().reset(seed=seed)
        self._env.seed(seed)
        raw_obs = self._env.reset()
        if self.init_states and self._init_states is not None:
            raw_obs = self._env.set_init_state(self._init_states[self.init_state_id % len(self._init_states)])
            self.init_state_id += self._reset_stride  # Change init_state_id when reset

        # After reset, objects may be unstable (slightly floating, intersecting, etc.).
        # Step the simulator with a no-op action for a few frames so everything settles.
        # Increasing this value can improve determinism and reproducibility across resets.
        for _ in range(self.num_steps_wait):
            raw_obs, _, _, _ = self._env.step(get_libero_dummy_action())

        if self.control_mode == "absolute":
            for robot in self._env.robots:
                robot.controller.use_delta = False
        elif self.control_mode == "relative":
            for robot in self._env.robots:
                robot.controller.use_delta = True
        else:
            raise ValueError(f"Invalid control mode: {self.control_mode}")
        observation = self._format_raw_obs(raw_obs)
        info = {"is_success": False}
        return observation, info

    def step(self, action: np.ndarray) -> tuple[RobotObservation, float, bool, bool, dict[str, Any]]:
        self._ensure_env()
        assert self._env is not None
        if action.ndim != 1:
            raise ValueError(
                f"Expected action to be 1-D (shape (action_dim,)), "
                f"but got shape {action.shape} with ndim={action.ndim}"
            )
        raw_obs, reward, done, info = self._env.step(action)

        is_success = self._env.check_success()
        terminated = done or is_success
        info.update(
            {
                "task": self.task,
                "task_id": self.task_id,
                "done": done,
                "is_success": is_success,
            }
        )
        observation = self._format_raw_obs(raw_obs)
        # Return the terminal observation unchanged. The caller owns resetting after
        # termination; vector envs created below use NEXT_STEP autoreset. Resetting here
        # would therefore reset twice and skip an initial state.
        truncated = False
        return observation, reward, terminated, truncated, info

    def close(self):
        if self._env is not None:
            try:
                self._env.close()
            finally:
                # LIBERO deletes its inner env on close, so this wrapper must
                # be recreated before the next reset.
                self._env = None


def _make_env_fns(
    *,
    suite,
    suite_name: str,
    task_id: int,
    n_envs: int,
    camera_names: list[str],
    episode_length: int | None,
    init_states: bool,
    gym_kwargs: Mapping[str, Any],
    control_mode: str,
    camera_name_mapping: dict[str, str] | None = None,
    is_libero_plus: bool = False,
) -> list[Callable[[], LiberoEnv]]:
    """Build n_envs factory callables for a single (suite, task_id)."""

    def _make_env(episode_index: int, **kwargs) -> LiberoEnv:
        local_kwargs = dict(kwargs)
        return LiberoEnv(
            task_suite=suite,
            task_id=task_id,
            task_suite_name=suite_name,
            camera_name=camera_names,
            init_states=init_states,
            episode_length=episode_length,
            episode_index=episode_index,
            n_envs=n_envs,
            control_mode=control_mode,
            camera_name_mapping=camera_name_mapping,
            is_libero_plus=is_libero_plus,
            **local_kwargs,
        )

    fns: list[Callable[[], LiberoEnv]] = []
    for episode_index in range(n_envs):
        fns.append(partial(_make_env, episode_index, **gym_kwargs))
    return fns


# ---- Main API ----------------------------------------------------------------


def env_fns(
    task: str,
    n_envs: int,
    gym_kwargs: dict[str, Any] | None = None,
    camera_name: str | Sequence[str] = "agentview_image,robot0_eye_in_hand_image",
    init_states: bool = True,
    control_mode: str = "relative",
    episode_length: int | None = None,
    camera_name_mapping: dict[str, str] | None = None,
    is_libero_plus: bool = False,
) -> dict[str, dict[int, list[Callable[[], Any]]]]:
    """Return `n_envs` LIBERO env factories per task, as `{suite: {task_id: [factory, ...]}}`.

    Notes:
        - n_envs is the number of rollouts *per task* (episode_index = 0..n_envs-1).
        - `task` can be a single suite or a comma-separated list of suites.
        - You may pass `task_ids` (list[int]) inside `gym_kwargs` to restrict tasks per suite.
    """
    if not isinstance(n_envs, int) or n_envs <= 0:
        raise ValueError(f"n_envs must be a positive int; got {n_envs}.")

    gym_kwargs = dict(gym_kwargs or {})
    task_ids_filter = gym_kwargs.pop("task_ids", None)  # optional: limit to specific tasks

    camera_names = parse_camera_names(camera_name)
    suite_names = [s.strip() for s in str(task).split(",") if s.strip()]
    if not suite_names:
        raise ValueError("`task` must contain at least one LIBERO suite name.")

    logger.info(
        "Creating LIBERO envs | suites=%s | n_envs(per task)=%d | init_states=%s",
        suite_names,
        n_envs,
        init_states,
    )
    if task_ids_filter is not None:
        logger.info("Restricting to task_ids=%s", task_ids_filter)

    out: dict[str, dict[int, list[Callable[[], Any]]]] = defaultdict(dict)
    for suite_name in suite_names:
        suite = _get_suite(suite_name)
        total = len(suite.tasks)
        selected = _select_task_ids(total, task_ids_filter)
        if not selected:
            raise ValueError(f"No tasks selected for suite '{suite_name}' (available: {total}).")

        for tid in selected:
            out[suite_name][tid] = _make_env_fns(
                suite=suite,
                episode_length=episode_length,
                suite_name=suite_name,
                task_id=tid,
                n_envs=n_envs,
                camera_names=camera_names,
                init_states=init_states,
                gym_kwargs=gym_kwargs,
                control_mode=control_mode,
                camera_name_mapping=camera_name_mapping,
                is_libero_plus=is_libero_plus,
            )

    return {suite: dict(task_map) for suite, task_map in out.items()}


def sim_settings(task: str, **kwargs: Any) -> dict[str, Any]:
    """Return LIBERO's default fps, control mode, state and action names, and robot type.

    LIBERO's own `control_mode` option, in `kwargs`, is `relative` (eef deltas) or `absolute` (eef poses).
    """
    pose = ("eef.x", "eef.y", "eef.z", "eef.axis_angle.x", "eef.axis_angle.y", "eef.axis_angle.z")
    absolute = kwargs.get("control_mode", "relative") == "absolute"
    commanded = pose if absolute else tuple(name.replace("eef.", "eef.delta.") for name in pose)
    return {
        "fps": (kwargs.get("gym_kwargs") or {}).get("control_freq", 20),
        "control_mode": "eef_pose" if absolute else "delta",
        "state_names": (*pose, "gripper.left.pos", "gripper.right.pos"),
        "action_names": (*commanded, "gripper.command"),
        "robot_type": "panda",
    }
