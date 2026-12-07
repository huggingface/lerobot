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

"""25-DOF Asimov MuJoCo environment, driven by Menlo's pinned 50 Hz walking policy.

This is an idealized flat-floor sim: no motor/observation delay or sensor noise. The policy's
PD gains, armatures, friction and rest pose are from the pinned export's env.yaml. Neither
Python code nor pickle checkpoints are downloaded or executed.
"""

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
from huggingface_hub import hf_hub_download, snapshot_download

from lerobot.robots.asimov.constants import ASIMOV_JOINTS, BASE_ACTIONS
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from lerobot.utils.import_utils import _mujoco_available, _onnxruntime_available, require_package

from .utils import canonical_observation

if TYPE_CHECKING or _mujoco_available:
    import mujoco
if TYPE_CHECKING or _onnxruntime_available:
    import onnxruntime as ort

__all__ = ["canonical_observation", "env_fns", "sim_settings"]

MODEL_REPO = "lerobot/robot-urdfs"
MODEL_REVISION = "1b184a0e9ea822b8f8bfd1382f3ae0b28e1bfad3"
MODEL_FOLDER = "asimov/asimov_1_25dof"
POLICY_REPO = "Menlo/asimov1-locomotion-26-10-26-lower-body-27dof"
POLICY_REVISION = "f6a20fffeed1acabc6aac2a6df80dcf748df14aa"

JOINT_NAMES = tuple(
    name.replace("L_", "left_")
    .replace("R_", "right_")
    .lower()
    .replace("ankle_a", "ankle_pitch")
    .replace("ankle_b", "ankle_roll")
    + "_joint"
    for name in ASIMOV_JOINTS
)
STATE_NAMES = (
    tuple(f"{name}.pos" for name in ASIMOV_JOINTS)
    + tuple(
        f"imu.{group}.{axis}"
        for group, axes in (("gravity", "xyz"), ("gyro", "xyz"), ("quat", "wxyz"))
        for axis in axes
    )
    + ("mode", "faulted")
)
SLOT_ORDER = np.array([0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11])
# kp, kd, armature, frictionloss, effort limit, in firmware order. These are simulation settings,
# not a hardware gain table. Neck joints are held at rest, as in the original passive model.
_LEG_DYNAMICS = [
    (150.0, 5.0, 0.0698, 0.7, 45.0),
    (150.0, 5.0, 0.14, 0.2, 45.0),
    (150.0, 5.0, 0.0687, 0.7, 28.0),
    (150.0, 5.0, 0.033, 0.7, 45.0),
    (224.42, 10.201, 0.42984, 0.4, 72.0),
    (35.2, 1.6, 0.05814, 0.4, 18.0),
]
_ARM_DYNAMICS = [
    (57.0, 5.0, 0.14, 0.2, 30.0),
    (86.0, 5.0, 0.033, 0.7, 25.0),
    (96.0, 5.0, 0.0687, 0.7, 20.0),
    (40.0, 2.0, 0.0242, 0.4, 12.0),
    (40.0, 2.0, 0.0242, 0.4, 12.0),
]
DYNAMICS = np.array(
    _LEG_DYNAMICS * 2
    + _ARM_DYNAMICS * 2
    + [(65.0, 5.0, 0.0698, 0.7, 40.0), (80.0, 15.0, 0.0282528, 0.0, 12.0), (80.0, 15.0, 0.0282528, 0.0, 12.0)]
)


def _assets() -> tuple[Path, Path]:
    model = snapshot_download(
        MODEL_REPO,
        repo_type="dataset",
        revision=MODEL_REVISION,
        allow_patterns=[f"{MODEL_FOLDER}/xml/*", f"{MODEL_FOLDER}/meshes/*"],
    )
    policy = hf_hub_download(POLICY_REPO, "policy.onnx", revision=POLICY_REVISION)
    return Path(model) / MODEL_FOLDER / "xml/asimov_1_25dof.xml", Path(policy)


def _validate(fps: int, cameras: dict[str, tuple[int, int]], velocity_limits: tuple[float, ...]) -> None:
    if fps not in (30, 50, 60):
        raise ValueError("Asimov simulation fps must be 30, 50 or 60.")
    if (
        len(velocity_limits) != 3
        or not np.isfinite(velocity_limits).all()
        or any(v < 0 for v in velocity_limits)
    ):
        raise ValueError("velocity_limits must contain three finite nonnegative values.")
    for name, size in cameras.items():
        if (
            name not in {"front", "overview"}
            or len(size) != 2
            or any(not isinstance(v, int) or v <= 0 for v in size)
        ):
            raise ValueError("Cameras must be front or overview with positive integer (width, height).")


def sim_settings(
    task: str,
    fps: int = 30,
    cameras: dict[str, tuple[int, int]] | None = None,
    velocity_limits: tuple[float, float, float] = (0.3, 0.2, 30.0),
) -> dict[str, Any]:
    """Describe the simulator offline, before loading assets or creating a renderer."""
    cameras = cameras or {}
    _validate(fps, cameras, velocity_limits)
    if task != "walk":
        raise ValueError("Asimov simulation currently offers only the walk task.")
    return {
        "fps": fps,
        "control_mode": "velocity",
        "semantics": "asimov-body-velocity-m-s-deg-s-v1",
        "state_names": STATE_NAMES,
        "action_names": BASE_ACTIONS,
        "robot_type": "asimov",
        "features": {
            OBS_STATE: (len(STATE_NAMES),),
            ACTION: (3,),
            **{f"{OBS_IMAGES}.{name}": (height, width, 3) for name, (width, height) in cameras.items()},
        },
    }


def env_fns(task: str, n_envs: int, **kwargs: Any) -> dict[str, dict[int, list[Callable[[], gym.Env]]]]:
    """Build independent environments through LeRobot's shared simulation interface."""
    sim_settings(task, **kwargs)
    return {task: {0: [partial(AsimovEnv, **kwargs) for _ in range(n_envs)]}}


class AsimovEnv(gym.Env):
    """Free-base physics with torque-limited PD tracking of a learned leg controller.

    One step consumes body-frame (forward m/s, left m/s, yaw deg/s). Physics runs at 200 Hz,
    the walking policy at 50 Hz, independent of the outer teleop/recording rate. At 30/60 Hz,
    observation timestamps differ from the nominal grid by at most half a physics tick.
    """

    metadata = {"render_modes": ["rgb_array"]}
    task_description = "Walk Asimov on a flat floor"

    def __init__(
        self,
        fps: int = 30,
        cameras: dict[str, tuple[int, int]] | None = None,
        velocity_limits: tuple[float, float, float] = (0.3, 0.2, 30.0),
    ) -> None:
        require_package("mujoco", extra="asimov-sim")
        require_package("onnxruntime", extra="asimov-sim")
        self.fps, self.cameras = fps, cameras or {}
        _validate(fps, self.cameras, velocity_limits)
        self.limits = np.array(velocity_limits, dtype=np.float32)
        self._max_episode_steps = 600 * fps
        self.action_space = gym.spaces.Box(-self.limits, self.limits, dtype=np.float32)
        self.observation_space = gym.spaces.Dict(
            {
                "agent_pos": gym.spaces.Box(-np.inf, np.inf, (len(STATE_NAMES),), np.float32),
                "pixels": gym.spaces.Dict(
                    {
                        name: gym.spaces.Box(0, 255, (h, w, 3), np.uint8)
                        for name, (w, h) in self.cameras.items()
                    }
                ),
            }
        )
        xml, policy = _assets()
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(policy), sess_options=options, providers=["CPUExecutionProvider"]
        )
        meta = {
            k: json.loads(v)
            for k, v in self.session.get_modelmeta().custom_metadata_map.items()
            if k
            in {
                "joint_names",
                "obs_dim",
                "action_dim",
                "sim_dt",
                "decimation",
                "action_offset",
                "action_scale",
                "action_clip",
            }
        }
        if (
            meta.get("joint_names") != list(JOINT_NAMES[:12])
            or meta.get("obs_dim") != 45
            or meta.get("action_dim") != 12
            or meta.get("sim_dt") != 0.005
            or meta.get("decimation") != 4
            or not {"action_scale", "action_clip", "action_offset"} <= meta.keys()
        ):
            raise ValueError("The pinned Asimov policy does not match the simulation controller.")
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (
            len(inputs) != 1
            or inputs[0].shape != [1, 45]
            or inputs[0].type != "tensor(float)"
            or len(outputs) != 1
            or outputs[0].shape != [1, 12]
            or outputs[0].type != "tensor(float)"
        ):
            raise ValueError("The Asimov policy must map float32 [1, 45] observations to [1, 12] actions.")
        self.input_name = inputs[0].name
        self.scale = np.array(meta["action_scale"], dtype=np.float64)
        self.clip = np.array(
            [
                [(-np.inf if lo is None else lo), (np.inf if hi is None else hi)]
                for lo, hi in meta["action_clip"]
            ]
        )
        self.rest = np.array(
            meta["action_offset"] + [-0.25, -0.05, 0.0, 0.4, 0.0, 0.25, 0.05, 0.0, -0.4, 0.0, 0.0, 0.0, 0.0]
        )
        if (
            self.scale.shape != (12,)
            or not np.isfinite(self.scale).all()
            or self.rest.shape != (25,)
            or not np.isfinite(self.rest).all()
            or self.clip.shape != (12, 2)
            or np.isnan(self.clip).any()
            or np.any(self.clip[:, 0] > self.clip[:, 1])
        ):
            raise ValueError("Invalid Asimov controller action scale, offset or limits.")
        spec = mujoco.MjSpec.from_file(str(xml))
        spec.option.timestep = 0.005
        for actuator in list(spec.actuators):
            actuator.delete()
        for name, (_kp, _kd, armature, friction, effort) in zip(JOINT_NAMES, DYNAMICS, strict=True):
            joint = spec.joint(name)
            joint.armature, joint.frictionloss = armature, friction
            joint.actfrcrange = (-effort, effort)
            actuator = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            # A fixed unit gain and no bias implement a torque motor, including on MuJoCo 3.3.
            actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            actuator.biastype = mujoco.mjtBias.mjBIAS_NONE
            actuator.gainprm[0] = 1.0
            actuator.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
            actuator.ctrlrange = (-effort, effort)
        spec.body("neck_pitch_link").add_camera(
            name="front", pos=(0.09, 0.0, 0.06), xyaxes=(0.0, -1.0, 0.0, 0.0, 0.0, 1.0), fovy=90.0
        )
        self.model = spec.compile()
        # Respect requested image sizes beyond the XML's default offscreen framebuffer.
        self.model.vis.global_.offwidth = max(
            self.model.vis.global_.offwidth, *(w for w, _ in self.cameras.values()), 1
        )
        self.model.vis.global_.offheight = max(
            self.model.vis.global_.offheight, *(h for _, h in self.cameras.values()), 1
        )
        self.model.jnt_stiffness[:] = 0.0
        self.model.dof_damping[:] = 0.0
        self.data = mujoco.MjData(self.model)
        self.qids = np.array([self.model.joint(name).qposadr[0] for name in JOINT_NAMES])
        self.vids = np.array([self.model.joint(name).dofadr[0] for name in JOINT_NAMES])
        self.pelvis = self.model.body("pelvis_link").id
        self.torso = self.model.body("waist_yaw_link").id
        self.renderers: dict[str, Any] = {}
        self.overview = mujoco.MjvCamera()
        self.overview.distance, self.overview.azimuth, self.overview.elevation = 2.5, 135.0, -20.0
        self.steps = self.ticks = 0
        self.last_action: np.ndarray = np.zeros(12, dtype=np.float32)
        self.target = self.rest.copy()
        self.fallen = False

    def _imu(self, body: int) -> tuple[np.ndarray, np.ndarray]:
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 1)
        gravity = self.data.xmat[body].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        return velocity[:3], gravity

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = (0.0, 0.0, 0.63)
        self.data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        self.data.qpos[self.qids] = self.rest
        self.last_action[:] = 0.0
        self.target = self.rest.copy()
        self.steps = self.ticks = 0
        self.fallen = False
        mujoco.mj_forward(self.model, self.data)
        return self._observation(), self._info()

    def _policy_step(self, command: np.ndarray) -> None:
        gyro, gravity = self._imu(self.torso)
        obs = np.concatenate(
            (
                gyro * 0.25,
                gravity,
                command,
                (self.data.qpos[self.qids[:12]] - self.rest[:12])[SLOT_ORDER],
                self.data.qvel[self.vids[:12]][SLOT_ORDER] * 0.1,
                self.last_action,
            )
        ).astype(np.float32)
        action = self.session.run(None, {self.input_name: obs[None]})[0][0]
        if action.shape != (12,) or not np.isfinite(action).all():
            raise RuntimeError("The Asimov walking policy returned an invalid action.")
        self.last_action = action.copy()
        self.target[:12] = np.clip(self.rest[:12] + self.scale * action, self.clip[:, 0], self.clip[:, 1])

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError("Asimov requires three finite body velocity commands.")
        if self.fallen or self.steps >= self._max_episode_steps:
            raise RuntimeError("Reset the Asimov simulation after the episode ends.")
        command = np.clip(action, -self.limits, self.limits).astype(np.float64)
        command[2] = np.deg2rad(command[2])
        self.steps += 1
        target_tick = round(self.steps * 200 / self.fps)
        while self.ticks < target_tick:
            if self.ticks % 4 == 0:
                self._policy_step(command)
            torque = (
                DYNAMICS[:, 0] * (self.target - self.data.qpos[self.qids])
                - DYNAMICS[:, 1] * self.data.qvel[self.vids]
            )
            self.data.ctrl[:] = np.clip(torque, -DYNAMICS[:, 4], DYNAMICS[:, 4])
            mujoco.mj_step(self.model, self.data)
            self.ticks += 1
        mujoco.mj_forward(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise RuntimeError("Asimov simulation became non-finite.")
        self.fallen = bool(self.data.xpos[self.pelvis, 2] < 0.35 or self._imu(self.pelvis)[1][2] > -0.5)
        return self._observation(), 0.0, self.fallen, self.steps >= self._max_episode_steps, self._info()

    def _observation(self) -> dict:
        joints = self.data.qpos[self.qids].copy()
        for a, b in ((4, 5), (10, 11)):
            pitch, roll = joints[a], joints[b]
            joints[a], joints[b] = 2.02 * pitch - 0.8 * roll, -2.02 * pitch - 0.8 * roll
        gyro, gravity = self._imu(self.pelvis)
        state = np.concatenate(
            (
                joints,
                gravity,
                gyro,
                self.data.xquat[self.pelvis],
                [5.0 if self.fallen else 2.0, float(self.fallen)],
            )
        ).astype(np.float32)
        pixels = {}
        for name, (width, height) in self.cameras.items():
            if name not in self.renderers:
                self.renderers[name] = mujoco.Renderer(self.model, height=height, width=width)
            self.overview.lookat[:] = self.data.xpos[self.pelvis]
            renderer = self.renderers[name]
            renderer.update_scene(self.data, camera=self.overview if name == "overview" else name)
            pixels[name] = renderer.render().copy()
        return {"agent_pos": state, "pixels": pixels}

    def _info(self) -> dict:
        return {
            "is_success": False,
            "sim_time": float(self.data.time),
            "base_position": self.data.xpos[self.pelvis].copy(),
            "fallen": self.fallen,
        }

    def close(self) -> None:
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers.clear()
