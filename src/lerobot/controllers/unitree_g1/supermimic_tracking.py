#!/usr/bin/env python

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

"""SuperMimic motion-tracking controller for the Unitree G1 (29 DoF).

Runs the motion policy exported by the official SuperMimic trainer
(https://github.com/HybridRobotics/supermimic, ``policy_motion.onnx``). The export follows
mjlab's tracking contract: inputs ``obs`` and ``time_step``, output ``actions`` among others,
with the joint order, PD gains, default pose, action scale and observation layout in the
ONNX metadata. The policy must be trained with ``--runner.actor-obs proprio``; the default
``rep_state`` actor reads simulator state that the robot cannot measure.

Each 50 Hz tick the observation is, in the metadata's term order:

- ``projected_gravity`` (3), ``base_ang_vel`` (3), ``joint_pos`` (29, relative to the default
  pose), ``joint_vel`` (29), ``actions`` (29, previous raw output), each over the export's
  history length, oldest first, term after term;
- ``command``: joint positions and velocities of 10 reference frames 5 steps apart;
- ``motion_anchor_ori_b``: those frames' pelvis orientation relative to the robot pelvis, 6D.

The raw action maps to joint targets ``default_joint_pos + action_scale * action``.

One policy tracks every clip it was trained on. R1 / L1 on the Unitree remote (or the
simulator's gamepad) select the next / previous clip, START plays the selected clip or replays
a finished one. Phases: ``hold`` balances at the selected clip's first frame until START or
``controller.play`` is pressed, or right away with ``autoplay``; ``track`` advances one
reference frame per tick; ``done`` balances at the clip's last frame. Switching clips
mid-motion is not part of the policy's training and may fail.

The reference orientation is rotated about the vertical so the selected clip's first frame
faces the robot's heading.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from lerobot.robots.unitree_g1.g1_utils import NUM_MOTORS, G1_29_JointIndex, get_gravity_orientation

from .proprio import read_proprio
from .supermimic_motion import (
    GOAL_FRAME_STRIDE,
    NUM_GOAL_FRAMES,
    MotionClips,
    goal_features,
    quat_conjugate,
    quat_mul,
    yaw_quat,
)

if TYPE_CHECKING:
    from lerobot.robots.unitree_g1.config_unitree_g1 import UnitreeG1Config

logger = logging.getLogger(__name__)

CONTROL_DT = 0.02  # mjlab G1 tracking: 4 physics steps of 5 ms
POLICY_FILE = "policy_motion.onnx"

SENSOR_TERMS = ("projected_gravity", "base_ang_vel", "joint_pos", "joint_vel", "actions")
GOAL_TERMS = ("command", "motion_anchor_ori_b")
ANCHOR_BODY = "pelvis"

PLAY_KEY = "controller.play"
CLIP_KEY = "controller.clip"
FRAME_KEY = "controller.frame"
PHASE_KEY = "controller.phase"
DONE_KEY = "controller.done"
INFERENCE_MS_KEY = "controller.inference_ms"

# Bits of the Unitree remote key field (bytes 2-3 of ``wireless_remote``, little-endian).
REMOTE_R1 = 1 << 0
REMOTE_L1 = 1 << 1
REMOTE_START = 1 << 2

_LATENCY_WINDOW = 20_000


class Phase(IntEnum):
    HOLD = 0
    TRACK = 1
    DONE = 2


def dds_joint_name(joint_name: str) -> str:
    """``left_hip_pitch_joint`` -> ``kLeftHipPitch``, the ``G1_29_JointIndex`` naming."""
    return "k" + "".join(part.capitalize() for part in joint_name.removesuffix("_joint").split("_"))


def remote_keys(wireless_remote) -> int:
    """Pressed-key bit field of a raw Unitree ``wireless_remote`` buffer (0 when absent)."""
    if wireless_remote is None or len(wireless_remote) < 4:
        return 0
    return int(wireless_remote[2]) | int(wireless_remote[3]) << 8


@dataclass(frozen=True)
class PolicySpec:
    """The deployment contract read from the ONNX metadata, joints in policy order."""

    joint_names: list[str]
    kp: np.ndarray
    kd: np.ndarray
    default_joint_pos: np.ndarray
    action_scale: np.ndarray
    observation_names: list[str]
    history_length: int

    @classmethod
    def from_metadata(cls, metadata: dict[str, str]) -> PolicySpec:
        def floats(key: str) -> np.ndarray:
            return np.array([float(value) for value in metadata[key].split(",")], dtype=np.float32)

        missing = [
            key
            for key in (
                "joint_names",
                "joint_stiffness",
                "joint_damping",
                "default_joint_pos",
                "action_scale",
                "observation_names",
            )
            if key not in metadata
        ]
        if missing:
            raise ValueError(
                f"The policy's ONNX metadata lacks {missing}; export it with the SuperMimic trainer"
            )

        observation_names = metadata["observation_names"].split(",")
        if sorted(observation_names) != sorted(SENSOR_TERMS + GOAL_TERMS):
            raise ValueError(
                f"Unsupported observation terms {observation_names}; expected a motion policy trained "
                f"with --runner.actor-obs proprio, whose terms are {list(SENSOR_TERMS + GOAL_TERMS)}"
            )
        anchor = metadata.get("anchor_body_name", ANCHOR_BODY)
        if anchor != ANCHOR_BODY:
            raise ValueError(f"The policy tracks a {anchor!r} anchor; the G1 IMU measures the {ANCHOR_BODY}")

        joint_names = metadata["joint_names"].split(",")
        num_joints = len(joint_names)
        action_scale = floats("action_scale")
        if action_scale.size == 1:
            action_scale = np.full(num_joints, action_scale[0], dtype=np.float32)
        spec = cls(
            joint_names=joint_names,
            kp=floats("joint_stiffness"),
            kd=floats("joint_damping"),
            default_joint_pos=floats("default_joint_pos"),
            action_scale=action_scale,
            observation_names=observation_names,
            history_length=cls._history_length(metadata),
        )
        for name in ("kp", "kd", "default_joint_pos", "action_scale"):
            if getattr(spec, name).shape != (num_joints,):
                raise ValueError(
                    f"The policy's {name} has {getattr(spec, name).size} values for {num_joints} joints"
                )
        return spec

    @staticmethod
    def _history_length(metadata: dict[str, str]) -> int:
        """The sensor terms' shared history length (goal terms always have one frame)."""
        raw = metadata.get("observation_history_lengths")
        if raw is None:
            return 1
        names = metadata["observation_names"].split(",")
        lengths = {name: int(float(value)) for name, value in zip(names, raw.split(","), strict=True)}
        sensor = {lengths[name] for name in SENSOR_TERMS if name in lengths}
        if len(sensor) != 1 or any(lengths.get(name, 1) != 1 for name in GOAL_TERMS):
            raise ValueError(f"Unsupported observation history lengths {lengths}")
        return sensor.pop()

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def observation_dim(self) -> int:
        widths = {"projected_gravity": 3, "base_ang_vel": 3}
        sensor = sum(widths.get(name, self.num_joints) for name in SENSOR_TERMS) * self.history_length
        return sensor + NUM_GOAL_FRAMES * (2 * self.num_joints + 6)


def resolve_policy_path(policy: str, revision: str | None = None) -> Path:
    """A local ``.onnx`` file or directory holding ``policy_motion.onnx``, else a Hub model repo."""
    path = Path(policy).expanduser()
    if path.is_file():
        return path
    if path.is_dir():
        return path / POLICY_FILE
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=policy, filename=POLICY_FILE, revision=revision))


def load_session(path: Path, num_threads: int = 1) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = num_threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


class SuperMimicController:
    """Tracks reference clips with an official SuperMimic motion policy at 50 Hz."""

    control_dt = CONTROL_DT

    def __init__(
        self,
        session: Any,
        clips: MotionClips,
        *,
        start_clip: int | str = 0,
        autoplay: bool = False,
        auto_advance: bool = False,
    ):
        self.session = session
        self.spec = spec = PolicySpec.from_metadata(dict(session.get_modelmeta().custom_metadata_map))
        if isinstance(start_clip, str):
            if start_clip not in clips.names:
                raise ValueError(f"Unknown clip {start_clip!r}; loaded clips are {clips.names}")
            start_clip = clips.names.index(start_clip)
        if not 0 <= start_clip < clips.num_clips:
            raise ValueError(f"Clip index {start_clip} is outside the {clips.num_clips} loaded clips")
        if clips.joint_pos.shape[1] != spec.num_joints:
            raise ValueError(
                f"Clips have {clips.joint_pos.shape[1]} joints; the policy has {spec.num_joints}"
            )

        inputs = {node.name: node for node in session.get_inputs()}
        if "obs" not in inputs:
            raise ValueError(
                f"The policy has inputs {list(inputs)}; expected the motion export's obs and time_step"
            )
        obs_dim = inputs["obs"].shape[-1]
        if isinstance(obs_dim, int) and obs_dim != spec.observation_dim():
            raise ValueError(
                f"The policy takes {obs_dim} observations; its metadata implies {spec.observation_dim()} "
                f"({NUM_GOAL_FRAMES} goal frames, stride {GOAL_FRAME_STRIDE})"
            )
        self._time_step_dtype = (
            np.int64 if "time_step" in inputs and "int" in inputs["time_step"].type else np.float32
        )
        self._has_time_step = "time_step" in inputs

        self.clips = clips
        self.start_clip = start_clip
        self.autoplay = autoplay
        self.auto_advance = auto_advance

        self.slots = np.array([G1_29_JointIndex[dds_joint_name(name)].value for name in spec.joint_names])
        if sorted(self.slots.tolist()) != list(range(NUM_MOTORS)):
            raise ValueError("The policy's joints must cover every G1 29-DoF motor exactly once")
        self._joint_keys = [f"{G1_29_JointIndex(slot).name}.q" for slot in self.slots]

        first_frame, _ = clips.clip_frames(start_clip)
        self.kp = self._to_slots(spec.kp)
        self.kd = self._to_slots(spec.kd)
        self.default_angles = self._to_slots(clips.joint_pos[first_frame])
        self.action_ft = {PLAY_KEY: float}

        self._latencies: deque[float] = deque(maxlen=_LATENCY_WINDOW)
        self.reset()

    @classmethod
    def from_robot_config(cls, config: UnitreeG1Config) -> SuperMimicController:
        settings = config.supermimic
        if settings.motions is None:
            raise ValueError("SuperMimicController needs supermimic.motions")
        path = resolve_policy_path(settings.policy, settings.revision)
        session = load_session(path, settings.num_threads)
        spec = PolicySpec.from_metadata(dict(session.get_modelmeta().custom_metadata_map))
        clips = MotionClips.load(settings.motions, spec.joint_names, 1.0 / CONTROL_DT, settings.csv_fps)
        logger.info("SuperMimic policy %s, %d clips: %s", path, clips.num_clips, ", ".join(clips.names))
        return cls(
            session,
            clips,
            start_clip=settings.start_clip if settings.start_clip is not None else 0,
            autoplay=settings.autoplay,
            auto_advance=settings.auto_advance,
        )

    def _to_slots(self, values: np.ndarray) -> np.ndarray:
        out: np.ndarray = np.zeros(NUM_MOTORS, dtype=np.float32)
        out[self.slots] = values
        return out

    @property
    def default_base_pose(self) -> np.ndarray:
        """Pelvis ``[x, y, z, qw, qx, qy, qz]`` of the start clip's first frame, at the world origin."""
        frame, _ = self.clips.clip_frames(self.start_clip)
        position = self.clips.root_pos[frame].copy()
        position[:2] = 0.0
        return np.concatenate((position, self.clips.root_quat[frame])).astype(np.float32)

    @property
    def phase(self) -> Phase:
        return self._phase

    @property
    def clip(self) -> int:
        return self._clip

    @property
    def clip_name(self) -> str:
        return self.clips.names[self._clip]

    @property
    def frame(self) -> int:
        """Global reference frame of the current tick."""
        return self._frame

    def latency_stats(self) -> dict[str, float]:
        """Tick compute time in milliseconds (observation, goal, inference, action mapping)."""
        if not self._latencies:
            return {}
        values = np.asarray(self._latencies) * 1e3
        return {
            "count": float(values.size),
            "mean": float(values.mean()),
            "p50": float(np.percentile(values, 50)),
            "p99": float(np.percentile(values, 99)),
            "max": float(values.max()),
        }

    def reset(self) -> None:
        self._history: dict[str, deque[np.ndarray]] = {
            name: deque(maxlen=self.spec.history_length) for name in SENSOR_TERMS
        }
        self._previous_action: np.ndarray = np.zeros(self.spec.num_joints, dtype=np.float32)
        self._previous_keys = 0
        self._previous_play = False
        self._last_inference_s = 0.0
        self.select_clip(self.start_clip)

    def select_clip(self, clip: int) -> None:
        """Rewind to the first frame of ``clip`` (wrapped into range), playing it with ``autoplay``."""
        self._clip = clip % self.clips.num_clips
        self._frame, self._last_frame = self.clips.clip_frames(self._clip)
        self._heading_alignment: np.ndarray | None = None
        self._phase = Phase.TRACK if self.autoplay else Phase.HOLD
        logger.info(
            "SuperMimic clip %d/%d: %s (%s)",
            self._clip + 1,
            self.clips.num_clips,
            self.clip_name,
            "playing" if self._phase == Phase.TRACK else "press START to play",
        )

    def observation_state(self) -> dict[str, float]:
        first_frame, _ = self.clips.clip_frames(self._clip)
        return {
            CLIP_KEY: float(self._clip),
            FRAME_KEY: float(self._frame - first_frame),
            PHASE_KEY: float(self._phase),
            DONE_KEY: float(self._phase == Phase.DONE),
            INFERENCE_MS_KEY: self._last_inference_s * 1e3,
        }

    def _handle_input(self, action: dict, lowstate) -> None:
        keys = remote_keys(getattr(lowstate, "wireless_remote", None))
        pressed = keys & ~self._previous_keys
        self._previous_keys = keys
        play = float(action.get(PLAY_KEY, 0.0)) > 0.5
        play_pressed = play and not self._previous_play
        self._previous_play = play

        if pressed & REMOTE_R1:
            self.select_clip(self._clip + 1)
        elif pressed & REMOTE_L1:
            self.select_clip(self._clip - 1)
        elif pressed & REMOTE_START or play_pressed:
            if self._phase == Phase.DONE:
                self.select_clip(self._clip)
            if self._phase == Phase.HOLD:
                self._phase = Phase.TRACK
                logger.info("SuperMimic playing %s", self.clip_name)

    def build_observation(self, lowstate) -> np.ndarray:
        """The policy's ``obs`` vector for this tick; pushes the sensor terms onto the history."""
        proprio = read_proprio(lowstate)
        quat: np.ndarray = proprio.quat.astype(np.float64)
        quat = quat / np.linalg.norm(quat)
        sensor = {
            "projected_gravity": get_gravity_orientation(quat),
            "base_ang_vel": proprio.ang_vel,
            "joint_pos": proprio.q[self.slots] - self.spec.default_joint_pos,
            "joint_vel": proprio.dq[self.slots],
            "actions": self._previous_action,
        }
        for name, value in sensor.items():
            history = self._history[name]
            if not history:
                history.extend([value] * self.spec.history_length)
            else:
                history.append(value)

        if self._heading_alignment is None:
            first_frame, _ = self.clips.clip_frames(self._clip)
            self._heading_alignment = quat_mul(
                yaw_quat(quat), quat_conjugate(yaw_quat(self.clips.root_quat[first_frame].astype(np.float64)))
            )
        if self._phase == Phase.TRACK:
            frames = self.clips.window(self._frame, self._clip)
        else:
            frames = np.full(NUM_GOAL_FRAMES, self._frame)
        command, anchor_ori = goal_features(
            self.clips, frames, quat, self._heading_alignment, still=self._phase != Phase.TRACK
        )
        goal = {"command": command, "motion_anchor_ori_b": anchor_ori}

        parts = [
            np.concatenate(list(self._history[name])) if name in self._history else goal[name]
            for name in self.spec.observation_names
        ]
        return np.concatenate(parts).astype(np.float32)

    def run_step(self, action: dict, lowstate) -> dict:
        if lowstate is None:
            return {}
        started = time.perf_counter()
        self._handle_input(action, lowstate)

        obs = self.build_observation(lowstate)
        feeds = {"obs": obs[None]}
        if self._has_time_step:
            first_frame, _ = self.clips.clip_frames(self._clip)
            feeds["time_step"] = np.array([[self._frame - first_frame]], dtype=self._time_step_dtype)
        raw_action = np.asarray(self.session.run(["actions"], feeds)[0], dtype=np.float32).reshape(-1)
        self._previous_action = raw_action
        targets = self.spec.default_joint_pos + self.spec.action_scale * raw_action

        if self._phase == Phase.TRACK:
            if self._frame < self._last_frame:
                self._frame += 1
            elif self.auto_advance:
                self.select_clip(self._clip + 1)
            else:
                self._phase = Phase.DONE
                logger.info(
                    "SuperMimic finished %s; press START to replay or R1/L1 to switch", self.clip_name
                )

        self._last_inference_s = time.perf_counter() - started
        self._latencies.append(self._last_inference_s)
        return {key: float(value) for key, value in zip(self._joint_keys, targets, strict=True)}
