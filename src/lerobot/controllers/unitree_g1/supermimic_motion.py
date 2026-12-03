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

"""Reference motion clips and goal features for the SuperMimic controller.

Clips load from mjlab motion files (``.npz`` written by ``mjlab.scripts.csv_to_npz``) or
from raw retargeted CSVs, which are resampled to the control rate the way ``csv_to_npz``
does it. The goal features follow the official SuperMimic release
(https://github.com/HybridRobotics/supermimic, Apache-2.0): ``NUM_GOAL_FRAMES`` reference
frames spaced ``GOAL_FRAME_STRIDE`` control steps apart, clamped to the clip's last frame.

Quaternions are ``(w, x, y, z)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5

# Joint columns of a retargeted G1 CSV, the order ``mjlab.scripts.csv_to_npz`` assumes.
CSV_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)


def yaw_quat(q: np.ndarray) -> np.ndarray:
    """The rotation about the world z-axis contained in ``q``."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    zeros = np.zeros_like(yaw)
    return np.stack((np.cos(yaw / 2), zeros, zeros, np.sin(yaw / 2)), axis=-1)


def quat_to_rot6d(q: np.ndarray) -> np.ndarray:
    """First two columns of the rotation matrix, flattened row-major: ``[R00, R01, R10, R11, R20, R21]``."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
        ),
        axis=-1,
    )


def quat_slerp(a: np.ndarray, b: np.ndarray, blend: np.ndarray) -> np.ndarray:
    """Row-wise spherical interpolation from ``a`` to ``b`` (shortest arc)."""
    dot = (a * b).sum(-1)
    b = np.where(dot[:, None] < 0, -b, b)
    dot = np.abs(dot)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta = np.sin(theta)
    linear = sin_theta < 1e-6
    safe = np.where(linear, 1.0, sin_theta)
    wa = np.where(linear, 1 - blend, np.sin((1 - blend) * theta) / safe)
    wb = np.where(linear, blend, np.sin(blend * theta) / safe)
    out = wa[:, None] * a + wb[:, None] * b
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def _reorder(joint_pos: np.ndarray, source: Sequence[str], target: Sequence[str], path: Path) -> np.ndarray:
    missing = sorted(set(target) - set(source))
    if missing:
        raise ValueError(f"{path} lacks the policy joints {missing}")
    index = [list(source).index(name) for name in target]
    return joint_pos[:, index]


def load_npz_clip(path: Path, joint_names: Sequence[str], fps: float) -> dict[str, np.ndarray]:
    """An mjlab motion file, its joints in ``joint_names`` order. It must already be at ``fps``."""
    with np.load(path) as data:
        missing = [key for key in ("root_pos_w", "root_quat_w", "joint_pos", "joint_vel") if key not in data]
        if missing:
            raise ValueError(f"{path} is not an mjlab motion file; it lacks {missing}")
        clip_fps = float(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data else fps
        if abs(clip_fps - fps) > 1e-6:
            raise ValueError(f"{path} is at {clip_fps} fps; the policy runs at {fps}")
        source = [str(name) for name in data["joint_names"]] if "joint_names" in data else list(joint_names)
        return {
            "root_pos": data["root_pos_w"].astype(np.float32),
            "root_quat": data["root_quat_w"].astype(np.float32),
            "joint_pos": _reorder(data["joint_pos"], source, joint_names, path).astype(np.float32),
            "joint_vel": _reorder(data["joint_vel"], source, joint_names, path).astype(np.float32),
        }


def load_csv_clip(
    path: Path, joint_names: Sequence[str], source_fps: float, fps: float
) -> dict[str, np.ndarray]:
    """A retargeted CSV (rows ``[root_pos(3), root_quat_xyzw(4), joints]``) resampled to ``fps``.

    Mirrors ``mjlab.scripts.csv_to_npz``: linear interpolation of positions, slerp of the root
    orientation, central-difference joint velocities.
    """
    rows = np.loadtxt(path, delimiter=",", comments="#", dtype=np.float64, ndmin=2)
    if rows.shape[0] < 2 or rows.shape[1] != 7 + len(CSV_JOINT_NAMES):
        raise ValueError(
            f"{path} needs at least two rows of {7 + len(CSV_JOINT_NAMES)} columns, got {rows.shape}"
        )
    position, quat, joints = rows[:, :3], rows[:, [6, 3, 4, 5]], rows[:, 7:]
    source_frames = rows.shape[0]
    duration = (source_frames - 1) / source_fps
    num_frames = math.floor(duration * fps + 1e-6) + 1
    sample = np.arange(num_frames) / fps * source_fps
    lower = np.minimum(np.floor(sample).astype(np.int64), source_frames - 1)
    upper = np.minimum(lower + 1, source_frames - 1)
    blend = sample - lower

    def lerp(values: np.ndarray) -> np.ndarray:
        return values[lower] * (1 - blend[:, None]) + values[upper] * blend[:, None]

    joint_pos = _reorder(lerp(joints), CSV_JOINT_NAMES, joint_names, path)
    return {
        "root_pos": lerp(position).astype(np.float32),
        "root_quat": quat_slerp(quat[lower], quat[upper], blend).astype(np.float32),
        "joint_pos": joint_pos.astype(np.float32),
        "joint_vel": np.gradient(joint_pos, 1.0 / fps, axis=0).astype(np.float32),
    }


def motion_files(path: str | Path) -> list[Path]:
    """``path`` itself if it is a file, else the ``.npz`` and ``.csv`` clips in it sorted by name."""
    path = Path(path).expanduser()
    files = sorted(p for p in path.iterdir() if p.suffix in (".npz", ".csv")) if path.is_dir() else [path]
    if not files or not all(file.is_file() for file in files):
        raise FileNotFoundError(f"No reference motion clips (.npz or .csv) at {path}")
    return files


class MotionClips:
    """Concatenated reference clips at the control rate, indexed by global frame.

    ``root_pos`` (F, 3) and ``root_quat`` (F, 4) are the pelvis world pose; ``joint_pos`` and
    ``joint_vel`` (F, J) follow the policy's joint order.
    """

    def __init__(self, clips: Sequence[dict[str, np.ndarray]], names: Sequence[str]):
        if not clips or len(clips) != len(names):
            raise ValueError("MotionClips needs one name per clip and at least one clip")
        lengths = [clip["joint_pos"].shape[0] for clip in clips]
        if min(lengths) < 2:
            raise ValueError("Every clip needs at least two frames")
        self.names = list(names)
        self.root_pos = np.concatenate([clip["root_pos"] for clip in clips])
        self.root_quat = np.concatenate([clip["root_quat"] for clip in clips])
        self.joint_pos = np.concatenate([clip["joint_pos"] for clip in clips])
        self.joint_vel = np.concatenate([clip["joint_vel"] for clip in clips])
        self.clip_start = np.cumsum([0, *lengths[:-1]])
        self.clip_end = self.clip_start + np.asarray(lengths) - 1

    @classmethod
    def load(
        cls, path: str | Path, joint_names: Sequence[str], fps: float, csv_fps: float = 30.0
    ) -> MotionClips:
        files = motion_files(path)
        clips = [
            load_npz_clip(file, joint_names, fps)
            if file.suffix == ".npz"
            else load_csv_clip(file, joint_names, csv_fps, fps)
            for file in files
        ]
        return cls(clips, [file.stem for file in files])

    @property
    def num_clips(self) -> int:
        return len(self.names)

    def clip_frames(self, clip: int) -> tuple[int, int]:
        """First and last global frame of ``clip``, inclusive."""
        return int(self.clip_start[clip]), int(self.clip_end[clip])

    def window(self, frame: int, clip: int) -> np.ndarray:
        """Global frames ``frame + k * GOAL_FRAME_STRIDE`` for ``k < NUM_GOAL_FRAMES``, clamped to the clip."""
        offsets: np.ndarray = np.arange(NUM_GOAL_FRAMES) * GOAL_FRAME_STRIDE
        return np.minimum(frame + offsets, self.clip_end[clip])


def goal_features(
    clips: MotionClips,
    frames: np.ndarray,
    robot_quat: np.ndarray,
    heading_alignment: np.ndarray,
    still: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """The actor's ``command`` and ``motion_anchor_ori_b`` goal terms for the reference ``frames``.

    ``command`` is ``[joint_pos, joint_vel]`` per frame. ``motion_anchor_ori_b`` is the 6D
    rotation of each reference pelvis orientation, turned by ``heading_alignment``, relative to
    the robot's pelvis ``robot_quat``. ``still`` zeroes the joint velocities, for holding a pose.
    """
    joint_vel = np.zeros_like(clips.joint_vel[frames]) if still else clips.joint_vel[frames]
    command = np.concatenate((clips.joint_pos[frames], joint_vel), axis=-1).reshape(-1)
    target = quat_mul(heading_alignment, clips.root_quat[frames])
    relative = quat_mul(quat_conjugate(robot_quat)[None], target)
    return command.astype(np.float32), quat_to_rot6d(relative).reshape(-1).astype(np.float32)
