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
from typing import TYPE_CHECKING

import numpy as np
import torch

from lerobot.lerobot_types import RobotAction
from lerobot.robots.unitree_g1.g1_utils import (
    G1_LOCOMOTION_JOINTS,
    G1_OPTIONAL_WAIST_JOINTS,
    G1_POLICY_JOINTS,
    REMOTE_AXES,
    REMOTE_KEYS,
)

from ..configs import HolosomaLocomotionConfig
from ..controller import LowLevelState, PreparedStep, StatefulController
from ..hub import load_onnx_policy
from ..processors import make_controller_processors

if TYPE_CHECKING:
    import onnxruntime as ort

logger = logging.getLogger(__name__)

DEFAULT_ANGLES: np.ndarray = np.zeros(29, dtype=np.float32)
DEFAULT_ANGLES[[0, 6]] = -0.312  # Hip pitch
DEFAULT_ANGLES[[3, 9]] = 0.669  # Knee
DEFAULT_ANGLES[[4, 10]] = -0.363  # Ankle pitch
DEFAULT_ANGLES[[15, 22]] = 0.2  # Shoulder pitch
DEFAULT_ANGLES[16] = 0.2  # Left shoulder roll
DEFAULT_ANGLES[23] = -0.2  # Right shoulder roll
DEFAULT_ANGLES[[18, 25]] = 0.6  # Elbow

# Control parameters
ACTION_SCALE = 0.25
CONTROL_DT = 0.005  # 200Hz
ANG_VEL_SCALE = 0.25
DOF_POS_SCALE = 1.0
DOF_VEL_SCALE = 0.05
GAIT_PERIOD = 0.5

# Policy filename mapping
POLICY_FILES = {
    "fastsac": "fastsac_g1_29dof.onnx",
    "ppo": "ppo_g1_29dof.onnx",
}


def load_policy(
    repo_id: str = HolosomaLocomotionConfig.repo_id,
    policy_type: str = HolosomaLocomotionConfig.policy_type,
) -> tuple[ort.InferenceSession, np.ndarray, np.ndarray]:
    """Load Holosoma locomotion policy and extract KP/KD from metadata.

    Args:
        repo_id: Hugging Face Hub repo ID
        policy_type: Either "fastsac" (default) or "ppo"

    Returns:
        (policy, kp, kd) tuple
    """
    if policy_type not in POLICY_FILES:
        raise ValueError(f"Unknown policy type: {policy_type}. Choose from: {list(POLICY_FILES.keys())}")

    policy, constants = load_onnx_policy(repo_id, POLICY_FILES[policy_type], metadata_keys=("kp", "kd"))
    return policy, constants["kp"], constants["kd"]


class HolosomaLocomotionController(StatefulController):
    """Holosoma lower-body locomotion controller for Unitree G1."""

    control_dt = CONTROL_DT
    state_joint_names = G1_POLICY_JOINTS
    target_joint_names = G1_LOCOMOTION_JOINTS
    optional_target_joint_names = G1_OPTIONAL_WAIST_JOINTS
    # Joystick velocities and buttons; the arms stay the caller's.
    action_features = dict.fromkeys(REMOTE_KEYS, float)
    allow_passthrough = True

    def __init__(self, config: HolosomaLocomotionConfig | None = None) -> None:
        config = config if config is not None else HolosomaLocomotionConfig()
        self.command_timeout_s = config.command_timeout_s
        self.feedback_timeout_s = config.feedback_timeout_s
        # Load policy and gains
        self.policy, self.kp, self.kd = load_policy(config.repo_id, config.policy_type)

        self.default_angles = DEFAULT_ANGLES
        self.cmd: np.ndarray = np.zeros(3, dtype=np.float32)

        # Robot state
        self.obs: np.ndarray = np.zeros(100, dtype=np.float32)
        self.last_action: np.ndarray = np.zeros(29, dtype=np.float32)

        # Gait phase
        self.phase = np.array([[0.0, np.pi]], dtype=np.float32)
        self.phase_dt = 2 * np.pi / ((1.0 / CONTROL_DT) * GAIT_PERIOD)
        self.is_standing = True

        # `scale * x + offset` in. The policy acts on all 29 joints; the leg and waist targets (0-14)
        # come back as `ACTION_SCALE * a + default`.
        self.preprocessor, self.postprocessor = make_controller_processors(
            observation_affine={
                "observation.joint_pos": (DOF_POS_SCALE, -DEFAULT_ANGLES * DOF_POS_SCALE),
                "observation.joint_vel": (np.full(29, DOF_VEL_SCALE), 0.0),
                "observation.ang_vel": (np.full(3, ANG_VEL_SCALE), 0.0),
            },
            action_affine=(ACTION_SCALE, DEFAULT_ANGLES[:15]),
            action_order=range(15),
        )

        logger.info("HolosomaLocomotionController initialized")

    def reset(self) -> None:
        """Reset internal state for a new episode."""
        self.cmd[:] = 0.0
        self.obs[:] = 0.0
        self.last_action[:] = 0.0
        self.phase = np.array([[0.0, np.pi]], dtype=np.float32)
        self.is_standing = True

    def prepare_step(self, action: RobotAction, state: LowLevelState) -> PreparedStep:
        """Compute one step of the locomotion controller.

        Args:
            action: Action dict containing remote.lx/ly/rx/ry
            state: Decoded robot state with joint positions/velocities and IMU

        Returns:
            Targets for the lower body joints (0-14), and the gait and action update they imply
        """
        lx, ly, rx, _ry = (action.get(k, 0.0) for k in REMOTE_AXES)
        ly = ly if abs(ly) > 0.1 else 0.0
        lx = lx if abs(lx) > 0.1 else 0.0
        rx = rx if abs(rx) > 0.1 else 0.0
        ly = np.clip(ly, -0.3, 0.3)
        lx = np.clip(lx, -0.3, 0.3)
        cmd = np.array([ly, -lx, -rx], dtype=np.float32)

        qj, dqj = state.q.copy(), state.dq.copy()

        # Hide arm positions from policy (show DEFAULT_ANGLES instead)
        # This prevents policy from reacting to teleop arm movements
        arms = slice(len(G1_LOCOMOTION_JOINTS), None)
        qj[arms] = DEFAULT_ANGLES[arms]
        dqj[arms] = 0.0

        obs = self.preprocessor(
            {
                "observation.joint_pos": qj,
                "observation.joint_vel": dqj,
                "observation.ang_vel": state.ang_vel,
            }
        )

        # Next gait phase
        is_standing = bool(np.linalg.norm(cmd[:2]) < 0.01 and abs(cmd[2]) < 0.01)
        if is_standing:
            phase = np.full_like(self.phase, np.pi)
        elif self.is_standing:
            phase = np.array([[0.0, np.pi]], dtype=np.float32)
        else:
            phase = np.fmod(self.phase + self.phase_dt + np.pi, 2 * np.pi) - np.pi

        sin_ph = np.sin(phase[0])
        cos_ph = np.cos(phase[0])

        # Build observations
        policy_obs = np.empty_like(self.obs)
        policy_obs[0:29] = self.last_action
        policy_obs[29:32] = obs["observation.ang_vel"].numpy()
        policy_obs[32] = cmd[2]
        policy_obs[33:35] = cmd[:2]
        policy_obs[35:37] = cos_ph
        policy_obs[37:66] = obs["observation.joint_pos"].numpy()
        policy_obs[66:95] = obs["observation.joint_vel"].numpy()
        policy_obs[95:98] = state.gravity
        policy_obs[98:100] = sin_ph

        # Run policy inference
        ort_in: dict[str, np.ndarray] = {
            self.policy.get_inputs()[0].name: policy_obs.reshape(1, -1).astype(np.float32)
        }
        raw_action = self.policy.run(None, ort_in)[0].squeeze()
        policy_action = np.clip(raw_action, -100.0, 100.0)

        # Transform action back to target joint positions (first 15 joints only)
        target = self.postprocessor(torch.as_tensor(policy_action)).numpy()

        def accept() -> None:
            self.cmd[:] = cmd
            self.phase = phase
            self.is_standing = is_standing
            self.obs[:] = policy_obs
            self.last_action = policy_action

        targets = dict(zip(self.target_joint_names, map(float, target), strict=True))
        return PreparedStep(targets, accept)
