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
    REMOTE_BUTTONS,
    REMOTE_KEYS,
)

from ..configs import GrootLocomotionConfig
from ..controller import LowLevelState, PreparedStep, StatefulController
from ..history import FrameHistory
from ..hub import load_onnx_policy
from ..processors import make_controller_processors

if TYPE_CHECKING:
    import onnxruntime as ort

logger = logging.getLogger(__name__)


GROOT_DEFAULT_ANGLES: np.ndarray = np.zeros(29, dtype=np.float32)
GROOT_DEFAULT_ANGLES[[0, 6]] = -0.1  # Hip pitch
GROOT_DEFAULT_ANGLES[[3, 9]] = 0.3  # Knee
GROOT_DEFAULT_ANGLES[[4, 10]] = -0.2  # Ankle pitch

# Control parameters
ACTION_SCALE = 0.25
CONTROL_DT = 0.02  # 50Hz
ANG_VEL_SCALE: float = 0.25
DOF_POS_SCALE: float = 1.0
DOF_VEL_SCALE: float = 0.05
CMD_SCALE: list[float] = [2.0, 2.0, 0.25]


def load_groot_policies(
    repo_id: str = GrootLocomotionConfig.repo_id,
) -> tuple[ort.InferenceSession, ort.InferenceSession]:
    """Load GR00T dual-policy system (Balance + Walk) from the hub.

    Args:
        repo_id: Hugging Face Hub repository ID containing the ONNX policies.
    """
    policy_balance, _ = load_onnx_policy(repo_id, "GR00T-WholeBodyControl-Balance.onnx")
    policy_walk, _ = load_onnx_policy(repo_id, "GR00T-WholeBodyControl-Walk.onnx")
    return policy_balance, policy_walk


class GrootLocomotionController(StatefulController):
    """GR00T lower-body locomotion controller for the Unitree G1."""

    control_dt = CONTROL_DT
    state_joint_names = G1_POLICY_JOINTS
    target_joint_names = G1_LOCOMOTION_JOINTS
    optional_target_joint_names = G1_OPTIONAL_WAIST_JOINTS
    # Joystick velocities and buttons; the arms stay the caller's.
    action_features = dict.fromkeys(REMOTE_KEYS, float)
    allow_passthrough = True

    def __init__(self, config: GrootLocomotionConfig | None = None) -> None:
        config = config if config is not None else GrootLocomotionConfig()
        self.command_timeout_s = config.command_timeout_s
        self.feedback_timeout_s = config.feedback_timeout_s
        # Load policies
        self.policy_balance, self.policy_walk = load_groot_policies(config.repo_id)

        self.default_angles = GROOT_DEFAULT_ANGLES
        self.cmd = np.array([0.0, 0.0, 0.0], dtype=np.float32)  # vx, vy, theta_dot

        # Robot state
        self.groot_action: np.ndarray = np.zeros(15, dtype=np.float32)
        self.groot_obs_single: np.ndarray = np.zeros(86, dtype=np.float32)
        # Input to GR00T is 6 frames (6*86D=516)
        self.groot_obs_history = FrameHistory(6, np.zeros(86, dtype=np.float32))
        self.groot_height_cmd = 0.74  # Default base height
        self.groot_orientation_cmd = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        # `scale * x + offset` in, and `ACTION_SCALE * a + default` for the 15 leg and waist joints out.
        self.preprocessor, self.postprocessor = make_controller_processors(
            observation_affine={
                "observation.joint_pos": (DOF_POS_SCALE, -GROOT_DEFAULT_ANGLES * DOF_POS_SCALE),
                "observation.joint_vel": (np.full(29, DOF_VEL_SCALE), 0.0),
                "observation.ang_vel": (np.full(3, ANG_VEL_SCALE), 0.0),
                "observation.command": (CMD_SCALE, 0.0),
            },
            action_affine=(ACTION_SCALE, GROOT_DEFAULT_ANGLES[:15]),
        )

        logger.info("GrootLocomotionController initialized")

    def reset(self) -> None:
        """Reset internal state for a new episode."""
        self.cmd[:] = 0.0
        self.groot_action[:] = 0.0
        self.groot_obs_single[:] = 0.0
        self.groot_height_cmd = 0.74
        self.groot_orientation_cmd[:] = 0.0
        self.groot_obs_history.reset()

    def prepare_step(self, action: RobotAction, state: LowLevelState) -> PreparedStep:
        """Compute one step of the locomotion controller.

        Args:
            action: Action dict containing remote.lx/ly/rx/ry and buttons
            state: Decoded robot state with joint positions/velocities and IMU

        Returns:
            Targets for the lower body joints (0-14), and the history update they imply
        """
        height_cmd = self.groot_height_cmd
        buttons = [int(action.get(k, 0)) for k in REMOTE_BUTTONS]
        if buttons[0]:  # R1 - raise waist
            height_cmd = np.clip(height_cmd + 0.001, 0.50, 1.00)
        if buttons[4]:  # R2 - lower waist
            height_cmd = np.clip(height_cmd - 0.001, 0.50, 1.00)

        lx, ly, rx, _ry = (action.get(k, 0.0) for k in REMOTE_AXES)
        # Forward/backward, left/right (negated), rotation rate (negated)
        cmd = np.array([ly, -lx, -rx], dtype=np.float32)

        obs = self.preprocessor(
            {
                "observation.joint_pos": state.q,
                "observation.joint_vel": state.dq,
                "observation.ang_vel": state.ang_vel,
                "observation.command": cmd,
            }
        )

        # Build single frame observation
        obs_single = np.empty_like(self.groot_obs_single)
        obs_single[:3] = obs["observation.command"].numpy()
        obs_single[3] = height_cmd
        obs_single[4:7] = self.groot_orientation_cmd
        obs_single[7:10] = obs["observation.ang_vel"].numpy()
        obs_single[10:13] = state.gravity
        obs_single[13:42] = obs["observation.joint_pos"].numpy()
        obs_single[42:71] = obs["observation.joint_vel"].numpy()
        obs_single[71:86] = self.groot_action  # 15D previous actions

        # Stack observations with this frame as the newest (6 frames × 86D = 516D)
        groot_obs_stacked = np.concatenate(self.groot_obs_history.preview(obs_single))

        cmd_magnitude = np.linalg.norm(cmd)
        selected_policy = (
            self.policy_balance if cmd_magnitude < 0.05 else self.policy_walk
        )  # Balance/standing policy for small commands, walking policy for movement commands

        # Run policy inference
        ort_inputs = {selected_policy.get_inputs()[0].name: np.expand_dims(groot_obs_stacked, axis=0)}
        ort_outs = selected_policy.run(None, ort_inputs)
        groot_action = ort_outs[0].squeeze()

        # Transform action back to target joint positions
        target_dof_pos_15 = self.postprocessor(torch.as_tensor(groot_action)).numpy()

        def accept() -> None:
            self.cmd[:] = cmd
            self.groot_height_cmd = height_cmd
            self.groot_obs_single[:] = obs_single
            self.groot_obs_history.push(obs_single)
            self.groot_action = groot_action

        targets = dict(zip(self.target_joint_names, map(float, target_dof_pos_15), strict=True))
        return PreparedStep(targets, accept)
