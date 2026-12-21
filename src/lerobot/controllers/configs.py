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

"""Controller configurations, selected on a robot config with ``--robot.controller.type=...``.

Like robots, cameras and teleoperators, controllers are a ``draccus.ChoiceRegistry``: third-party
packages register their own subclasses through ``register_third_party_plugins()``. This module
stays light — ``lerobot.robots.config`` imports it — so a config never pulls in a controller's
dependencies (onnxruntime, checkpoints); ``make_controller()`` does that when one is selected.
"""

import abc
from dataclasses import dataclass

import draccus


@dataclass
class ControllerConfig(draccus.ChoiceRegistry, abc.ABC):
    """Base configuration of the controllers a ``ControlledRobot`` runs."""

    # Seconds a command stays in force without being sent again, before the controller falls back
    # to its neutral command (zero velocity, SONIC's neutral token).
    command_timeout_s: float = 1.0
    # Seconds of missing robot feedback after which the session fails and the robot is stopped.
    feedback_timeout_s: float = 0.5

    @property
    def type(self) -> str:
        return self.get_choice_name(self.__class__)


@ControllerConfig.register_subclass("gr00t_locomotion")
@dataclass
class GrootLocomotionConfig(ControllerConfig):
    """GR00T dual-policy (Balance + Walk) lower-body locomotion for the Unitree G1."""

    repo_id: str = "nepyope/GR00T-WholeBodyControl_g1"


@ControllerConfig.register_subclass("holosoma_locomotion")
@dataclass
class HolosomaLocomotionConfig(ControllerConfig):
    """Holosoma lower-body locomotion for the Unitree G1."""

    repo_id: str = "nepyope/holosoma_locomotion"
    policy_type: str = "fastsac"  # or "ppo"


@ControllerConfig.register_subclass("sonic_whole_body")
@dataclass
class SonicWholeBodyConfig(ControllerConfig):
    """SONIC decoder whole-body control for the Unitree G1 (token-only)."""

    repo_id: str = "lerobot/sonic_decoder"
    policy_type: str = "default"  # or "low_latency"
