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

from .config import RobotConfig, hardware_address
from .robot import Robot
from .utils import check_control_rate, episode_ended, make_robot_from_config, start_episode

# NOTE: Robot implementations (SOFollower, etc.) and so_follower.robot_kinematic_processor are intentionally
# NOT re-exported here to avoid pulling device-specific dependencies and lerobot.processor.
# TODO: move robot_kinematic_processor to a robot-agnostic location.
# Import from submodules: ``from lerobot.robots.so_follower import SOFollower``

__all__ = [
    "Robot",
    "RobotConfig",
    "check_control_rate",
    "hardware_address",
    "episode_ended",
    "make_robot_from_config",
    "start_episode",
]
