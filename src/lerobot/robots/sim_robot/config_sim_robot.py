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

from dataclasses import dataclass

from ..config import RobotConfig, SimulatedEnvConfig


@RobotConfig.register_subclass("sim")
@dataclass
class SimRobotConfig(RobotConfig):
    """A sim env driven as a robot. It needs no calibration."""

    # The env, e.g. --robot.env.type=libero. Its `task` picks the suite. With
    # --robot.env.server.endpoint set, the env runs on lerobot-env-server instead of in this process.
    env: SimulatedEnvConfig
    # ID of the task within the suite; by default the suite's first task.
    task_id: int | None = None
