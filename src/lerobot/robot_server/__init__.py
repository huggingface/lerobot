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

"""Serve a robot to an agent: the server alone holds the hardware, enforces limits and records attempts.

``lerobot-robot-server`` is the server (``lerobot.robot_server.server``). ``RobotClient`` is the client an agent
drives the robot with; it needs only the ``remote`` extra, not torch.
"""

from .client import RobotClient
from .protocol import (
    DEFAULT_ENDPOINT,
    CheckResult,
    EpisodeResult,
    EpisodeStart,
    MoveOutcome,
    MoveResult,
    MoveStatus,
    Observation,
    PolicyResult,
    RobotDescriptor,
    RunOutcome,
    StopResult,
    Verdict,
)

__all__ = [
    "DEFAULT_ENDPOINT",
    "CheckResult",
    "EpisodeResult",
    "EpisodeStart",
    "MoveOutcome",
    "MoveResult",
    "MoveStatus",
    "Observation",
    "PolicyResult",
    "RobotClient",
    "RobotDescriptor",
    "RunOutcome",
    "StopResult",
    "Verdict",
]
