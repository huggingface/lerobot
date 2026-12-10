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

"""Simulators for LeRobot envs, run locally or by an env server.

A `SimConfig` names an integration (`lerobot.sim.integrations.<type>`) and its options.
`LocalVectorEnv` runs it, and `lerobot.env_server` serves it. Simulator packages are imported only
when used.
"""

from .config import SimConfig, SimSettings
from .local_vector_env import LocalVectorEnv, describe_suite
from .types import EnvDescriptor, StepResult
from .viewer import SimViewer

# NOTE: The simulator integrations (lerobot.sim.integrations.<type>) are intentionally NOT re-exported here,
# so each simulator package is imported only when used.
# Import from the subpackage: ``from lerobot.sim.integrations import envhub``

__all__ = [
    "EnvDescriptor",
    "LocalVectorEnv",
    "SimConfig",
    "SimSettings",
    "SimViewer",
    "StepResult",
    "describe_suite",
]
