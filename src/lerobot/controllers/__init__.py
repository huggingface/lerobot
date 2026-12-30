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

"""Whole-body and locomotion controllers, and the ``ControlledRobot`` that runs them.

One subpackage per robot. Controllers are imported by config type when selected, so importing this
package does not pull in a controller's dependencies (onnxruntime, checkpoints).
"""

from typing import TYPE_CHECKING, Any

from .configs import (
    ControllerConfig,
    GrootLocomotionConfig,
    HolosomaLocomotionConfig,
    SonicWholeBodyConfig,
    controller_config_from_legacy_name,
)
from .controller import Controller, LowLevelState, PreparedStep, StatefulController, require_controlled
from .factory import make_controller

if TYPE_CHECKING:
    from .controlled_robot import ControlledRobot, LowLevelControl

__all__ = [
    "ControlledRobot",
    "Controller",
    "ControllerConfig",
    "GrootLocomotionConfig",
    "HolosomaLocomotionConfig",
    "LowLevelControl",
    "LowLevelState",
    "PreparedStep",
    "SonicWholeBodyConfig",
    "StatefulController",
    "controller_config_from_legacy_name",
    "make_controller",
    "require_controlled",
]


def __getattr__(name: str) -> Any:
    # ControlledRobot imports lerobot.robots, whose configs import this package: resolving it
    # lazily keeps the configs importable while lerobot.robots.config is still being defined.
    if name in ("ControlledRobot", "LowLevelControl"):
        from . import controlled_robot

        return getattr(controlled_robot, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
