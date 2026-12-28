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

from dataclasses import dataclass
from typing import Literal

from ..config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("gamepad")
@dataclass
class GamepadTeleopConfig(TeleoperatorConfig):
    use_gripper: bool = True
    # Use hidapi instead of pygame for controllers that pygame cannot detect reliably.
    hidapi_fallback: bool = False
    # Physical right-stick axis supplying delta_z: "x" is horizontal, "y" is vertical.
    # None defaults to "y" for standalone end-effector Z motion, or "x" for composite base yaw.
    # The left stick always supplies delta_x/delta_y; this setting does not select robot axes.
    right_stick_axis: Literal["x", "y"] | None = None

    def __post_init__(self) -> None:
        if self.right_stick_axis not in (None, "x", "y"):
            raise ValueError("right_stick_axis must be 'x', 'y', or None.")
