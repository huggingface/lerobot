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

"""Unitree G1 robot controllers: locomotion (GR00T, Holosoma) and whole-body (SONIC)."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .gr00t_locomotion import GrootLocomotionController
    from .holosoma_locomotion import HolosomaLocomotionController
    from .sonic_whole_body import SonicWholeBodyController

__all__ = [
    "GrootLocomotionController",
    "HolosomaLocomotionController",
    "SonicWholeBodyController",
]

_MODULES = {
    "GrootLocomotionController": "gr00t_locomotion",
    "HolosomaLocomotionController": "holosoma_locomotion",
    "SonicWholeBodyController": "sonic_whole_body",
}


def __getattr__(name: str) -> Any:
    # Each controller is imported on first use, so selecting one never imports the others.
    if name in _MODULES:
        return getattr(importlib.import_module(f".{_MODULES[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
