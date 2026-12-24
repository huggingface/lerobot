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

import importlib
from typing import cast

from lerobot.utils.import_utils import make_device_from_device_class

from .configs import ControllerConfig
from .controller import Controller

# The class implementing each built-in controller config type, with the module defining it. A module
# is imported only when its controller is selected, so building a config (or a robot without a
# controller) does not pull in a controller's dependencies.
_CONTROLLERS: dict[str, tuple[str, str]] = {
    "gr00t_locomotion": ("lerobot.controllers.unitree_g1.gr00t_locomotion", "GrootLocomotionController"),
    "holosoma_locomotion": (
        "lerobot.controllers.unitree_g1.holosoma_locomotion",
        "HolosomaLocomotionController",
    ),
    "sonic_whole_body": ("lerobot.controllers.unitree_g1.sonic_whole_body", "SonicWholeBodyController"),
}


def make_controller(config: ControllerConfig) -> Controller:
    """Instantiate the controller `config` describes, e.g. `make_controller(SonicWholeBodyConfig())`.

    Third-party controller configs registered through plugins resolve to the class named next to
    them, the way robots and teleoperators do.
    """
    entry = _CONTROLLERS.get(config.type)
    if entry is None:
        return cast(Controller, make_device_from_device_class(config))
    module_path, class_name = entry
    controller_cls = getattr(importlib.import_module(module_path), class_name)
    return cast(Controller, controller_cls(config))
