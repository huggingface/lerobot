# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

import abc
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args, get_type_hints

import draccus
from draccus.choice_types import ChoiceType

if TYPE_CHECKING:
    from lerobot.envs import EnvConfig


def _embeds_robot(config_class: type) -> bool:
    return any(
        isinstance(arg, type) and issubclass(arg, RobotConfig)
        for hint in get_type_hints(config_class).values()
        for arg in (hint, *get_args(hint))
    )


# A dataclass, so that draccus parses `SimulatedEnvConfig | None` as a choice or nothing.
@dataclass
class _SimulatedEnvChoices(ChoiceType):
    """The `--robot.env.type` choices: every `EnvConfig` except those that embed a robot config.

    Those (`gym_manipulator`) would make draccus expand robot and env choices into each other forever. This is a
    separate `ChoiceType` because draccus doesn't treat an `EnvConfig` subclass as its own set of choices.
    `EnvConfig` is imported when draccus parses, since the env configs import this module.
    """

    @classmethod
    def get_known_choices(cls) -> dict[str, Any]:
        from lerobot.envs import EnvConfig

        return {name: c for name, c in EnvConfig.get_known_choices().items() if not _embeds_robot(c)}

    @classmethod
    def get_choice_class(cls, name: str) -> Any:
        return cls.get_known_choices()[name]

    @classmethod
    def get_choice_name(cls, subcls: type) -> str:
        from lerobot.envs import EnvConfig

        return EnvConfig.get_choice_name(subcls)

    @classmethod
    def default_choice_name(cls) -> str | None:
        return None

    # An env config is one of these choices, so that draccus dumps it with its `type`.
    @classmethod
    def __subclasshook__(cls, subclass: type) -> bool:
        return subclass in cls.get_known_choices().values()


# Type checkers see an EnvConfig; draccus parses the filtered choices.
if TYPE_CHECKING:
    type SimulatedEnvConfig = EnvConfig
else:
    SimulatedEnvConfig = _SimulatedEnvChoices


@dataclass(kw_only=True)
class RobotConfig(draccus.ChoiceRegistry, abc.ABC):
    # Allows to distinguish between different robots of the same type
    id: str | None = None
    # Directory to store calibration file
    calibration_dir: Path | None = None
    # Runs the robot in this sim env instead of on hardware, e.g. --robot.env.type=envhub. The env must declare
    # this robot's type and speak its bus.
    env: SimulatedEnvConfig | None = None

    def __post_init__(self):
        if hasattr(self, "cameras") and self.cameras:
            for _, config in self.cameras.items():
                for attr in ["width", "height", "fps"]:
                    if getattr(config, attr) is None:
                        raise ValueError(
                            f"Specifying '{attr}' is required for the camera to be used in a robot"
                        )

    @property
    def type(self) -> str:
        return self.get_choice_name(self.__class__)


def hardware_address() -> Any:
    """A robot's address on its hardware, such as its port: needed to connect to the hardware, not in simulation.

    Declare it as `port: str | None = hardware_address()`. `make_robot_from_config` refuses to build the real robot
    while it is unset. A simulated robot (`--robot.env.*`) runs without it, since its env takes the place of the
    hardware.
    """
    return field(default=None, metadata={"hardware_address": True})
