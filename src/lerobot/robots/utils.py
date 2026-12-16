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

import logging
import math
from dataclasses import fields, is_dataclass
from pprint import pformat
from typing import cast

from lerobot.utils.import_utils import make_device_from_device_class

from .config import RobotConfig
from .robot import Robot

logger = logging.getLogger(__name__)


def make_robot_from_config(config: RobotConfig) -> Robot:
    # A sim robot: an env alone, or a robot class run in an env (--robot.type=so101_follower --robot.env.*).
    if config.type == "sim" or config.env is not None:
        from .sim_robot import SimRobot

        return SimRobot(config)
    missing = _missing_hardware_addresses(config)
    if missing:
        flags = " and ".join(f"--robot.{name}" for name in missing)
        raise ValueError(
            f"Set {flags} to connect to the hardware. Only a simulated robot (--robot.env.*) runs without."
        )
    return _make_robot(config)


def _missing_hardware_addresses(config: object, path: str = "") -> list[str]:
    """The unset `hardware_address()` fields of `config` and of the configs it holds (a bimanual robot's arms)."""
    missing = []
    for item in fields(config):  # type: ignore[arg-type]
        value = getattr(config, item.name)
        if item.metadata.get("hardware_address") and value is None:
            missing.append(f"{path}{item.name}")
        elif is_dataclass(value) and not isinstance(value, type):
            missing += _missing_hardware_addresses(value, f"{path}{item.name}.")
    return missing


def _make_robot(config: RobotConfig) -> Robot:
    """The robot class of `config`, on hardware or, with its transports then swapped, in a sim env."""
    # TODO(Steven): Consider just using the make_device_from_device_class for all types
    if config.type == "koch_follower":
        from .koch_follower import KochFollower

        return KochFollower(config)
    elif config.type == "omx_follower":
        from .omx_follower import OmxFollower

        return OmxFollower(config)
    elif config.type == "so100_follower":
        from .so_follower import SO100Follower

        return SO100Follower(config)
    elif config.type == "so101_follower":
        from .so_follower import SO101Follower

        return SO101Follower(config)
    elif config.type == "lekiwi":
        from .lekiwi import LeKiwi

        return LeKiwi(config)
    elif config.type == "hope_jr_hand":
        from .hope_jr import HopeJrHand

        return HopeJrHand(config)
    elif config.type == "hope_jr_arm":
        from .hope_jr import HopeJrArm

        return HopeJrArm(config)
    elif config.type == "bi_so_follower":
        from .bi_so_follower import BiSOFollower

        return BiSOFollower(config)
    elif config.type == "openarm_follower":
        from .openarm_follower import OpenArmFollower

        return OpenArmFollower(config)
    elif config.type == "bi_openarm_follower":
        from .bi_openarm_follower import BiOpenArmFollower

        return BiOpenArmFollower(config)
    elif config.type == "bi_yam_follower":
        from .bi_yam_follower import BiYamFollower

        return BiYamFollower(config)
    elif config.type == "yam_follower":
        from .yam_follower import YamFollower

        return YamFollower(config)
    elif config.type == "metal_follower":
        from .metal_follower import MetalFollower

        return MetalFollower(config)
    elif config.type == "bi_metal_follower":
        from .bi_metal_follower import BiMetalFollower

        return BiMetalFollower(config)
    elif config.type == "rebot_b601_follower":
        from .rebot_b601_follower import RebotB601Follower

        return RebotB601Follower(config)
    elif config.type == "bi_rebot_b601_follower":
        from .bi_rebot_b601_follower import BiRebotB601Follower

        return BiRebotB601Follower(config)
    elif config.type == "mock_robot":
        from tests.mocks.mock_robot import MockRobot

        return MockRobot(config)
    else:
        try:
            return cast(Robot, make_device_from_device_class(config))
        except Exception as e:
            raise ValueError(f"Error creating robot with config {config}: {e}") from e


# A sim robot is imported where it is used, as in make_robot_from_config: it pulls the env configs.
def check_control_rate(robot: Robot, fps: float, flag: str | None = None, multiplier: int = 1) -> None:
    """Raise unless `fps * multiplier` commands per second match a sim robot's control rate.

    A robot whose own control loop steps its env runs at the env's rate whatever the commands' rate, as on hardware.
    """
    from .sim_robot import SimRobot

    if not isinstance(robot, SimRobot) or not robot.steps_on_action:
        return
    sent, rate = fps * multiplier, robot.descriptor.fps
    if not math.isclose(sent, rate):
        hint = f": pass {flag}={rate / multiplier:g}" if flag else ""
        raise ValueError(
            f"The control loop sends {sent:g} commands per second but the simulator control rate is {rate:g} Hz"
            f"{hint}"
        )


def start_episode(robot: Robot) -> None:
    """Start a new episode. A sim robot resets its environment; a real robot's scene is reset by hand."""
    from .sim_robot import SimRobot

    if isinstance(robot, SimRobot):
        robot.start_episode()


def episode_ended(robot: Robot) -> bool:
    """Return whether a sim robot's episode just ended; always False for a real robot."""
    from .sim_robot import SimRobot

    return isinstance(robot, SimRobot) and robot.episode_ended


# TODO(pepijn): Move to pipeline step to make sure we don't have to do this in the robot code and send action to robot is clean for use in dataset
def ensure_safe_goal_position(
    goal_present_pos: dict[str, tuple[float, float]], max_relative_target: float | dict[str, float]
) -> dict[str, float]:
    """Caps relative action target magnitude for safety."""

    if isinstance(max_relative_target, float):
        diff_cap = dict.fromkeys(goal_present_pos, max_relative_target)
    elif isinstance(max_relative_target, dict):
        if not set(goal_present_pos) == set(max_relative_target):
            raise ValueError("max_relative_target keys must match those of goal_present_pos.")
        diff_cap = max_relative_target
    else:
        raise TypeError(max_relative_target)

    warnings_dict = {}
    safe_goal_positions = {}
    for key, (goal_pos, present_pos) in goal_present_pos.items():
        diff = goal_pos - present_pos
        max_diff = diff_cap[key]
        safe_diff = min(diff, max_diff)
        safe_diff = max(safe_diff, -max_diff)
        safe_goal_pos = present_pos + safe_diff
        safe_goal_positions[key] = safe_goal_pos
        if abs(safe_goal_pos - goal_pos) > 1e-4:
            warnings_dict[key] = {
                "original goal_pos": goal_pos,
                "safe goal_pos": safe_goal_pos,
            }

    if warnings_dict:
        logger.warning(
            "Relative goal position magnitude had to be clamped to be safe.\n"
            f"{pformat(warnings_dict, indent=4)}"
        )

    return safe_goal_positions
