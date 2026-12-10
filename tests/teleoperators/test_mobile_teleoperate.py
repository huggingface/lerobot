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

"""CLI integration and cleanup for the shared mobile teleoperators."""

from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import draccus
import pytest

from lerobot.robots import RobotConfig, asimov, microduck, sourccey  # noqa: F401
from lerobot.teleoperators import TeleoperatorConfig, gamepad  # noqa: F401
from lerobot.teleoperators.keyboard import KeyboardBaseTeleopConfig


@dataclass
class Config:
    robot: RobotConfig
    teleop: TeleoperatorConfig


@pytest.mark.parametrize("robot", ["asimov", "microduck", "sourccey_client"])
@pytest.mark.parametrize("teleop", ["keyboard_base", "gamepad_base"])
def test_all_six_cli_combinations(robot, teleop):
    args = [f"--robot.type={robot}", f"--teleop.type={teleop}"]
    if robot == "asimov":
        args.append("--robot.host=localhost")
    elif robot == "sourccey_client":
        args.append("--robot.remote_ip=localhost")
    config = draccus.parse(Config, args=args)
    assert config.robot.type == robot
    assert config.teleop.type == teleop


def test_whole_body_joint_flags_parse():
    config = draccus.parse(
        Config,
        args=[
            "--robot.type=sourccey_client",
            "--robot.remote_ip=localhost",
            "--robot.whole_body=true",
            "--teleop.type=gamepad_base",
            "--teleop.joint_jog.names=[left_gripper.pos,z.pos]",
            "--teleop.joint_jog.limits={left_gripper.pos: [0,100], z.pos: [-100,100]}",
        ],
    )
    assert config.robot.whole_body
    assert config.teleop.joint_jog.names == ("left_gripper.pos", "z.pos")


@pytest.mark.parametrize("failure", ["robot_connect", "input_read", "input_disconnect"])
def test_teleoperate_cleans_up_robot_on_failures(failure):
    pytest.importorskip("av")
    from lerobot.scripts import lerobot_teleoperate as script

    teleop = MagicMock()
    robot = MagicMock()
    teleop.is_connected = robot.is_connected = True
    if failure == "robot_connect":
        robot.connect.side_effect = RuntimeError("test connect failure")
    elif failure == "input_read":
        teleop.get_action.side_effect = RuntimeError("test input failure")
    else:
        teleop.disconnect.side_effect = RuntimeError("test disconnect failure")
    config = script.TeleoperateConfig(
        robot=microduck.MicroDuckConfig(), teleop=KeyboardBaseTeleopConfig(), teleop_time_s=0
    )
    order = []
    robot.disconnect.side_effect = lambda: order.append("robot")

    def loop(**kwargs):
        teleop.get_action(observation=robot.get_observation())

    with (
        patch.object(script, "make_teleoperator_from_config", return_value=teleop),
        patch.object(script, "make_robot_from_config", return_value=robot),
        patch.object(script, "teleop_loop", side_effect=loop),
        pytest.raises(RuntimeError, match="test"),
    ):
        script.teleoperate.__wrapped__(config)
    robot.disconnect.assert_called_once()
    teleop.disconnect.assert_called_once()
    assert order == ["robot"]


def test_loop_provides_observation_before_input():
    pytest.importorskip("av")
    from lerobot.processor import make_default_processors
    from lerobot.scripts.lerobot_teleoperate import teleop_loop

    teleop, robot = MagicMock(), MagicMock()
    robot.action_features = {"x.vel": float}
    robot.get_observation.return_value = {"arm.pos": 12.0}

    def action(observation):
        assert observation == {"arm.pos": 12.0}
        return {"x.vel": 0.1}

    teleop.get_action.side_effect = action
    processors = make_default_processors()
    teleop_loop(teleop, robot, 30, *processors, duration=0)
    robot.send_action.assert_called_once_with({"x.vel": 0.1})
