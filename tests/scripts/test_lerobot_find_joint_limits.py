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

import draccus
import pytest

import lerobot.scripts.lerobot_find_joint_limits as limits_module


class DevicesOpenedError(Exception):
    pass


@pytest.fixture
def run(monkeypatch):
    """Run the command for a robot and its leader up to the point where it opens the devices."""

    def open_devices(_):
        raise DevicesOpenedError

    monkeypatch.setattr(limits_module, "make_teleoperator_from_config", open_devices)
    monkeypatch.setattr(limits_module, "make_robot_from_config", open_devices)

    def _run(robot: str, *args: str) -> None:
        cfg = draccus.parse(
            limits_module.FindJointLimitsConfig,
            args=[
                f"--robot.type={robot}_follower",
                "--robot.port=/dev/follower",
                f"--teleop.type={robot}_leader",
                "--teleop.port=/dev/leader",
                "--urdf_path=robot.urdf",
                *args,
            ],
        )
        limits_module.find_joint_and_ee_bounds.__wrapped__(cfg)

    return _run


@pytest.mark.parametrize("robot, args", [("koch", []), ("omx", []), ("so100", ["--robot.use_degrees=false"])])
def test_joints_not_in_degrees_are_refused(run, robot, args):
    """Forward kinematics would read the -100 to 100 values as degrees and print wrong bounds."""
    with pytest.raises(ValueError, match="--robot.use_degrees=true"):
        run(robot, *args)


@pytest.mark.parametrize(
    "robot, args",
    [
        ("koch", ["--robot.use_degrees=true"]),
        ("omx", ["--robot.use_degrees=true"]),
        ("so100", []),
        ("openarm", []),  # always in degrees, without a `use_degrees` option
    ],
)
def test_joints_in_degrees_are_accepted(run, robot, args):
    with pytest.raises(DevicesOpenedError):
        run(robot, *args)
