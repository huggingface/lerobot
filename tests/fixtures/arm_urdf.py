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


"""A five-joint arm URDF without meshes, and its move_to settings, for tests of the robot server's kinematics."""

from lerobot.robot_server.kinematics import EndEffectorConfig

ARM_FPS = 30
ARM_JOINTS = ["pan.pos", "lift.pos", "elbow.pos", "wrist.pos"]
ARM_ACTIONS = [*ARM_JOINTS, "roll.pos", "gripper.pos"]
ARM_SPEEDS = dict.fromkeys(ARM_ACTIONS, 90.0)
# Leaning forward, the gripper about 25 cm out and pointing down at an angle.
ARM_START = {
    "pan.pos": 0.0,
    "lift.pos": 30.0,
    "elbow.pos": 60.0,
    "wrist.pos": 30.0,
    "roll.pos": 0.0,
    "gripper.pos": 50.0,
}


def _link(name: str) -> str:
    return f'<link name="{name}"><inertial><mass value="0.1"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial></link>'


def _joint(name: str, parent: str, child: str, z: float, axis: str) -> str:
    return (
        f'<joint name="{name}" type="revolute"><parent link="{parent}"/><child link="{child}"/>'
        f'<origin xyz="0 0 {z}"/><axis xyz="{axis}"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>'
    )


# A five-joint arm without meshes: pan about z, lift, elbow and wrist about y, then a roll about the approach axis.
ARM_URDF = (
    '<robot name="arm">'
    + "".join(_link(n) for n in ("base", "shoulder", "upper", "lower", "wrist", "hand", "tip"))
    + _joint("pan", "base", "shoulder", 0.05, "0 0 1")
    + _joint("lift", "shoulder", "upper", 0.03, "0 1 0")
    + _joint("elbow", "upper", "lower", 0.12, "0 1 0")
    + _joint("wrist", "lower", "wrist", 0.12, "0 1 0")
    + _joint("roll", "wrist", "hand", 0.05, "0 0 1")
    + '<joint name="tip_fixed" type="fixed"><parent link="hand"/><child link="tip"/><origin xyz="0 0 0.05"/></joint>'
    + "</robot>"
)


def arm_config(urdf_path, **overrides) -> EndEffectorConfig:
    values = {
        "urdf": str(urdf_path),
        "frame": "tip",
        "joints": list(ARM_JOINTS),
        "roll_joint": "roll.pos",
        "gripper": "gripper.pos",
        "workspace_min_m": [-0.4, -0.4, 0.0],
        "workspace_max_m": [0.4, 0.4, 0.5],
        "max_linear_speed": 0.1,
    }
    return EndEffectorConfig(**{**values, **overrides})
