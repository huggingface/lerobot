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


"""Mesh-free arm URDFs and their end-effector settings, for motion planning tests.

A five-joint arm shaped like the SO-101, and the six-joint YAM, whose action names differ from its URDF joints.
"""

from lerobot.model.motion_planning import EndEffectorConfig
from lerobot.robots.yam_follower.config_yam_follower import JOINT_LIMITS_DEG, JOINT_NAMES

ARM_FPS = 30
ARM_JOINTS = ["pan.pos", "lift.pos", "elbow.pos", "wrist.pos", "roll.pos"]
ARM_ACTIONS = [*ARM_JOINTS, "gripper.pos"]
ARM_MAX_VELOCITIES = dict.fromkeys(ARM_ACTIONS, 90.0)
# Leaning forward, the end effector about 25 cm out and pointing down at an angle.
ARM_START = {
    "pan.pos": 0.0,
    "lift.pos": 30.0,
    "elbow.pos": 60.0,
    "wrist.pos": 30.0,
    "roll.pos": 0.0,
    "gripper.pos": 50.0,
}

# YAM's actions are `joint_1.pos` to `joint_6.pos`, its URDF joints `joint1` to `joint6`. Units are degrees.
YAM_JOINTS = [f"{name}.pos" for name in JOINT_NAMES]
YAM_ACTIONS = [*YAM_JOINTS, "gripper.pos"]
YAM_LIMITS = {**dict(zip(YAM_JOINTS, JOINT_LIMITS_DEG, strict=True)), "gripper.pos": (0.0, 100.0)}
YAM_MAX_VELOCITIES = dict.fromkeys(YAM_ACTIONS, 60.0)
# Reaching forward, the end effector about 13 cm out and 29 cm up, pointing straight down.
YAM_START = {**dict(zip(YAM_JOINTS, [0.0, 60.0, 60.0, -90.0, 0.0, 0.0], strict=True)), "gripper.pos": 50.0}


def _link(name: str) -> str:
    return f'<link name="{name}"><inertial><mass value="0.1"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial></link>'


def _joint(
    name: str,
    parent: str,
    child: str,
    z: float,
    axis: str,
    xyz: str = "",
    rpy: str = "0 0 0",
    limit: str = "-3 3",
) -> str:
    lower, upper = limit.split()
    return (
        f'<joint name="{name}" type="revolute"><parent link="{parent}"/><child link="{child}"/>'
        f'<origin xyz="{xyz or f"0 0 {z}"}" rpy="{rpy}"/><axis xyz="{axis}"/>'
        f'<limit lower="{lower}" upper="{upper}" effort="1" velocity="1"/></joint>'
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
        "urdf_path": str(urdf_path),
        "target_frame_name": "tip",
        "joints": list(ARM_JOINTS),
        "gripper": "gripper.pos",
        "end_effector_bounds": {"min": [-0.4, -0.4, 0.0], "max": [0.4, 0.4, 0.5]},
        "max_linear_velocity": 0.1,
    }
    return EndEffectorConfig(**{**values, **overrides})


# YAM's kinematics, from `yam/v1/linear_4310.urdf` in the lerobot/robot-urdfs dataset, without the fingers.
YAM_URDF = (
    '<robot name="yam">'
    + "".join(_link(name) for name in ("base", "link1", "link2", "link3", "link4", "link5", "gripper"))
    + _joint(
        "joint1",
        "base",
        "link1",
        0,
        "-1 0 0",
        "0 0 0.068",
        "3.14159265358979 1.5707963267949 0",
        "-2.61799 3.14159",
    )
    + _joint(
        "joint2", "link1", "link2", 0, "0 1 0", "-0.0455 -0.0339 -0.02", "0 0 3.14159265358979", "0 3.66519"
    )
    + _joint("joint3", "link2", "link3", 0, "0 1 0", "0 -0.0688 0.264", "0 0 3.14159265358979", "0 3.14159")
    + _joint("joint4", "link3", "link4", 0, "0 1 0", "-0.0600003 -0.0688 -0.244999", limit="-1.69297 1.5708")
    + _joint(
        "joint5", "link4", "link5", 0, "1 0 0", "-0.0405003 0.0338995 -0.0739989", limit="-1.5708 1.5708"
    )
    + _joint(
        "joint6",
        "link5",
        "gripper",
        0,
        "0 0 1",
        "0.0404996 0 -0.0356",
        "3.14159265358979 0 1.5707963267949",
        "-2.0944 2.0944",
    )
    + "</robot>"
)


def yam_config(urdf_path, **overrides) -> EndEffectorConfig:
    values = {
        "urdf_path": str(urdf_path),
        "target_frame_name": "gripper",
        "joints": list(YAM_JOINTS),
        "urdf_joint_names": [name.replace("_", "") for name in JOINT_NAMES],
        "gripper": "gripper.pos",
        "end_effector_bounds": {"min": [0.05, -0.5, 0.05], "max": [0.6, 0.5, 0.7]},
        "max_linear_velocity": 0.1,
    }
    return EndEffectorConfig(**{**values, **overrides})
