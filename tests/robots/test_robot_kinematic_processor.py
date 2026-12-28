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

from unittest.mock import MagicMock

import numpy as np
import pytest

from lerobot.configs import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.processor import TransitionKey
from lerobot.processor.converters import create_transition
from lerobot.robots.so_follower.robot_kinematic_processor import (
    AddIKSolutionStep,
    EEReferenceAndDelta,
    ForwardKinematicsJointsToEEAction,
    ForwardKinematicsJointsToEEObservation,
    GripperVelocityToJoint,
    InverseKinematicsEEToJoints,
)

MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
EE_KEYS = {f"ee.{k}" for k in ["x", "y", "z", "wx", "wy", "wz", "gripper_pos"]}


def _joint_bucket(feature_type: FeatureType) -> dict[str, PolicyFeature]:
    return {f"{n}.pos": PolicyFeature(type=feature_type, shape=(1,)) for n in MOTOR_NAMES}


@pytest.mark.parametrize(
    ("step_cls", "bucket", "feature_type"),
    [
        (ForwardKinematicsJointsToEEAction, PipelineFeatureType.ACTION, FeatureType.ACTION),
        (ForwardKinematicsJointsToEEObservation, PipelineFeatureType.OBSERVATION, FeatureType.STATE),
    ],
)
def test_fk_feature_schema(step_cls, bucket, feature_type):
    features = {PipelineFeatureType.ACTION: {}, PipelineFeatureType.OBSERVATION: {}}
    features[bucket] = _joint_bucket(feature_type)
    out = step_cls(kinematics=None, motor_names=MOTOR_NAMES).transform_features(features)[bucket]
    assert set(out) == EE_KEYS
    assert {feature.type for feature in out.values()} == {feature_type}


EE_ACTION = dict.fromkeys(EE_KEYS, 0.0)


@pytest.mark.parametrize(
    ("step", "action"),
    [
        (
            EEReferenceAndDelta(kinematics=None, end_effector_step_sizes={}, motor_names=MOTOR_NAMES),
            dict(EE_ACTION),
        ),
        (InverseKinematicsEEToJoints(kinematics=None, motor_names=MOTOR_NAMES), dict(EE_ACTION)),
        (GripperVelocityToJoint(), {**EE_ACTION, "ee.gripper_vel": 0.0}),
    ],
    ids=[
        "ee_reference_and_delta",
        "inverse_kinematics_ee_to_joints",
        "gripper_velocity_to_joint",
    ],
)
def test_missing_observation_raises_value_error(step, action):
    """A transition without an observation must surface the documented ValueError.

    `RobotProcessorPipeline.process_action` builds its transition with
    `create_transition(action=...)`, which sets `TransitionKey.OBSERVATION` to None.
    These steps used to call `.copy()` on that before the None check, so the guard
    below them was unreachable and an AttributeError escaped instead.
    """
    transition = create_transition(action=action)

    with pytest.raises(ValueError, match="Joints observation"):
        step(transition)


def _joints(gripper_pos: float) -> dict[str, float]:
    return {f"{n}.pos": (gripper_pos if n == "gripper" else float(i)) for i, n in enumerate(MOTOR_NAMES)}


def test_fk_action_and_observation_steps_in_sequence():
    """The two FK steps replace `ForwardKinematicsJointsToEE`, which converted both fields of one transition."""
    transform = np.eye(4)
    transform[:3, 3] = (0.1, 0.2, 0.3)
    kinematics = MagicMock()
    kinematics.forward_kinematics.return_value = transform
    steps = [
        ForwardKinematicsJointsToEEAction(kinematics=kinematics, motor_names=MOTOR_NAMES),
        ForwardKinematicsJointsToEEObservation(kinematics=kinematics, motor_names=MOTOR_NAMES),
    ]

    transition = create_transition(action=_joints(gripper_pos=13.0), observation=_joints(gripper_pos=42.0))
    for step in steps:
        transition = step(transition)

    for key, gripper_pos in ((TransitionKey.ACTION, 13.0), (TransitionKey.OBSERVATION, 42.0)):
        ee = transition[key]
        assert set(ee) == EE_KEYS
        assert (ee["ee.x"], ee["ee.y"], ee["ee.z"], ee["ee.gripper_pos"]) == (0.1, 0.2, 0.3, gripper_pos)


def test_add_ik_solution_records_the_ik_step_solution():
    q_target = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    kinematics = MagicMock()
    kinematics.inverse_kinematics.return_value = q_target
    ik_step = InverseKinematicsEEToJoints(kinematics=kinematics, motor_names=MOTOR_NAMES)
    add_step = AddIKSolutionStep(ik_step=ik_step)

    # Before any IK solve there is nothing to record.
    untouched = add_step(create_transition(complementary_data={"foo": "bar"}))
    assert untouched[TransitionKey.COMPLEMENTARY_DATA] == {"foo": "bar"}

    transition = create_transition(
        action={**EE_ACTION, "ee.gripper_pos": 55.0},
        observation=_joints(gripper_pos=7.0),
        complementary_data={},
    )
    result = add_step(ik_step(transition))

    action = result[TransitionKey.ACTION]
    assert action == {
        f"{n}.pos": (55.0 if n == "gripper" else q_target[i]) for i, n in enumerate(MOTOR_NAMES)
    }
    ik_solution = result[TransitionKey.COMPLEMENTARY_DATA]["IK_solution"]
    np.testing.assert_array_equal(ik_solution, q_target)
    assert ik_solution is not ik_step.q_curr
