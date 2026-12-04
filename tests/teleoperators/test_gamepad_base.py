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

import math
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import draccus
import pytest

from lerobot.configs import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.processor import (
    RobotProcessorPipeline,
    make_default_teleop_action_processor,
)
from lerobot.processor.converters import robot_action_observation_to_transition, transition_to_robot_action
from lerobot.processor.gamepad_base_processor import GamepadToBaseActionProcessorStep
from lerobot.processor.keyboard_base_processor import KeyboardToBaseActionProcessorStep
from lerobot.teleoperators import TeleoperatorConfig, make_teleoperator_from_config
from lerobot.teleoperators.composite import CompositeTeleoperator, CompositeTeleoperatorConfig
from lerobot.teleoperators.gamepad import GamepadTeleop, GamepadTeleopConfig
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from tests.mocks.mock_teleop import MockTeleopConfig


@pytest.mark.parametrize(
    "axes,expected",
    [
        ((0.5, -0.25, -0.5), (0.1, -0.05, -30.0)),
        ((1.0, 1.0, 2.0), (0.2 / math.sqrt(2), 0.2 / math.sqrt(2), 60.0)),
        ((float("nan"), 1.0, 1.0), (0.0, 0.0, 0.0)),
    ],
)
def test_mapping_bounds_motion_and_preserves_arm_commands(axes, expected):
    mapping = GamepadToBaseActionProcessorStep(linear_speed=0.2, angular_speed=60.0)
    action = dict(zip(("delta_x", "delta_y", "delta_z"), axes, strict=True))
    action["arm_joint.pos"] = 12.0
    assert mapping.action(action) == pytest.approx(
        dict(zip(("x.vel", "y.vel", "theta.vel", "arm_joint.pos"), (*expected, 12.0), strict=True))
    )


@pytest.mark.parametrize("kwargs", [{"linear_speed": -0.1}, {"angular_speed": float("inf")}])
def test_invalid_speed_is_rejected(kwargs):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        GamepadToBaseActionProcessorStep(**kwargs)


def test_gamepad_and_leader_commands_are_combined_and_sticks_return_to_neutral(tmp_path):
    backend = MagicMock(running=True)
    backend.get_deltas.side_effect = [(1.0, 0.0, -0.5), (0.0, 0.0, 0.0)]
    teleop = make_teleoperator_from_config(
        CompositeTeleoperatorConfig(
            base=GamepadTeleopConfig(use_gripper=False, calibration_dir=tmp_path),
            arm=MockTeleopConfig(
                n_motors=1, random_values=False, static_values=[12.0], calibration_dir=tmp_path
            ),
            mapping=GamepadToBaseActionProcessorStep(linear_speed=0.2),
        ),
        arm_action_prefix="arm_",
    )
    teleop.devices[1][0].motors = ["joint"]
    robot = SimpleNamespace(arm_action_prefix="arm_", action_features={"arm_joint.pos": float})
    pipeline = make_default_teleop_action_processor(teleop, robot)
    with patch(
        "lerobot.teleoperators.gamepad.gamepad_utils.GamepadController", return_value=backend
    ) as controller:
        try:
            teleop.connect()
            controller.assert_called_once_with(right_stick_axis="x")
            assert set(teleop.action_features) == {"delta_x", "delta_y", "delta_z", "arm_joint.pos"}
            assert pipeline((teleop.get_action(), {"arm_joint.pos": 8.0})) == {
                "x.vel": 0.2,
                "y.vel": 0.0,
                "theta.vel": -20.0,
                "arm_joint.pos": 12.0,
            }
            assert pipeline((teleop.get_action(), {"arm_joint.pos": 5.0})) == {
                "x.vel": 0.0,
                "y.vel": 0.0,
                "theta.vel": 0.0,
                "arm_joint.pos": 12.0,
            }
        finally:
            teleop.disconnect()
    backend.stop.assert_called_once()


@pytest.mark.parametrize("start_raises", [False, True])
def test_failed_connection_releases_backend(tmp_path, start_raises):
    base = GamepadTeleop(GamepadTeleopConfig(calibration_dir=tmp_path))
    backend = MagicMock(running=False)
    if start_raises:
        backend.start.side_effect = OSError("Cannot open gamepad")
    with (
        patch("lerobot.teleoperators.gamepad.gamepad_utils.GamepadController", return_value=backend),
        pytest.raises(OSError if start_raises else DeviceNotConnectedError),
    ):
        base.connect()
    assert not base.is_connected
    backend.stop.assert_called_once()


def test_repeated_connect_preserves_the_active_gamepad(tmp_path):
    base = GamepadTeleop(GamepadTeleopConfig(calibration_dir=tmp_path))
    backend = MagicMock(running=True)
    with patch("lerobot.teleoperators.gamepad.gamepad_utils.GamepadController", return_value=backend):
        try:
            base.connect()
            with pytest.raises(DeviceAlreadyConnectedError):
                base.connect()
            assert base.gamepad is backend
            backend.start.assert_called_once()
            backend.stop.assert_not_called()
        finally:
            base.disconnect()
    backend.stop.assert_called_once()


def test_gamepad_rejects_incompatible_base_configuration(tmp_path):
    config = CompositeTeleoperatorConfig(base=GamepadTeleopConfig(calibration_dir=tmp_path))
    base = GamepadTeleop(config.base)
    assert base.action_features["gripper"] is int
    with pytest.raises(ValueError, match="use_gripper=false"):
        make_teleoperator_from_config(config)
    config.base.use_gripper = False
    config.mapping = KeyboardToBaseActionProcessorStep()
    with pytest.raises(ValueError, match="must match"):
        make_teleoperator_from_config(config)


def test_saved_pipeline_replaces_delta_features_and_restores_speed_settings(tmp_path):
    base = GamepadTeleop(GamepadTeleopConfig(use_gripper=False, calibration_dir=tmp_path))
    teleop = CompositeTeleoperator(
        [(base, "")], mapping=GamepadToBaseActionProcessorStep(linear_speed=0.2, angular_speed=60.0)
    )
    pipeline = make_default_teleop_action_processor(
        teleop, SimpleNamespace(action_features={"joint.pos": float})
    )
    feature = PolicyFeature(type=FeatureType.ACTION, shape=(1,))
    features = pipeline.transform_features(
        {PipelineFeatureType.ACTION: dict.fromkeys(("joint.pos", "delta_x", "delta_y", "delta_z"), feature)}
    )
    assert list(features[PipelineFeatureType.ACTION]) == ["joint.pos", "x.vel", "y.vel", "theta.vel"]
    pipeline.save_pretrained(tmp_path, config_filename="processor.json")
    restored = RobotProcessorPipeline.from_pretrained(
        tmp_path,
        config_filename="processor.json",
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )
    sample = ({"delta_x": 0.5, "delta_y": 0.0, "delta_z": -0.5}, {"joint.pos": 8.0})
    expected = {"x.vel": 0.1, "y.vel": 0.0, "theta.vel": -30.0, "joint.pos": 8.0}
    assert restored(sample) == pipeline(sample) == expected


@pytest.mark.parametrize(
    "options,speed",
    [
        ([], 0.3),
        (["--teleop.mapping.type=gamepad", "--teleop.mapping.linear_speed=0.2"], 0.2),
    ],
)
def test_gamepad_mapping_cli_uses_defaults_or_explicit_settings(options, speed):
    @dataclass
    class Config:
        teleop: TeleoperatorConfig

    args = [
        "--teleop.type=composite",
        "--teleop.base.type=gamepad",
        "--teleop.base.use_gripper=false",
        *options,
    ]
    cfg = draccus.parse(Config, args=args)
    teleop = make_teleoperator_from_config(cfg.teleop)
    pipeline = make_default_teleop_action_processor(teleop, SimpleNamespace(action_features={}))
    action = {"delta_x": 1.0, "delta_y": 0.0, "delta_z": 0.0}
    assert pipeline((action, {})) == {"x.vel": speed, "y.vel": 0.0, "theta.vel": 0.0}


@pytest.mark.parametrize("composite", [False, True])
@pytest.mark.parametrize("axis", [None, "x", "y"])
def test_right_stick_defaults_and_explicit_overrides(tmp_path, composite, axis):
    config = GamepadTeleopConfig(use_gripper=False, right_stick_axis=axis, calibration_dir=tmp_path)
    teleop = make_teleoperator_from_config(CompositeTeleoperatorConfig(base=config) if composite else config)
    pad = teleop.devices[0][0] if composite else teleop
    assert pad.right_stick_axis == (axis or ("x" if composite else "y"))
    assert config.right_stick_axis == axis


def test_invalid_right_stick_axis_is_rejected():
    with pytest.raises(ValueError, match="right_stick_axis"):
        GamepadTeleopConfig(right_stick_axis="xy")
