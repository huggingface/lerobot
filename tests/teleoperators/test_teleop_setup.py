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

from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

import draccus
import pytest

from lerobot.processor import make_default_processors, make_default_teleop_action_processor
from lerobot.processor.keyboard_base_processor import KeyboardToBaseActionProcessorStep
from lerobot.teleoperators import make_teleoperator_from_config
from lerobot.teleoperators.composite import CompositeTeleoperator, CompositeTeleoperatorConfig
from lerobot.teleoperators.keyboard import KeyboardTeleop, KeyboardTeleopConfig
from lerobot.utils.bimanual import BimanualMixin
from lerobot.utils.errors import DeviceAlreadyConnectedError
from tests.mocks.mock_teleop import MockTeleop, MockTeleopConfig


@pytest.fixture
def keyboard(tmp_path):
    with (
        patch("lerobot.teleoperators.keyboard.teleop_keyboard.require_package"),
        patch.object(KeyboardTeleop, "is_connected", new_callable=PropertyMock, return_value=True),
    ):
        yield KeyboardTeleop(KeyboardTeleopConfig(calibration_dir=tmp_path))


@pytest.fixture
def arm(tmp_path):
    arm = MockTeleop(
        MockTeleopConfig(n_motors=1, random_values=False, static_values=[12.0], calibration_dir=tmp_path)
    )
    arm.motors = ["shoulder"]
    arm.connect()
    yield arm
    if arm.is_connected:
        arm.disconnect()


def test_three_devices_are_combined_without_assuming_base_order(keyboard, arm):
    right_arm = MagicMock(
        spec=MockTeleop,
        action_features={"shoulder.pos": float},
        feedback_features={"shoulder.pos": float},
    )
    right_arm.get_action.return_value = {"shoulder.pos": 20.0}
    robot = SimpleNamespace(action_features={"left_shoulder.pos": float, "right_shoulder.pos": float})
    devices = [(arm, "left_"), (keyboard, ""), (right_arm, "right_")]
    teleop = CompositeTeleoperator(devices, mapping=KeyboardToBaseActionProcessorStep())
    pipeline = make_default_teleop_action_processor(teleop, robot)
    assert teleop.devices == devices
    keyboard.event_queue.put(("w", True))
    assert pipeline((teleop.get_action(), {})) == {
        "left_shoulder.pos": 12.0,
        "right_shoulder.pos": 20.0,
        "x.vel": 0.1,
        "y.vel": 0.0,
        "theta.vel": 0.0,
    }
    with patch.object(arm, "send_feedback") as send_feedback:
        teleop.send_feedback({"left_shoulder.pos": 5.0, "right_shoulder.pos": 6.0})
    send_feedback.assert_called_once_with({"shoulder.pos": 5.0})
    right_arm.send_feedback.assert_called_once_with({"shoulder.pos": 6.0})


def test_overlapping_device_keys_are_rejected(keyboard, arm):
    teleop = CompositeTeleoperator([(keyboard, ""), (arm, "")])
    keyboard.event_queue.put(("shoulder.pos", True))
    with pytest.raises(ValueError, match="overlapping keys"):
        teleop.get_action()


def test_escaped_keyboard_stops_the_base_and_the_arm_is_still_cleaned_up(keyboard, arm):
    robot = SimpleNamespace(action_features={})
    teleop = CompositeTeleoperator([(keyboard, ""), (arm, "")], mapping=KeyboardToBaseActionProcessorStep())
    pipeline = make_default_teleop_action_processor(teleop, robot)
    keyboard.event_queue.put(("w", True))
    assert pipeline((teleop.get_action(), {}))["x.vel"] == 0.1
    with patch.object(KeyboardTeleop, "is_connected", new_callable=PropertyMock, return_value=False):
        assert pipeline((teleop.get_action(), {}))["x.vel"] == 0.0
        assert teleop.is_connected
        teleop.disconnect()
    assert not arm.is_connected


def test_setup_copies_mapping_state_and_keeps_custom_pipeline_hooks(keyboard):
    robot = SimpleNamespace(action_features={})
    mapping = KeyboardToBaseActionProcessorStep()
    teleop = CompositeTeleoperator([(keyboard, "")], mapping=mapping)
    first = make_default_teleop_action_processor(teleop, robot)
    assert first(({"w": None, "+": None}, {}))["x.vel"] == 0.2
    custom = make_default_processors()[0]
    hook = MagicMock()
    custom.after_step_hooks.append(hook)
    second = make_default_teleop_action_processor(teleop, robot, custom)
    assert second(({"w": None}, {}))["x.vel"] == 0.1
    assert hook.call_count == len(second.steps)
    assert len(custom.steps) == len(make_default_processors()[0].steps)


def test_composite_config_round_trip_keeps_child_types_and_mapping():
    config = draccus.decode(
        CompositeTeleoperatorConfig,
        {
            "base": {"type": "keyboard"},
            "arm": {"type": "mock_teleop", "n_motors": 2},
            "mapping": {"type": "keyboard", "layout": "azerty"},
        },
    )
    restored = draccus.decode(CompositeTeleoperatorConfig, draccus.encode(config))
    assert isinstance(restored.base, KeyboardTeleopConfig)
    assert isinstance(restored.arm, MockTeleopConfig)
    assert restored.arm.n_motors == 2
    assert restored.mapping.layout == "azerty"
    with patch("lerobot.teleoperators.keyboard.teleop_keyboard.require_package"):
        teleop = make_teleoperator_from_config(restored, arm_action_prefix="arm_")
    assert teleop.devices[1][1] == "arm_"
    assert teleop.mapping.layout == "azerty"
    with pytest.raises(draccus.utils.DecodingError):
        draccus.decode(CompositeTeleoperatorConfig, {"base": {"type": "composite"}})


@pytest.fixture
def bimanual_setup(tmp_path):
    class BimanualTeleop(BimanualMixin, MockTeleop):
        pass

    config = MockTeleopConfig(calibration_dir=tmp_path)
    base = MockTeleop(config)
    pair = BimanualTeleop(config)
    pair.left_arm = MockTeleop(config)
    pair.right_arm = MockTeleop(config)
    return base, pair, CompositeTeleoperator([(base, ""), (pair, "")])


def test_repeated_connect_preserves_existing_connections(bimanual_setup):
    base, pair, teleop = bimanual_setup
    teleop.connect()
    try:
        with pytest.raises(DeviceAlreadyConnectedError):
            teleop.connect()
        assert base.is_connected
        assert pair.left_arm.is_connected
        assert pair.right_arm.is_connected
    finally:
        teleop.disconnect()


@pytest.mark.parametrize(
    "opens_right,error_type", [(False, OSError), (True, OSError), (True, KeyboardInterrupt)]
)
def test_failed_bimanual_connection_closes_arms_and_base(
    bimanual_setup, monkeypatch, opens_right, error_type
):
    base, pair, teleop = bimanual_setup
    error = error_type("right arm setup failed")

    def fail_connect(calibrate=True):
        pair.right_arm._is_connected = opens_right
        raise error

    monkeypatch.setattr(pair.right_arm, "connect", fail_connect)
    with pytest.raises(error_type) as caught:
        teleop.connect()
    assert caught.value is error
    assert not base.is_connected
    assert not pair.left_arm.is_connected
    assert not pair.right_arm.is_connected
    teleop.disconnect()


def test_bimanual_disconnect_failure_still_closes_other_devices(bimanual_setup):
    base, pair, teleop = bimanual_setup
    teleop.connect()
    with (
        patch.object(pair.left_arm, "disconnect", side_effect=OSError("left arm close failed")),
        pytest.raises(OSError, match="left arm close failed"),
    ):
        teleop.disconnect()
    assert not base.is_connected
    assert not pair.right_arm.is_connected
    assert pair.left_arm.is_connected and not pair.is_connected
    pair.disconnect()
    assert not pair.left_arm.is_connected
