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

"""Exercise live terminal commands without robot hardware."""

import io
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from lerobot.teleoperators.composite import CompositeTeleoperator
from lerobot.teleoperators.lightnav import LightNavTeleop, LightNavTeleopConfig
from lerobot.teleoperators.lightnav.interactive import LightNavInteractiveSession
from tests.mocks.mock_teleop import MockTeleop, MockTeleopConfig


@pytest.fixture
def interactive(tmp_path):
    navigation = LightNavTeleop(LightNavTeleopConfig(instruction="Go to the chair", calibration_dir=tmp_path))
    output = []
    session = LightNavInteractiveSession(navigation, output=output.append)
    with patch.object(session._listener, "start"):
        session.start()
    yield session, navigation, output
    session.close()


def submit(session, line):
    session._commands.put(line)
    session.process_commands()


def test_live_commands_start_paused_and_preserve_pause_when_setting_a_goal(interactive):
    session, navigation, output = interactive
    assert navigation.paused
    assert navigation.get_action_with_observation({}) == {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
    submit(session, '/subtask "Go to the door"')
    assert navigation.instruction == "Go to the door"
    assert navigation.paused
    with patch.object(LightNavTeleop, "is_connected", property(lambda self: True)):
        submit(session, "/start")
        assert not navigation.paused
        submit(session, "/subtask Go to the table")
        assert navigation.instruction == "Go to the table"
        assert not navigation.paused
        submit(session, "/reset")
        assert navigation.paused
        submit(session, "/start")
        assert not navigation.paused
    submit(session, "/stop")
    assert session.stopping and navigation.paused
    assert any("Replanning now" in line for line in output)


@pytest.mark.parametrize("line", ["hello", "/unknown", "/start now", "/subtask", '/subtask ""'])
def test_invalid_or_empty_input_does_not_start_navigation(interactive, line):
    session, navigation, output = interactive
    submit(session, line)
    assert navigation.paused
    assert navigation.instruction == "Go to the chair"
    assert output


def test_start_rejects_a_disconnected_server(interactive):
    session, navigation, output = interactive
    submit(session, "/start")
    assert navigation.paused
    assert "disconnected" in output[-1]


def test_eof_stops_and_ignores_later_commands(interactive):
    session, navigation, _ = interactive
    navigation.reset_episode()
    session._commands.put(None)
    session._commands.put("/start")
    session.process_commands()
    assert session.stopping and navigation.paused


def test_real_stdin_listener_handles_piped_commands_and_eof(tmp_path):
    navigation = LightNavTeleop(LightNavTeleopConfig(instruction="Initial goal", calibration_dir=tmp_path))
    session = LightNavInteractiveSession(
        navigation, stream=io.StringIO('/subtask "New goal"\n'), output=lambda s: None
    )
    session.start()
    try:
        session._listener._thread.join(timeout=2)
        session.process_commands()
        assert navigation.instruction == "New goal"
        assert session.stopping and navigation.paused
    finally:
        session.close()


def test_composed_leader_remains_active_while_navigation_is_paused(tmp_path):
    navigation = LightNavTeleop(LightNavTeleopConfig(instruction="Go to the chair", calibration_dir=tmp_path))
    leader = MockTeleop(
        MockTeleopConfig(n_motors=1, random_values=False, static_values=[12.0], calibration_dir=tmp_path)
    )
    mobile = CompositeTeleoperator([(navigation, ""), (leader, "arm_")])
    session = LightNavInteractiveSession(mobile, output=lambda s: None)
    leader.connect()
    try:
        navigation.pause()
        action = mobile.get_action_with_observation({})
        assert action == {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0, "arm_motor_1.pos": 12.0}
    finally:
        session.close()
        leader.disconnect()


def test_interactive_mode_rejects_non_navigation_devices(tmp_path):
    leader = MockTeleop(MockTeleopConfig(calibration_dir=tmp_path))
    with pytest.raises(ValueError, match="requires one LightNav"):
        LightNavInteractiveSession(leader)


@pytest.mark.hardware
@pytest.mark.dataset
def test_stop_sends_zero_base_action_before_exiting(interactive, capsys):
    pytest.importorskip("datasets")
    pytest.importorskip("deepdiff")
    from lerobot.processor import make_default_processors
    from lerobot.scripts.lerobot_teleoperate import teleop_loop

    session, navigation, _ = interactive
    observation = {"arm_shoulder.pos": 12.0}
    sent = []
    robot = SimpleNamespace(
        name="fake_mobile",
        action_features=dict.fromkeys(["x.vel", "y.vel", "theta.vel", "arm_shoulder.pos"], float),
        get_observation=lambda: observation,
        send_action=sent.append,
    )
    mobile = CompositeTeleoperator([(navigation, "")])
    processors = make_default_processors(mobile, robot)
    session._commands.put("/stop")
    teleop_loop(mobile, robot, 30, *processors, duration=1, interactive_session=session)
    assert sent == [{"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0, "arm_shoulder.pos": 12.0}]
    assert "Teleop loop time" not in capsys.readouterr().out
