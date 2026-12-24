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

import re
import subprocess
import sys
from unittest.mock import MagicMock, Mock, PropertyMock, patch

import draccus
import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")
pytest.importorskip("deepdiff", reason="deepdiff is required (install lerobot[hardware])")

from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.datasets import LeRobotDataset
from lerobot.processor import make_default_processors, make_default_teleop_action_processor
from lerobot.processor.keyboard_base_processor import KeyboardToBaseActionProcessorStep
from lerobot.robots import Robot, make_robot_from_config
from lerobot.robots.lekiwi import LeKiwiClient
from lerobot.scripts.lerobot_calibrate import CalibrateConfig, calibrate
from lerobot.scripts.lerobot_record import RecordConfig, record, record_loop
from lerobot.scripts.lerobot_replay import DatasetReplayConfig, ReplayConfig, replay
from lerobot.scripts.lerobot_teleoperate import TeleoperateConfig, teleoperate
from lerobot.teleoperators import Teleoperator, make_teleoperator_from_config
from lerobot.teleoperators.composite import CompositeTeleoperator, CompositeTeleoperatorConfig
from lerobot.teleoperators.keyboard import KeyboardTeleop, KeyboardTeleopConfig
from lerobot.teleoperators.so_leader import SO100Leader
from lerobot.utils.feature_utils import hw_to_dataset_features
from tests.fixtures.constants import DUMMY_REPO_ID
from tests.mocks.mock_robot import MockRobotConfig
from tests.mocks.mock_teleop import MockTeleopConfig

pytestmark = [pytest.mark.dataset, pytest.mark.hardware]


def _ticks(summary: str) -> int:
    """Sample size out of a cadence report — every other number is an average over it."""
    return int(re.search(r"(\d+) ticks", summary).group(1))


def _step_calls(summary: str, step: str) -> int:
    """How many ticks ran *step*, off the loop-body breakdown of a run summary."""
    return int(re.search(rf"\n\s+{step}\s+.*· (\d+) calls", summary).group(1))


def test_calibrate():
    robot_cfg = MockRobotConfig()
    cfg = CalibrateConfig(robot=robot_cfg)
    calibrate(cfg)


def test_teleoperate(cadence_log):
    robot_cfg = MockRobotConfig()
    teleop_cfg = MockTeleopConfig()
    cfg = TeleoperateConfig(
        robot=robot_cfg,
        teleop=teleop_cfg,
        fps=30,
        teleop_time_s=0.1,
    )
    teleoperate(cfg)

    # A teleop session has no episodes, so there is one cadence block for the whole run,
    # and the steps it names are the ones the loop wraps.
    (summary,) = cadence_log
    assert summary.startswith("Cadence summary — whole run · target 30 Hz (33.3 ms budget per tick):")
    for step in ("observe", "teleop", "send"):
        assert step in summary, step


def test_record_with_a_base_teleop_alone_holds_the_other_actions(tmp_path):
    # The base teleop commands motor_1; with no arm teleop, motor_2 and motor_3 hold their first reading.
    dataset_cfg = DatasetRecordConfig(
        repo_id=DUMMY_REPO_ID,
        single_task="Dummy task",
        root=tmp_path / "record_base",
        num_episodes=1,
        episode_time_s=0.2,
        reset_time_s=0,
        push_to_hub=False,
    )
    cfg = RecordConfig(
        robot=MockRobotConfig(),
        dataset=dataset_cfg,
        teleop=CompositeTeleoperatorConfig(
            base=MockTeleopConfig(n_motors=1, random_values=False, static_values=[12.0])
        ),
        play_sounds=False,
    )

    dataset = record(cfg)

    actions = dataset.hf_dataset["action"]
    assert len(actions) > 1
    first_observation = dataset.hf_dataset[0]["observation.state"]
    assert all(list(a[1:]) == list(first_observation[1:]) for a in actions)
    assert all(float(a[0]) == 12.0 for a in actions)


def test_record_and_resume(tmp_path):
    robot_cfg = MockRobotConfig()
    teleop_cfg = MockTeleopConfig()
    dataset_cfg = DatasetRecordConfig(
        repo_id=DUMMY_REPO_ID,
        single_task="Dummy task",
        root=tmp_path / "record",
        num_episodes=1,
        episode_time_s=0.1,
        reset_time_s=0,
        push_to_hub=False,
    )
    cfg = RecordConfig(
        robot=robot_cfg,
        dataset=dataset_cfg,
        teleop=teleop_cfg,
        play_sounds=False,
    )

    dataset = record(cfg)

    assert dataset.fps == 30
    assert dataset.meta.total_episodes == dataset.num_episodes == 1
    assert dataset.meta.total_frames == dataset.num_frames == 3
    assert dataset.meta.total_tasks == 1

    cfg.resume = True
    # Mock the revision to prevent Hub calls during resume
    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(tmp_path / "record")
        dataset = record(cfg)

    assert dataset.meta.total_episodes == dataset.num_episodes == 2
    assert dataset.meta.total_frames == dataset.num_frames == 6
    assert dataset.meta.total_tasks == 1


def test_record_and_replay(tmp_path, cadence_log):
    robot_cfg = MockRobotConfig()
    teleop_cfg = MockTeleopConfig()
    record_dataset_cfg = DatasetRecordConfig(
        repo_id=DUMMY_REPO_ID,
        single_task="Dummy task",
        root=tmp_path / "record_and_replay",
        num_episodes=1,
        episode_time_s=0.1,
        push_to_hub=False,
    )
    record_cfg = RecordConfig(
        robot=robot_cfg,
        dataset=record_dataset_cfg,
        teleop=teleop_cfg,
        play_sounds=False,
    )
    replay_dataset_cfg = DatasetReplayConfig(
        repo_id=DUMMY_REPO_ID,
        episode=0,
        root=tmp_path / "record_and_replay",
    )
    replay_cfg = ReplayConfig(
        robot=robot_cfg,
        dataset=replay_dataset_cfg,
        play_sounds=False,
    )

    record(record_cfg)

    # Mock the revision to prevent Hub calls during replay
    with (
        patch("lerobot.datasets.dataset_metadata.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.dataset_metadata.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(tmp_path / "record_and_replay")
        replay(replay_cfg)

    # Replay has to hit the dataset's frame rate or the trajectory plays back at the
    # wrong speed, so it reports its cadence like every other loop.  Its block is the
    # last one and names its own steps.
    assert cadence_log[-1].startswith("Cadence summary — whole run · target 30 Hz")
    assert "read_frame" in cadence_log[-1]


def test_record_reports_a_cadence_summary_per_episode_and_for_the_run(tmp_path, cadence_log):
    robot_cfg = MockRobotConfig()
    teleop_cfg = MockTeleopConfig()
    dataset_cfg = DatasetRecordConfig(
        repo_id=DUMMY_REPO_ID,
        single_task="Dummy task",
        root=tmp_path / "cadence",
        num_episodes=2,
        episode_time_s=0.1,
        reset_time_s=0.1,
        push_to_hub=False,
    )
    cfg = RecordConfig(
        robot=robot_cfg,
        dataset=dataset_cfg,
        teleop=teleop_cfg,
        play_sounds=False,
    )

    record(cfg)

    assert len(cadence_log) == 3
    per_episode, run = cadence_log[:2], cadence_log[2]
    assert [m.split(":")[0] for m in per_episode] == ["Cadence (episode 0)", "Cadence (episode 1)"]
    assert run.startswith("Cadence summary — whole run, 2 episodes")
    # Windows partition the session, so the episodes account for every tick of the run...
    assert _ticks(run) == sum(_ticks(m) for m in per_episode)
    # ...and every one of those ticks wrote a frame.  The reset phase paces at the same
    # fps but records nothing, so it runs on its own timer rather than diluting the
    # numbers that answer "did I record at `fps`?".
    assert _step_calls(run, "record") == _step_calls(run, "observe") == _ticks(run)


def test_record_forwards_compressed_images_setting_to_reset_phase(tmp_path):
    robot_cfg = MockRobotConfig()
    teleop_cfg = MockTeleopConfig()
    dataset_cfg = DatasetRecordConfig(
        repo_id=DUMMY_REPO_ID,
        single_task="Dummy task",
        root=tmp_path / "compressed_images",
        num_episodes=2,
        episode_time_s=0.1,
        reset_time_s=0.1,
        push_to_hub=False,
    )
    cfg = RecordConfig(
        robot=robot_cfg,
        dataset=dataset_cfg,
        teleop=teleop_cfg,
        display_compressed_images=True,
        play_sounds=False,
    )

    with patch("lerobot.scripts.lerobot_record.record_loop", wraps=record_loop) as mock_record_loop:
        record(cfg)

    # Recording episode 0, resetting, then recording episode 1 should all use the same
    # image representation so visualization backends do not receive mixed message types.
    assert [
        call.kwargs.get("display_compressed_images", False) for call in mock_record_loop.call_args_list
    ] == [True, True, True]


def test_record_loop_without_a_teleoperator_paces_and_terminates():
    # Regression: the no-teleop branch used to `continue` past both the pacing sleep and
    # the `timestamp` update, so a reset phase with no teleop device spun as fast as the
    # CPU allowed and never reached `control_time_s` at all.
    robot = make_robot_from_config(MockRobotConfig())
    robot.connect()
    teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()
    calls = 0
    real_get_observation = robot.get_observation

    def counted_get_observation():
        nonlocal calls
        calls += 1
        assert calls <= 20, "loop is spinning: 20 iterations of a 0.1 s phase at 30 Hz"
        return real_get_observation()

    robot.get_observation = counted_get_observation

    try:
        record_loop(
            robot=robot,
            events={"exit_early": False, "stop_recording": False, "rerecord_episode": False},
            fps=30,
            teleop_action_processor=teleop_action_processor,
            robot_action_processor=robot_action_processor,
            robot_observation_processor=robot_observation_processor,
            teleop=None,
            control_time_s=0.1,
        )
    finally:
        robot.disconnect()

    # 0.1 s at 30 Hz is 3 ticks; the upper bound is what proves the phase was paced.
    assert 1 <= calls <= 6


def test_lekiwi_keyboard_cli_drives_the_base_and_holds_the_arm() -> None:
    cfg = draccus.parse(
        TeleoperateConfig,
        args=[
            "--robot.type=lekiwi_client",
            "--robot.remote_ip=unused",
            "--teleop.type=composite",
            "--teleop.base.type=keyboard",
            "--fps=200",
            "--teleop_time_s=0.02",
        ],
    )
    robot = MagicMock(spec=LeKiwiClient)
    robot.config = cfg.robot
    robot.name = "lekiwi_client"
    obs = {"arm_shoulder.pos": 10.0, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
    robot.action_features = dict.fromkeys(obs, float)
    robot.get_observation.return_value = obs

    def connect_keyboard(self, calibrate=True):
        self.listener = MagicMock()
        self.event_queue.put(("w", True))

    with (
        patch("lerobot.scripts.lerobot_teleoperate.make_robot_from_config", return_value=robot),
        patch("lerobot.teleoperators.keyboard.teleop_keyboard.require_package"),
        patch.object(KeyboardTeleop, "is_connected", property(lambda self: self.listener is not None)),
        patch.object(KeyboardTeleop, "connect", connect_keyboard),
    ):
        teleoperate(cfg)

    expected = {"x.vel": 0.1, "y.vel": 0.0, "theta.vel": 0.0, "arm_shoulder.pos": 10.0}
    assert robot.send_action.call_count > 0
    assert all(call.args[0] == expected for call in robot.send_action.call_args_list)


def test_keyboard_pipeline_speed_survives_recording_and_reset_phases():
    robot = MagicMock(spec=LeKiwiClient)
    robot.arm_action_prefix = "arm_"
    obs = {"arm_shoulder.pos": 10.0, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
    robot.action_features = dict.fromkeys(obs, float)
    robot.get_observation.return_value = obs
    arm = MagicMock(spec=SO100Leader)
    arm.get_action.return_value = {"shoulder.pos": 10.0}
    dataset = MagicMock()
    dataset.fps = 200
    dataset.features = {
        **hw_to_dataset_features(robot.action_features, "action"),
        **hw_to_dataset_features(robot.action_features, "observation"),
    }
    processors = make_default_processors()
    events = {"exit_early": False}

    def send_action(action):
        events["exit_early"] = True
        return action

    robot.send_action.side_effect = send_action
    with (
        patch("lerobot.teleoperators.keyboard.teleop_keyboard.require_package"),
        patch.object(KeyboardTeleop, "is_connected", new_callable=PropertyMock, return_value=True),
    ):
        keyboard = KeyboardTeleop(KeyboardTeleopConfig())
        keyboard.event_queue.put(("w", True))
        teleop = CompositeTeleoperator(
            [(keyboard, ""), (arm, robot.arm_action_prefix)], mapping=KeyboardToBaseActionProcessorStep()
        )
        teleop_processor = make_default_teleop_action_processor(teleop, robot, processors[0])
        for phase, speed_key_pressed in enumerate((True, False, True, True)):
            keyboard.event_queue.put(("+", speed_key_pressed))
            record_loop(
                robot=robot,
                events=events,
                fps=200,
                teleop_action_processor=teleop_processor,
                robot_action_processor=processors[1],
                robot_observation_processor=processors[2],
                dataset=dataset if phase % 2 == 0 else None,
                teleop=teleop,
                control_time_s=1.0,
                single_task="Move to the table",
            )
    assert [call.args[0]["x.vel"] for call in robot.send_action.call_args_list] == [0.2, 0.2, 0.3, 0.3]
    assert dataset.add_frame.call_count == 2


@pytest.mark.parametrize("command", ["teleoperate", "record", "rollout"])
@pytest.mark.parametrize("base_input", ["keyboard", "gamepad"])
def test_lekiwi_cli_registration_in_a_fresh_process(command, base_input):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            f"lerobot.scripts.lerobot_{command}",
            "--robot.type=lekiwi_client",
            "--teleop.type=composite",
            f"--teleop.base.type={base_input}",
            f"--teleop.mapping.type={base_input}",
            "--help",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--robot.remote_ip" in result.stdout
    mapping_option = "layout" if base_input == "keyboard" else "linear_speed"
    assert f"--teleop.mapping.{mapping_option}" in result.stdout
    assert "--teleop.base.calibration_dir" in result.stdout


@pytest.mark.parametrize("record_sent_action,expected", [(False, 90.0), (True, 30.0)])
def test_record_loop_can_record_clamped_robot_actions(record_sent_action: bool, expected: float) -> None:
    robot = Mock(spec=Robot, record_sent_action=record_sent_action)
    robot.name = "mock_robot"
    robot.get_observation.return_value = {}
    teleop = Mock(spec=Teleoperator)
    teleop.get_action.return_value = {"theta.vel": 90.0}
    events = {"exit_early": False}
    dataset = Mock(
        fps=30,
        features={"action": {"dtype": "float32", "shape": (1,), "names": ["theta.vel"]}},
    )

    def send_clamped(action: dict[str, float]) -> dict[str, float]:
        events["exit_early"] = True  # Record exactly one frame.
        return {"theta.vel": min(action["theta.vel"], 30.0)}

    robot.send_action.side_effect = send_clamped
    teleop_processor, action_processor, observation_processor = make_default_processors()
    record_loop(
        robot=robot,
        events=events,
        fps=30,
        teleop=teleop,
        dataset=dataset,
        teleop_action_processor=teleop_processor,
        robot_action_processor=action_processor,
        robot_observation_processor=observation_processor,
        control_time_s=1.0,
    )
    dataset.add_frame.assert_called_once()
    assert dataset.add_frame.call_args.args[0]["action"].tolist() == [expected]


def test_record_disconnects_devices_when_finalize_raises(tmp_path):
    robot_cfg = MockRobotConfig()
    teleop_cfg = MockTeleopConfig()
    robot = make_robot_from_config(robot_cfg)
    teleop = make_teleoperator_from_config(teleop_cfg)
    listener = Mock()
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}

    cfg = RecordConfig(
        robot=robot_cfg,
        teleop=teleop_cfg,
        dataset=DatasetRecordConfig(
            repo_id=DUMMY_REPO_ID,
            single_task="Dummy task",
            root=tmp_path / "record_finalize_err",
            num_episodes=1,
            episode_time_s=0.1,
            reset_time_s=0,
            push_to_hub=True,
        ),
        play_sounds=False,
    )

    with (
        patch("lerobot.scripts.lerobot_record.make_robot_from_config", return_value=robot),
        patch("lerobot.scripts.lerobot_record.make_teleoperator_from_config", return_value=teleop),
        patch("lerobot.scripts.lerobot_record.init_keyboard_listener", return_value=(listener, events)),
        patch.object(LeRobotDataset, "finalize", side_effect=RuntimeError("disk full")),
        patch.object(LeRobotDataset, "push_to_hub") as mock_push,
    ):
        with pytest.raises(RuntimeError, match="disk full"):
            record(cfg)

    assert not robot.is_connected
    assert not teleop.is_connected
    listener.stop.assert_called_once()
    mock_push.assert_not_called()


def test_record_finalizes_empty_dataset_when_connect_fails(tmp_path):
    robot_cfg = MockRobotConfig()
    teleop_cfg = MockTeleopConfig()
    robot = make_robot_from_config(robot_cfg)
    teleop = make_teleoperator_from_config(teleop_cfg)

    created: list[LeRobotDataset] = []
    orig_create = LeRobotDataset.create

    def _capture_create(*args, **kwargs):
        ds = orig_create(*args, **kwargs)
        created.append(ds)
        return ds

    cfg = RecordConfig(
        robot=robot_cfg,
        teleop=teleop_cfg,
        dataset=DatasetRecordConfig(
            repo_id=DUMMY_REPO_ID,
            single_task="Dummy task",
            root=tmp_path / "record_empty_err",
            num_episodes=1,
            episode_time_s=0.1,
            reset_time_s=0,
            push_to_hub=False,
        ),
        play_sounds=False,
    )

    with (
        patch("lerobot.scripts.lerobot_record.make_robot_from_config", return_value=robot),
        patch("lerobot.scripts.lerobot_record.make_teleoperator_from_config", return_value=teleop),
        patch.object(robot, "connect", side_effect=RuntimeError("connect failed")),
        patch.object(LeRobotDataset, "create", side_effect=_capture_create),
    ):
        with pytest.raises(RuntimeError, match="connect failed"):
            record(cfg)

    assert len(created) == 1
    assert len(created[0]) == 0
    assert created[0]._is_finalized
    assert not robot.is_connected
    assert not teleop.is_connected


def test_record_continues_cleanup_when_robot_disconnect_raises(tmp_path, monkeypatch):
    from lerobot.scripts import lerobot_record as recording

    robot_cfg = MockRobotConfig()
    teleop_cfg = MockTeleopConfig()
    robot = make_robot_from_config(robot_cfg)
    teleop = make_teleoperator_from_config(teleop_cfg)
    listener = Mock()
    disconnect = Mock(side_effect=RuntimeError("disconnect failed"))
    shutdown = Mock()
    push = Mock()

    monkeypatch.setattr(robot, "disconnect", disconnect)
    monkeypatch.setattr(recording, "make_robot_from_config", lambda _: robot)
    monkeypatch.setattr(recording, "make_teleoperator_from_config", lambda *args, **kwargs: teleop)
    monkeypatch.setattr(recording, "init_visualization", Mock())
    monkeypatch.setattr(recording, "shutdown_visualization", shutdown)
    monkeypatch.setattr(LeRobotDataset, "push_to_hub", push)
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
    monkeypatch.setattr(recording, "init_keyboard_listener", lambda **kwargs: (listener, events))

    cfg = RecordConfig(
        robot=robot_cfg,
        teleop=teleop_cfg,
        dataset=DatasetRecordConfig(
            repo_id=DUMMY_REPO_ID,
            single_task="Dummy task",
            root=tmp_path / "disconnect_error",
            num_episodes=1,
            episode_time_s=0.1,
            reset_time_s=0,
            push_to_hub=True,
        ),
        play_sounds=False,
        display_data=True,
    )

    with pytest.raises(RuntimeError, match="disconnect failed"):
        record(cfg)

    disconnect.assert_called_once()
    assert not teleop.is_connected
    listener.stop.assert_called_once()
    shutdown.assert_called_once_with(cfg.display_mode)
    push.assert_not_called()
