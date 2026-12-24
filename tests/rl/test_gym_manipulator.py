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

from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import gymnasium as gym
import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")
pytest.importorskip("av", reason="av is required (install lerobot[dataset])")

from lerobot.datasets import LeRobotDataset
from lerobot.envs.configs import GripperConfig, HILSerlProcessorConfig, HILSerlRobotEnvConfig
from lerobot.rl import gym_manipulator
from lerobot.teleoperators.gamepad import GamepadTeleop
from lerobot.teleoperators.utils import TeleopEvents
from lerobot.utils.constants import ACTION, OBS_STATE

pytestmark = pytest.mark.dataset


@pytest.mark.parametrize(
    "task, use_gripper",
    [
        ("PandaPickCubeKeyboard-v0", True),
        ("PandaArrangeBoxesKeyboard-v0", False),
        ("PandaPickCubeGamepad-v0", True),
    ],
)
def test_gym_hil_controls(task: str, use_gripper: bool, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = gym_manipulator.GymManipulatorConfig(
        env=HILSerlRobotEnvConfig(
            name="gym_hil",
            task=task,
            processor=HILSerlProcessorConfig(gripper=GripperConfig(use_gripper=use_gripper)),
        ),
        dataset=gym_manipulator.DatasetConfig(repo_id="test/controls", task="Move", num_episodes_to_record=0),
    )
    env = Mock(spec=gym.Env)
    env.reset.return_value = ({}, {})
    gym_manipulator.control_loop(env, Mock(), Mock(), Mock(), cfg)

    output = capsys.readouterr().out
    assert "Ctrl+C" in output
    if task == "PandaPickCubeGamepad-v0":
        assert "gamepad" in output
        assert "Space" not in output
    else:
        assert "gamepad" not in output
        assert "Space" in output and "Arrow keys" in output
        assert "Esc for failure" in output
        assert ("gripper" in output) == use_gripper


@pytest.mark.parametrize(
    "schema,use_gripper",
    [("channels", False), ("channels", True), ("channels", None), ("packed", True)],
)
def test_record_packs_processed_gamepad_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_gripper: bool | None, schema: str
) -> None:
    """Record real dataset frames regardless of the teleoperator's feature schema."""
    # Keep a gripper channel on the device even when the HIL processor disables it:
    # the recorded vector must follow the processor's configuration.
    teleop = Mock(spec=GamepadTeleop)
    channels = {"delta_x": float, "delta_y": float, "delta_z": float, "gripper": int}
    teleop.action_features = (
        channels
        if schema == "channels"
        else {"dtype": "float32", "shape": (4,), "names": dict(zip(channels, range(4), strict=True))}
    )
    original_features = deepcopy(teleop.action_features)
    # Deliberately use a different insertion order from the packed action vector.
    teleop.get_action.return_value = {"gripper": 2, "delta_z": 0.3, "delta_x": 0.1, "delta_y": -0.2}
    teleop.get_teleop_events.return_value = {TeleopEvents.IS_INTERVENTION: True}

    observation = {OBS_STATE: torch.tensor([1.0, 2.0])}
    env = Mock(spec=gym.Env)
    env.robot = Mock()
    env.robot.bus.motors = {"joint": None}
    env.reset.return_value = (observation, {})
    env.step.return_value = (observation, 0.0, True, False, {})
    root = tmp_path / "recording"
    cfg = gym_manipulator.GymManipulatorConfig(
        env=HILSerlRobotEnvConfig(
            fps=30,
            processor=HILSerlProcessorConfig(
                gripper=None if use_gripper is None else GripperConfig(use_gripper=use_gripper),
                max_gripper_pos=None,
            ),
        ),
        dataset=gym_manipulator.DatasetConfig(
            repo_id="test/gamepad", task="Move the arm", root=str(root), num_episodes_to_record=1
        ),
        mode="record",
    )
    env_processor, action_processor = gym_manipulator.make_processors(env, teleop, cfg.env)
    datasets: list[LeRobotDataset] = []
    create_dataset = LeRobotDataset.create

    def capture_dataset(*args: Any, **kwargs: Any) -> LeRobotDataset:
        dataset = create_dataset(*args, **kwargs)
        datasets.append(dataset)
        return dataset

    monkeypatch.setattr(LeRobotDataset, "create", capture_dataset)
    monkeypatch.setattr(gym_manipulator, "precise_sleep", lambda _: None)
    try:
        gym_manipulator.control_loop(env, env_processor, action_processor, teleop, cfg)
    finally:
        for dataset in datasets:
            dataset.finalize()

    names = ["delta_x", "delta_y", "delta_z"] + (["gripper"] if use_gripper is not False else [])
    expected_action = torch.tensor([0.1, -0.2, 0.3] + ([2.0] if use_gripper is not False else []))
    recorded = LeRobotDataset(cfg.dataset.repo_id, root=root)
    assert recorded.features[ACTION] == {"dtype": "float32", "shape": (len(names),), "names": names}
    assert recorded.num_episodes == 1
    assert len(recorded) == 1
    assert recorded[0][ACTION].dtype == torch.float32
    torch.testing.assert_close(recorded[0][ACTION], expected_action)
    env.step.assert_called_once()
    torch.testing.assert_close(env.step.call_args.args[0], expected_action)
    assert teleop.action_features == original_features
