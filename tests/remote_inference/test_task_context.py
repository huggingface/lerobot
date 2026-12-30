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

"""Remote rollout setup, recording and task selection."""

from dataclasses import asdict
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("datasets")
pytest.importorskip("msgpack")

from lerobot.configs import DatasetRecordConfig
from lerobot.inference import RemoteInferenceConfig
from lerobot.rollout import SentryStrategyConfig, context
from tests.remote_inference.helpers import ControlledClient

pytestmark = pytest.mark.dataset


@pytest.fixture
def setup(monkeypatch, tmp_path):
    client = ControlledClient()
    client.admit = Mock()
    client.descriptor.update(capabilities=asdict(client.capabilities), instance_id=client.instance_id)
    robot = SimpleNamespace(
        name="test_position_robot",
        robot_type="test_position_robot",
        supports_position_hold=True,
        supports_position_interpolation=True,
        supports_command_hold=False,
        action_features={"a.pos": float, "b.pos": float},
        observation_features={"a.pos": float, "b.pos": float},
        connect=Mock(),
        disconnect=Mock(),
        is_connected=False,
        get_observation=lambda: {"a.pos": 0.0, "b.pos": 0.0},
    )
    monkeypatch.setattr(context.RemoteClient, "connect", lambda _: client)
    make_robot = Mock(return_value=robot)
    monkeypatch.setattr("lerobot.rollout.context.make_robot_from_config", make_robot)
    monkeypatch.setattr(
        context.LeRobotDataset, "create", Mock(return_value=Mock(root=tmp_path, num_episodes=0))
    )
    cfg = SimpleNamespace(
        inference=RemoteInferenceConfig(deployment="test", semantics="radians"),
        robot=SimpleNamespace(type="test_position_robot"),
        teleop=None,
        policy=None,
        device=None,
        use_torch_compile=False,
        task="top-level instruction",
        dataset=DatasetRecordConfig(
            repo_id="user/rollout_test",
            root=tmp_path,
            single_task="recorded instruction",
            video=False,
            fps=10,
        ),
        strategy=SentryStrategyConfig(),
        resume=False,
        rename_map={},
        fps=10,
        interpolation_multiplier=1,
    )
    return cfg, client, robot, make_robot


@pytest.mark.parametrize("recording", [True, False])
def test_remote_initial_conditioning_and_labels_follow_local_task_precedence(setup, recording):
    cfg, client, robot, _ = setup
    if not recording:
        cfg.dataset = None
    expected = cfg.dataset.single_task if recording else cfg.task
    ctx = context.build_remote_rollout_context(cfg, Event())
    try:
        engine = ctx.policy.inference
        assert engine.task == engine.dispatched_task == expected
        engine.notify_observation({"a.pos": 0.0, "b.pos": 0.0})
        assert engine._observation.task == expected
        client.admit.assert_called_once()
    finally:
        ctx.policy.inference.stop()
        robot.disconnect()


@pytest.mark.parametrize("recorded_task, top_level_task", [("too long", "ok"), ("ok", "too long")])
def test_initial_length_guard_validates_the_instruction_actually_used(setup, recorded_task, top_level_task):
    cfg, client, robot, make_robot = setup
    client.descriptor["limits"]["max_input_chars"] = 3
    cfg.dataset.single_task = recorded_task
    cfg.task = top_level_task
    if len(recorded_task) > 3:
        with pytest.raises(ValueError, match="Initial instruction"):
            context.build_remote_rollout_context(cfg, Event())
        make_robot.assert_not_called()
        assert client.closed.is_set()
    else:
        ctx = context.build_remote_rollout_context(cfg, Event())
        try:
            assert ctx.policy.inference.task == recorded_task
        finally:
            ctx.policy.inference.stop()
            robot.disconnect()


@pytest.fixture
def resumed_dataset(setup, monkeypatch):
    cfg, _, robot, _ = setup
    features = {
        "action": {"names": list(robot.action_features), "shape": (2,), "dtype": "float32"},
        "observation.state": {"names": list(robot.observation_features), "shape": (2,), "dtype": "float32"},
    }
    dataset = Mock(fps=cfg.fps, features=features, num_episodes=1)
    monkeypatch.setattr(context.LeRobotDataset, "resume", Mock(return_value=dataset))
    return dataset


@pytest.mark.parametrize("key", ["action", "observation.state"])
def test_remote_resume_checks_column_order_before_connecting(setup, resumed_dataset, key):
    cfg, client, robot, _ = setup
    cfg.resume = True
    resumed_dataset.features[key]["names"].reverse()

    with pytest.raises(ValueError, match=f"{key} names"):
        context.build_remote_rollout_context(cfg, Event())

    robot.connect.assert_not_called()
    resumed_dataset.finalize.assert_called_once_with()
    assert client.closed.is_set()


@pytest.mark.parametrize("resume", [True, False])
def test_remote_connection_failure_cleans_up_recording(setup, resumed_dataset, resume):
    cfg, client, robot, _ = setup
    cfg.resume = resume
    robot.connect.side_effect = RuntimeError("connection failed")

    with pytest.raises(RuntimeError, match="connection failed"):
        context.build_remote_rollout_context(cfg, Event())

    if resume:
        resumed_dataset.finalize.assert_called_once_with()
    context.LeRobotDataset.create.assert_not_called()
    assert client.closed.is_set()
