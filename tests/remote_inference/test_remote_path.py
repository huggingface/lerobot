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

"""A complete direct-Zenoh path with real canonical processor pipelines."""

import time
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("zenoh")
pytest.importorskip("datasets")
pytest.importorskip("msgpack")

from lerobot.inference import CompositePolicyConfig, PolicyComponentConfig
from lerobot.processor import transition_to_robot_action
from lerobot.remote_inference.client import RemoteClient, RequestCancelled
from lerobot.remote_inference.codec import encode_message
from lerobot.remote_inference.protocol import AdmissionDeniedError
from lerobot.rollout.configs import BaseStrategyConfig, RolloutConfig
from lerobot.rollout.context import build_rollout_context
from lerobot.rollout.strategies.base import BaseStrategy
from lerobot.rollout.strategies.core import send_next_action
from lerobot.utils.action_interpolator import ActionInterpolator
from tests.inference.policy_helpers import (
    ConformingPolicy,
    observation,
    runner_for,
    tiny_config,
)
from tests.inference.test_composite import Pipeline, Policy
from tests.remote_inference.helpers import admit
from tests.remote_inference.network_helpers import runtime_for

pytestmark = pytest.mark.dataset


def test_direct_remote_actions_match_local_pipeline_after_queue_drains(remote_server):
    _, config = remote_server
    client = RemoteClient.connect(config)
    try:
        admit(client)
        source = replace(observation(), capture_time=time.monotonic())
        expected = runner_for(ConformingPolicy(tiny_config())).predict(source)
        runtime = runtime_for(client)
        request = runtime.begin(source)
        assert request is not None
        result = client.infer(request)
        torch.testing.assert_close(result.canonical_actions, expected.canonical_actions, rtol=0, atol=0)
        assert result.provenance.observation_id == source.observation_id
        assert result.provenance.session_id == client.session_id
        assert runtime.accept(request, result, task_version=source.task_version)
        assert runtime.pop() is not None

        # A drained ActionQueue has empty (0, A) continuation tensors. Those are
        # encoded as absent, not invalid zero-dimension tensor payloads.
        assert runtime.pop() is not None
        assert runtime.pop() is not None
        drained = runtime.begin(replace(source, capture_time=time.monotonic(), observation_id="drained"))
        assert drained is not None
        assert drained.continuation.model_actions.shape == (0, 3)
        assert runtime.accept(drained, client.infer(drained), task_version=source.task_version)
    finally:
        client.close()


@pytest.mark.parametrize("remote_server", ["robot"], indirect=True)
def test_busy_admission_releases_connected_hardware_before_propagating(remote_server, monkeypatch):
    worker, config = remote_server
    first = RemoteClient.connect(config)
    rejected = RemoteClient.connect(config)
    features = {f"joint_{index}.pos": float for index in range(3)}
    robot = SimpleNamespace(
        name="test_position_robot",
        supports_position_hold=True,
        supports_command_hold=False,
        action_features=features,
        observation_features=features,
        robot_type="test_position_robot",
        is_connected=False,
        connect=lambda: setattr(robot, "is_connected", True),
        disconnect=lambda: setattr(robot, "is_connected", False),
        get_observation=lambda: dict.fromkeys(features, 1.0),
        send_action=lambda *_: pytest.fail("admission rejection must not move the robot"),
    )
    teleop = SimpleNamespace(
        name="test_teleop",
        is_connected=False,
        connect=lambda: setattr(teleop, "is_connected", True),
        disconnect=lambda: setattr(teleop, "is_connected", False),
    )
    monkeypatch.setattr("lerobot.rollout.context.RemoteClient.connect", lambda _: rejected)
    monkeypatch.setattr("lerobot.rollout.context.make_robot_from_config", lambda _: robot)
    monkeypatch.setattr("lerobot.rollout.context.make_teleoperator_from_config", lambda _, **kwargs: teleop)
    monkeypatch.setattr("lerobot.rollout.configs.parser.get_path_arg", lambda _: None)
    cfg = RolloutConfig(
        robot=SimpleNamespace(type="test_position_robot"),
        teleop=SimpleNamespace(type="test_teleop"),
        inference=config,
        task="pick up the cube",
    )
    try:
        admit(first)
        with pytest.raises(AdmissionDeniedError, match="Remote admission denied for deployment 'loopback'"):
            build_rollout_context(cfg, Event())
        assert not robot.is_connected
        assert not teleop.is_connected
        assert rejected._closed
        assert worker.session_id == first.session_id
    finally:
        first.close()
        rejected.close()


def test_direct_remote_language_roundtrip_preserves_context(remote_server):
    _, config = remote_server
    client = RemoteClient.connect(config)
    try:
        admit(client)
        client.control("invalidate", 1)
        source = replace(observation(), capture_time=time.monotonic())
        answer = client.query_language(
            source,
            kind="vqa",
            text="What is visible?",
            intent_generation=3,
            generation=1,
            cancelled=lambda: False,
        )
        assert answer == "a cube"
        request = runtime_for(client).begin(source)
        assert request is not None
        request = replace(request, generation=1)
        assert client.infer(request).canonical_actions.shape == (3, 3)
    finally:
        client.close()


@pytest.mark.parametrize("cancel_before_encoding", [True, False])
def test_cancelled_request_is_never_published(remote_server, monkeypatch, cancel_before_encoding):
    _, config = remote_server
    client = RemoteClient.connect(config)
    try:
        admit(client)
        request = runtime_for(client).begin(replace(observation(), capture_time=time.monotonic()))
        assert request is not None
        cancelled = [cancel_before_encoding]

        def encode_then_cancel(envelope):
            result = encode_message(envelope)
            cancelled[0] = True
            return result

        monkeypatch.setattr("lerobot.remote_inference.client.encode_message", encode_then_cancel)
        monkeypatch.setattr(
            client.transport, "publish", lambda *args: pytest.fail("published cancelled inference")
        )
        with pytest.raises(RequestCancelled):
            client.infer(request, cancelled=lambda: cancelled[0])
    finally:
        client.close()


@pytest.fixture(params=[False, True], ids=["remote", "mixed"])
def rollout_setup(remote_server, monkeypatch, request):
    _, remote_config = remote_server
    composite = request.param

    class FakeRobot:
        supports_position_hold = True
        supports_command_hold = False
        action_features = dict.fromkeys(
            ["joint_2.pos", "base.vel", "joint_0.pos", "joint_1.pos"]
            if composite
            else [f"joint_{index}.pos" for index in range(3)],
            float,
        )
        observation_features = action_features
        hold_action_values = {"base.vel": 0.0} if composite else {}
        name = "fake_position_robot"
        robot_type = name
        is_connected = False
        cameras = {}

        def __init__(self):
            self.sent = []

        def connect(self):
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def get_observation(self):
            return dict.fromkeys(self.action_features, 1.0)

        def send_action(self, command):
            self.sent.append(command.copy())
            return command

    robot = FakeRobot()
    robot.connect = Mock(wraps=robot.connect)
    monkeypatch.setattr("lerobot.rollout.context.make_robot_from_config", lambda _: robot)
    monkeypatch.setattr("lerobot.rollout.configs.parser.get_path_arg", lambda _: None)
    monkeypatch.setattr(
        "lerobot.rollout.context._load_pretrained_policy", lambda _: pytest.fail("client loaded weights")
    )
    monkeypatch.setattr(
        "lerobot.rollout.context.get_policy_class", lambda _: pytest.fail("client instantiated a policy")
    )
    policy = None
    options = {"inference": remote_config}
    if composite:
        policy = Policy(["base.vel"], 1, [0.2])
        policy.to = lambda device: policy
        policy.eval = lambda: policy
        monkeypatch.setattr(
            "lerobot.rollout.context.PreTrainedConfig.from_pretrained", lambda *a, **kw: policy.config
        )
        monkeypatch.setattr(
            "lerobot.rollout.context.make_pre_post_processors", lambda **kw: (Pipeline(), Pipeline())
        )
        monkeypatch.setattr("lerobot.rollout.context._load_pretrained_policy", lambda _: policy)
        names = [f"joint_{index}.pos" for index in range(3)]
        options = {
            "device": "cpu",
            "composite": CompositePolicyConfig(
                [
                    PolicyComponentConfig(remote=remote_config, action_names=names, state_names=names),
                    PolicyComponentConfig("local-base", ["base.vel"], ["base.vel"]),
                ],
                max_observation_age_s=2,
            ),
        }
    cfg = RolloutConfig(robot=SimpleNamespace(type="test_position_robot"), task="pick up the cube", **options)
    return cfg, robot, policy


@pytest.mark.parametrize("remote_server", ["robot"], indirect=True)
def test_remote_context_dispatches_and_holds_fake_robot(rollout_setup):
    cfg, robot, policy = rollout_setup
    composite = cfg.composite is not None
    ctx = build_rollout_context(cfg, Event())
    assert ctx.policy.policy is ctx.policy.preprocessor is ctx.policy.postprocessor is None
    engine = ctx.policy.inference
    remote = next(iter(engine._publishers)) if composite else engine
    assert not engine.control_thread_owns_policy
    ctx.processors.robot_action_processor = lambda pair: {key: value + 0.5 for key, value in pair[0].items()}
    interpolator = ActionInterpolator(multiplier=1 if composite else 3)

    def tick():
        obs = ctx.hardware.robot_wrapper.get_observation()
        engine.notify_observation(obs)
        return send_next_action(obs, obs, ctx, interpolator)

    def until_command():
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            step = tick()
            if step is not None:
                return transition_to_robot_action(step)
            assert not engine.failed, engine.failure_traceback
            Event().wait(0.005)
        pytest.fail("No command before deadline")

    engine.reset()
    engine.start()
    engine.resume()
    try:
        expected = {"joint_0.pos": 1.0, "joint_1.pos": 4.0, "joint_2.pos": 7.0}
        if composite:
            expected["base.vel"] = 0.2
        applied = {key: value + 0.5 for key, value in expected.items()}
        command = until_command()
        assert command == pytest.approx(applied if composite else expected)
        assert list(command) == list(robot.action_features)
        assert robot.sent[-1] == pytest.approx(applied)
        assert engine.dispatched_task == "pick up the cube"
        assert remote.runtime.current.request_id

        if composite:
            resets, generation = policy.resets, remote.runtime.generation
            engine.pause()
            assert tick() is None
            assert robot.sent[-1]["base.vel"] == 0
            engine.resume()
            until_command()
            assert policy.resets > resets and remote.runtime.generation > generation
            strategy = BaseStrategy(BaseStrategyConfig())
            strategy._engine, strategy._interpolator = engine, interpolator
            with strategy._pause_for_recording(ctx):
                assert not remote.runtime.active and not engine.dispatch_allowed()
                assert robot.sent[-1]["base.vel"] == 0
            until_command()
            engine.set_task("new instruction")
            until_command()
            assert policy.seen[-1]["task"] == "new instruction"
            assert engine.dispatched_task == remote.dispatched_task == "new instruction"
            assert not engine.set_task("x" * (remote.client.descriptor["limits"]["max_input_chars"] + 1))
            assert engine.task == "new instruction"
        else:
            # Leave interpolation between endpoints when the remote fault arrives.
            assert tick() is not None
            assert not interpolator.needs_new_action()
        last_applied = robot.sent[-1].copy()
        remote._fault("test server failure")
        assert tick() is None
        if composite:
            last_applied["base.vel"] = 0
        assert robot.sent[-1] == pytest.approx(last_applied)
        assert ctx.runtime.shutdown_event.is_set()
        assert interpolator.needs_new_action()
    finally:
        engine.stop()
        robot.disconnect()
    assert remote._thread is not None and not remote._thread.is_alive()


@pytest.mark.parametrize("remote_server", ["robot"], indirect=True)
@pytest.mark.parametrize("rollout_setup", [True], indirect=True)
@pytest.mark.parametrize("stage", ["state_order", "action_order", "local_load"])
def test_remote_component_validation_and_setup_cleanup(rollout_setup, monkeypatch, stage):
    cfg, robot, _ = rollout_setup
    component = cfg.composite.policies[0]
    if stage == "local_load":
        monkeypatch.setattr(
            "lerobot.rollout.context._load_pretrained_policy",
            Mock(side_effect=RuntimeError("local checkpoint failed")),
        )
    elif stage == "state_order":
        component.state_names = component.state_names[::-1]
    else:
        component.action_names = component.action_names[::-1]
    connect = RemoteClient.connect
    clients = []

    def track(cfg):
        client = connect(cfg)
        client.close = Mock(wraps=client.close)
        clients.append(client)
        return client

    monkeypatch.setattr(RemoteClient, "connect", track)
    with pytest.raises((ValueError, RuntimeError), match="order|checkpoint failed"):
        build_rollout_context(cfg, Event())
    robot.connect.assert_not_called()
    assert clients
    clients[0].close.assert_called_once()
