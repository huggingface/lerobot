# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0

"""Mixed local/remote rollout through real admission, processing and dispatch."""

import time
from dataclasses import replace
from threading import Event
from unittest.mock import Mock

import draccus
import pytest

pytest.importorskip("datasets")
pytest.importorskip("zenoh")
pytest.importorskip("msgpack")

from lerobot.inference import CompositePolicyConfig, PolicyComponentConfig, RemoteInferenceConfig
from lerobot.processor import transition_to_robot_action
from lerobot.remote_inference import RemoteClient
from lerobot.rollout import RolloutConfig
from lerobot.rollout.configs import BaseStrategyConfig
from lerobot.rollout.context import build_rollout_context
from lerobot.rollout.strategies.base import BaseStrategy
from lerobot.rollout.strategies.core import send_next_action
from lerobot.utils.action_interpolator import ActionInterpolator
from tests.inference.test_composite import Pipeline, Policy
from tests.mocks.mock_robot import MockRobotConfig
from tests.test_remote_rollout import PositionRobot

pytestmark = pytest.mark.dataset


class MixedRobot(PositionRobot):
    name = "mixed_test_robot"
    action_features = dict.fromkeys(["joint_2.pos", "base.vel", "joint_0.pos", "joint_1.pos"], float)
    observation_features = action_features
    hold_action_values = {"base.vel": 0.0}
    cameras = {}
    arm_action_prefix = ""

    def get_observation(self):
        return dict.fromkeys(self.action_features, 1.0)


def prepare(monkeypatch, config, *, state_names=None, action_names=None, fail_local=False):
    import lerobot.rollout.context as context

    robot = MixedRobot()
    robot.is_connected = False
    robot.connect = Mock(side_effect=lambda: setattr(robot, "is_connected", True))
    monkeypatch.setattr(context, "make_robot_from_config", lambda cfg: robot)
    monkeypatch.setattr(context, "check_control_rate", lambda *args: None)
    monkeypatch.setattr("sys.argv", ["lerobot-rollout"])
    policy = Policy(["base.vel"], 1, [0.2])
    policy.to = lambda device: policy
    policy.eval = lambda: policy
    monkeypatch.setattr(context.PreTrainedConfig, "from_pretrained", lambda *args, **kwargs: policy.config)
    monkeypatch.setattr(context, "make_pre_post_processors", lambda **kwargs: (Pipeline(), Pipeline()))
    loader = Mock(side_effect=RuntimeError("local checkpoint failed")) if fail_local else lambda cfg: policy
    monkeypatch.setattr(context, "_load_pretrained_policy", loader)
    names = [f"joint_{i}.pos" for i in range(3)]
    cfg = RolloutConfig(
        robot=MockRobotConfig(),
        device="cpu",
        fps=30,
        task="pick up the cube",
        composite=CompositePolicyConfig(
            [
                PolicyComponentConfig(
                    remote=config, action_names=action_names or names, state_names=state_names or names
                ),
                PolicyComponentConfig("local-base", ["base.vel"], ["base.vel"]),
            ],
            max_observation_age_s=2,
        ),
    )
    return cfg, robot, policy


def tick(ctx, interpolator):
    observation = ctx.hardware.robot_wrapper.get_observation()
    ctx.policy.inference.notify_observation(observation)
    return send_next_action(observation, observation, ctx, interpolator)


def until_command(ctx, interpolator):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        result = tick(ctx, interpolator)
        if result is not None:
            return transition_to_robot_action(result)
        assert not ctx.policy.inference.failed, ctx.policy.inference.failure_traceback
        Event().wait(0.005)
    pytest.fail("No complete composite command before deadline")


@pytest.mark.parametrize("remote_server", ["robot"], indirect=True)
def test_mixed_rollout_orders_actions_and_resets_both_children(remote_server, monkeypatch):
    _, config = remote_server
    cfg, robot, policy = prepare(monkeypatch, config)
    ctx = build_rollout_context(cfg, Event())
    engine = ctx.policy.inference
    remote = next(iter(engine._publishers))
    interpolator = ActionInterpolator()
    assert not engine.control_thread_owns_policy
    engine.start()
    engine.reset()  # Rollout resets a new session before activating it.
    engine.resume()
    try:
        command = until_command(ctx, interpolator)
        assert list(command) == list(robot.action_features)
        assert command == pytest.approx(
            {"joint_2.pos": 7, "base.vel": 0.2, "joint_0.pos": 1, "joint_1.pos": 4}
        )
        assert robot.sent[-1] == pytest.approx(command)
        resets, generation = policy.resets, remote.runtime.generation
        engine.pause()
        assert tick(ctx, interpolator) is None
        assert robot.sent[-1]["base.vel"] == 0
        engine.resume()
        until_command(ctx, interpolator)
        assert policy.resets > resets and remote.runtime.generation > generation
        strategy = BaseStrategy(BaseStrategyConfig())
        strategy._engine = engine
        strategy._interpolator = interpolator
        with strategy._pause_for_recording(ctx):
            assert not remote.runtime.active
            assert not engine.dispatch_allowed()
            assert robot.sent[-1]["base.vel"] == 0
        until_command(ctx, interpolator)
        engine.set_task("new instruction")
        until_command(ctx, interpolator)
        assert policy.seen[-1]["task"] == "new instruction"
        assert engine.dispatched_task == remote.dispatched_task == "new instruction"
        assert not engine.set_task("x" * (remote.client.descriptor["limits"]["max_input_chars"] + 1))
        assert engine.task == "new instruction"
        remote._fault("server lost")
        assert tick(ctx, interpolator) is None
        assert robot.sent[-1]["base.vel"] == 0
        assert ctx.runtime.shutdown_event.is_set()
    finally:
        engine.stop()
        robot.disconnect()
    assert remote._thread is not None and not remote._thread.is_alive()


@pytest.mark.parametrize("remote_server", ["robot"], indirect=True)
@pytest.mark.parametrize("stage", ["state_order", "action_order", "local_load"])
def test_remote_component_validation_and_setup_cleanup(remote_server, monkeypatch, stage):
    _, config = remote_server
    names = [f"joint_{i}.pos" for i in range(3)]
    cfg, robot, _ = prepare(
        monkeypatch,
        config,
        state_names=names[::-1] if stage == "state_order" else None,
        action_names=names[::-1] if stage == "action_order" else None,
        fail_local=stage == "local_load",
    )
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


def test_component_configuration_roundtrip_and_exclusive_backends():
    remote = RemoteInferenceConfig(deployment="arm", semantics="radians")
    cfg = PolicyComponentConfig(remote=remote, action_names=["arm.pos"], state_names=["arm.pos"])
    assert draccus.decode(PolicyComponentConfig, draccus.encode(cfg)) == cfg
    for kwargs in ({"path": "local"}, {"device": "cpu"}, {"revision": "main"}):
        with pytest.raises(ValueError):
            replace(cfg, **kwargs)
    with pytest.raises(ValueError, match="chunk mode"):
        replace(cfg, remote=replace(remote, mode="rtc_guided", chunk_merge="append"))


def test_documented_remote_component_parses():
    from pathlib import Path

    import yaml

    doc = (Path(__file__).parents[2] / "docs/source/composite_policies.mdx").read_text()
    entry = yaml.safe_load(doc.split("```yaml\n")[2].split("```", 1)[0])
    component = draccus.decode(PolicyComponentConfig, entry)
    assert component.path is None
    assert component.remote.deployment == "navigation"
    assert component.action_names == ["x.vel", "y.vel", "theta.vel"]


@pytest.mark.parametrize("remote_server", ["robot"], indirect=True)
def test_unstarted_composite_releases_remote_session(remote_server, monkeypatch):
    _, config = remote_server
    cfg, robot, _ = prepare(monkeypatch, config)
    ctx = build_rollout_context(cfg, Event())
    remote = next(iter(ctx.policy.inference._publishers))
    close = Mock(wraps=remote.client.close)
    monkeypatch.setattr(remote.client, "close", close)
    ctx.policy.inference.stop()
    close.assert_called_once()
    assert remote._thread is None
    robot.disconnect()
