# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0

"""Exercise composition through real sync inference and rollout dispatch."""

import json
from collections import deque
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import draccus
import numpy as np
import pytest
import torch

pytest.importorskip("datasets")

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.inference import (
    CompositeInferenceEngine,
    CompositePolicyConfig,
    InferenceEngine,
    PolicyComponentConfig,
    PolicyObservationView,
    SyncInferenceEngine,
)
from lerobot.policies import PreTrainedPolicy
from lerobot.processor import transition_to_robot_action
from lerobot.rollout.strategies.core import send_next_action
from lerobot.utils.action_interpolator import ActionInterpolator
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

pytestmark = pytest.mark.dataset


class Pipeline:
    def __init__(self, transform=lambda value: value):
        self.transform = transform
        self.resets = 0

    def __call__(self, value):
        return self.transform(value)

    def reset(self):
        self.resets += 1

    def get_steps(self, step_type):
        return []


class Policy:
    _action_queue_attrs = PreTrainedPolicy._action_queue_attrs
    drop_queued_actions = PreTrainedPolicy.drop_queued_actions
    count_queued_actions = PreTrainedPolicy.count_queued_actions

    def __init__(self, names, state_dim, output):
        self.config = SimpleNamespace(
            action_feature=PolicyFeature(FeatureType.ACTION, (len(names),)),
            action_feature_names=names,
            input_features={"observation.state": PolicyFeature(FeatureType.STATE, (state_dim,))},
            use_amp=False,
        )
        self.output = output
        self.seen = []
        self.resets = 0
        self._action_queue = deque()

    def select_action(self, batch):
        self.seen.append(batch)
        return self.output(batch) if callable(self.output) else torch.tensor([self.output])

    def reset(self):
        self.resets += 1
        self._action_queue.clear()


def setup(monkeypatch, *, first_output=None, second_output=None):
    clock = SimpleNamespace(now=10.0, capture=10.0)
    monkeypatch.setattr("lerobot.inference.composite.time.monotonic", lambda: clock.now)
    # Deliberately interleave hardware action order and reverse the arm state order.
    action_names = ["arm.b.pos", "x.vel", "arm.a.pos"]
    features = {
        **hw_to_dataset_features(dict.fromkeys(action_names, float), "action"),
        **hw_to_dataset_features(dict.fromkeys(action_names, float), "observation"),
    }
    configs = [
        PolicyComponentConfig("nav", ["x.vel"], ["x.vel"]),
        PolicyComponentConfig("arm", ["arm.a.pos", "arm.b.pos"], ["arm.a.pos", "arm.b.pos"]),
    ]
    policies = [
        Policy(configs[0].action_names, 1, [0.2] if first_output is None else first_output),
        Policy(configs[1].action_names, 2, [11.0, 22.0] if second_output is None else second_output),
    ]
    pipelines = [(Pipeline(), Pipeline()), (Pipeline(), Pipeline())]
    components = [
        (
            SyncInferenceEngine(policy, pre, post, features, cfg.action_names, "go", "cpu", "mobile"),
            PolicyObservationView(cfg, policy.config, features),
            cfg.action_names,
        )
        for cfg, policy, (pre, post) in zip(configs, policies, pipelines, strict=True)
    ]
    shutdown = Event()
    engine = CompositeInferenceEngine(
        components,
        action_names,
        task="go",
        max_observation_age_s=0.5,
        observation_time=lambda: clock.capture,
        shutdown_event=shutdown,
    )
    wrapper = Mock(supports_hold=True)
    wrapper.send_action.side_effect = lambda value: value
    ctx = SimpleNamespace(
        policy=SimpleNamespace(inference=engine),
        hardware=SimpleNamespace(robot_wrapper=wrapper),
        data=SimpleNamespace(
            dataset_features=features, ordered_action_keys=action_names, applied_action=engine.applied_action
        ),
        processors=SimpleNamespace(robot_action_processor=lambda pair: pair[0]),
    )
    engine.start()
    engine.resume()
    obs = {"arm.b.pos": 2.0, "x.vel": 0.1, "arm.a.pos": 1.0}
    return SimpleNamespace(
        clock=clock,
        policies=policies,
        pipelines=pipelines,
        engine=engine,
        ctx=ctx,
        wrapper=wrapper,
        obs=obs,
        interpolator=ActionInterpolator(),
        shutdown=shutdown,
        components=components,
    )


def tick(run):
    return send_next_action(run.obs, run.obs, run.ctx, run.interpolator)


def test_merge_order_independent_processors_and_recorded_command(monkeypatch):
    run = setup(monkeypatch)
    run.pipelines[0][1].transform = lambda action: action * 2
    run.ctx.processors.robot_action_processor = lambda pair: {
        key: value * 2 for key, value in pair[0].items()
    }
    run.wrapper.send_action.side_effect = lambda action: {**action, "x.vel": 0.1, "extra": 999}
    step = tick(run)
    command = transition_to_robot_action(step)
    assert list(command) == ["arm.b.pos", "x.vel", "arm.a.pos"]
    assert command == pytest.approx({"arm.b.pos": 44.0, "x.vel": 0.1, "arm.a.pos": 22.0})
    assert run.wrapper.send_action.call_args.args[0] == pytest.approx(
        {"arm.b.pos": 44.0, "x.vel": 0.8, "arm.a.pos": 22.0}
    )
    # This is the frame recorded by autonomous rollout strategies.
    frame = build_dataset_frame(run.ctx.data.dataset_features, command, "action")
    np.testing.assert_allclose(frame["action"], [44.0, 0.1, 22.0])
    assert run.policies[0].seen[0]["observation.state"].tolist() == [[pytest.approx(0.1)]]
    assert run.policies[1].seen[0]["observation.state"].tolist() == [[1.0, 2.0]]
    assert run.policies[0].seen[0]["task"] == "go"
    tick(run)
    assert [len(policy.seen) for policy in run.policies] == [2, 2]
    # An incomplete driver return faults; the next tick holds and ends the run.
    run.wrapper.send_action.side_effect = lambda action: {"x.vel": 0.1}
    assert tick(run) is None and run.engine.failed
    assert tick(run) is None
    run.wrapper.hold.assert_called_once()
    assert run.shutdown.is_set()


def test_observation_views_isolate_shared_images_and_states(monkeypatch):
    run = setup(monkeypatch)
    features = run.ctx.data.dataset_features | {
        "observation.images.front": {"dtype": "video", "shape": (2, 2, 3)}
    }
    cfg = PolicyComponentConfig(
        "nav", ["x.vel"], ["x.vel"], {"observation.images.cam": "observation.images.front"}
    )
    policy_cfg = run.policies[0].config
    policy_cfg.input_features["observation.images.cam"] = PolicyFeature(FeatureType.VISUAL, (3, 2, 2))
    view = PolicyObservationView(cfg, policy_cfg, features)
    source = {
        "observation.state": np.array([2.0, 0.1, 1.0]),
        "observation.images.front": np.ones((2, 2, 3), dtype=np.uint8),
    }
    first, second = view(source), view(source)
    first["observation.state"][:] = 99
    first["observation.images.cam"][:] = 0
    assert second["observation.state"].tolist() == [0.1]
    assert second["observation.images.cam"].all()
    assert source["observation.images.front"].all()


@pytest.mark.parametrize("bad", [None, torch.tensor([[float("nan"), 1.0]]), torch.tensor([[1.0]]), "raise"])
def test_child_failure_never_dispatches_partial_or_cached_action(monkeypatch, bad):
    run = setup(monkeypatch)
    tick(run)
    run.wrapper.reset_mock()

    def fail(_):
        if isinstance(bad, str):
            raise RuntimeError("child failed")
        return bad

    run.policies[1].output = fail
    assert tick(run) is None
    run.wrapper.send_action.assert_not_called()
    run.wrapper.hold.assert_called_once()
    assert run.engine.failed and run.shutdown.is_set()
    run.engine.reset()
    run.engine.resume()
    assert run.engine.failed and not run.engine.dispatch_allowed()


@pytest.mark.parametrize("stage", ["inference", "robot_processing"])
def test_late_command_is_dropped_held_then_recomputed_from_a_fresh_capture(monkeypatch, stage):
    run = setup(monkeypatch)
    late = {"pending": True}

    def slow_once(value):
        if late.pop("pending", False):
            run.clock.now += 0.6
        return value

    if stage == "inference":
        run.components[1][0]._postprocessor.transform = slow_once
    else:
        run.ctx.processors.robot_action_processor = lambda pair: slow_once(pair[0])
    assert tick(run) is None
    run.wrapper.send_action.assert_not_called()
    run.wrapper.hold.assert_called_once()
    assert not run.engine.failed and not run.shutdown.is_set()

    run.clock.capture = run.clock.now
    assert transition_to_robot_action(tick(run)) == pytest.approx(
        {"arm.b.pos": 22, "x.vel": 0.2, "arm.a.pos": 11}
    )
    # The capture gap after a dropped command resets both children before recomputing.
    assert [policy.resets for policy in run.policies] == [2, 2]


def test_task_change_during_inference_rejects_old_command_then_recovers(monkeypatch):
    run = setup(monkeypatch)

    def change(_):
        run.engine.set_task("new task")
        return torch.tensor([[0.2]])

    run.policies[0].output = change
    assert tick(run) is None
    run.wrapper.send_action.assert_not_called()
    assert not run.policies[1].seen
    run.policies[0].output = [0.3]
    assert tick(run) is not None
    assert run.engine.dispatched_task == "new task"
    assert run.policies[1].seen[-1]["task"] == "new task"


@pytest.mark.parametrize(
    "keys", [["x.vel"], ["x.vel", "arm.a.pos", "missing"], ["x.vel", "x.vel", "arm.a.pos", "arm.b.pos"]]
)
def test_exact_action_ownership(monkeypatch, keys):
    run = setup(monkeypatch)
    with pytest.raises(ValueError, match="ownership"):
        CompositeInferenceEngine(
            run.components,
            keys,
            task="",
            max_observation_age_s=1,
            observation_time=lambda: 0,
            shutdown_event=Event(),
        )


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("state_names", ["missing"], "missing from"),
        ("action_names", ["x.vel"], "action dimension"),
        ("action_names", ["arm.b.pos", "arm.a.pos"], "action_feature_names"),
        ("image_map", {"observation.images.nope": "missing"}, "Declare every checkpoint input"),
    ],
)
def test_child_feature_contract_rejects_mismatches(monkeypatch, field, value, match):
    run = setup(monkeypatch)
    cfg = PolicyComponentConfig("arm", ["arm.a.pos", "arm.b.pos"], ["arm.a.pos", "arm.b.pos"])
    setattr(cfg, field, value)
    with pytest.raises(ValueError, match=match):
        PolicyObservationView(cfg, run.policies[1].config, run.ctx.data.dataset_features)


@pytest.mark.parametrize("remote", [False, True])
def test_rollout_config_cli_and_yaml_roundtrip(monkeypatch: pytest.MonkeyPatch, remote: bool) -> None:
    from lerobot.rollout import RolloutConfig
    from tests.mocks.mock_robot import MockRobotConfig  # noqa: F401

    monkeypatch.setattr("sys.argv", ["lerobot-rollout"])
    source = {"remote": {"deployment": "nav", "semantics": "velocity"}} if remote else {"path": "nav"}
    policies = [{**source, "action_names": ["x.vel"]}, {"path": "arm", "action_names": ["arm.pos"]}]
    cfg = draccus.parse(
        RolloutConfig,
        args=[
            "--robot.type=mock_robot",
            "--device=cpu",
            f"--composite.policies={json.dumps(policies)}",
        ],
    )
    assert cfg.policy is None
    assert len(cfg.composite.policies) == 2
    assert draccus.decode(RolloutConfig, draccus.encode(cfg)) == cfg
    with pytest.raises(ValueError, match="overlapping"):
        CompositePolicyConfig([cfg.composite.policies[0]] * 2)
    if remote:
        component = cfg.composite.policies[0]
        for override in ({"path": "local"}, {"device": "cpu"}, {"revision": "main"}):
            with pytest.raises(ValueError):
                replace(component, **override)
        with pytest.raises(ValueError, match="chunk mode"):
            replace(component, remote=replace(component.remote, mode="rtc_guided", chunk_merge="append"))


@pytest.mark.parametrize(
    "override,match",
    [
        ({"teleop": object()}, "autonomous"),
        ({"interpolation_multiplier": 2}, "interpolation"),
        ({"use_torch_compile": True}, "torch.compile"),
        ({"rename_map": {"a": "b"}}, "image_map"),
        ({"fps": 0}, "positive"),
    ],
)
def test_rollout_config_rejects_unsupported_combinations(override, match):
    from lerobot.rollout import RolloutConfig
    from tests.mocks.mock_robot import MockRobotConfig

    composite = CompositePolicyConfig(
        [PolicyComponentConfig("nav", ["x.vel"]), PolicyComponentConfig("arm", ["arm.pos"])]
    )
    with pytest.raises(ValueError, match=match):
        RolloutConfig(robot=MockRobotConfig(), composite=composite, device="cpu", **override)


@pytest.mark.parametrize("backend", ["rtc", "remote"])
def test_rollout_config_rejects_async_backends(backend):
    from lerobot.inference import RemoteInferenceConfig, RTCInferenceConfig
    from lerobot.rollout import RolloutConfig
    from tests.mocks.mock_robot import MockRobotConfig

    composite = CompositePolicyConfig(
        [PolicyComponentConfig("nav", ["x.vel"]), PolicyComponentConfig("arm", ["arm.pos"])]
    )
    inference = (
        RTCInferenceConfig()
        if backend == "rtc"
        else RemoteInferenceConfig(deployment="test", semantics="test")
    )
    with pytest.raises(ValueError, match="sync inference"):
        RolloutConfig(robot=MockRobotConfig(), composite=composite, inference=inference)


@pytest.mark.parametrize("stage", ["success", "policy", "ownership", "connect", "hold"])
def test_context_loads_separate_checkpoints_before_connection(monkeypatch, stage):
    import lerobot.rollout.context as context
    from lerobot.rollout import RolloutConfig
    from tests.mocks.mock_robot import MockRobotConfig

    run = setup(monkeypatch)
    robot = Mock()
    robot.action_features = dict.fromkeys(run.ctx.data.ordered_action_keys, float)
    robot.observation_features = dict(robot.action_features)
    robot.robot_type = "mobile"
    robot.cameras = {}
    robot.arm_action_prefix = ""
    robot.is_connected = False
    robot.supports_command_hold = stage != "hold"
    robot.supports_position_hold = False
    robot.hold_action_values = {}
    robot.get_observation.return_value = run.obs
    order = []

    def connect():
        robot.is_connected = True
        order.append("connect")
        if stage == "connect":
            raise RuntimeError("connect failed")

    robot.connect.side_effect = connect
    configs = [
        PolicyComponentConfig("nav", ["x.vel"], ["x.vel"], revision="nav-rev"),
        PolicyComponentConfig(
            "arm", ["arm.a.pos", "arm.b.pos"], ["arm.a.pos", "arm.b.pos"], revision="arm-rev"
        ),
    ]
    if stage == "ownership":
        configs[1].action_names[-1] = "unknown.pos"
    cfg = RolloutConfig(
        robot=MockRobotConfig(), composite=CompositePolicyConfig(configs), device="cpu", tf32=None
    )
    load_config = Mock(side_effect=[policy.config for policy in run.policies])
    monkeypatch.setattr(context.PreTrainedConfig, "from_pretrained", load_config)
    monkeypatch.setattr(context, "make_robot_from_config", lambda cfg: robot)
    monkeypatch.setattr(context, "check_control_rate", lambda *args: None)
    make_processors = Mock(side_effect=run.pipelines)
    monkeypatch.setattr(context, "make_pre_post_processors", make_processors)

    def load_policy(config):
        assert not robot.is_connected
        order.append(str(config.pretrained_path))
        if stage == "policy" and str(config.pretrained_path) == "arm":
            raise RuntimeError("policy failed")
        policy = run.policies[0 if str(config.pretrained_path) == "nav" else 1]
        policy.to = lambda device: policy
        policy.eval = lambda: policy
        return policy

    monkeypatch.setattr(context, "_load_pretrained_policy", load_policy)
    if stage == "success":
        ctx = context.build_rollout_context(cfg, Event())
        assert order == ["nav", "arm", "connect"]
        assert isinstance(ctx.policy.inference, CompositeInferenceEngine)
        assert ctx.policy.policy is ctx.policy.preprocessor is ctx.policy.postprocessor is None
        assert [call.kwargs["revision"] for call in load_config.call_args_list] == ["nav-rev", "arm-rev"]
        for call, revision in zip(make_processors.call_args_list, ["nav-rev", "arm-rev"], strict=True):
            assert call.kwargs["pretrained_revision"] == revision
            assert "dataset_stats" not in call.kwargs
        robot.disconnect.assert_not_called()
    else:
        with pytest.raises((ValueError, RuntimeError)):
            context.build_rollout_context(cfg, Event())
        if stage == "connect":
            robot.disconnect.assert_called()
        else:
            robot.connect.assert_not_called()


@pytest.mark.parametrize("age", [0, -1, float("nan"), float("inf")])
def test_invalid_age_limit_rejected(age):
    with pytest.raises(ValueError, match="finite and positive"):
        CompositePolicyConfig(
            [PolicyComponentConfig("nav", ["x.vel"]), PolicyComponentConfig("arm", ["arm.pos"])],
            max_observation_age_s=age,
        )


@pytest.mark.parametrize("boundary", ["chunk", "task", "pause", "capture_gap", "episode"])
def test_relative_chunk_retains_then_refreshes_its_anchor(
    monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    from lerobot.processor import (
        AbsoluteActionsProcessorStep,
        RelativeActionsProcessorStep,
        bind_relative_anchor,
    )
    from tests.test_rollout_action_ordering import _AnchorPipeline

    run = setup(monkeypatch)
    child, _, keys = run.components[1]
    relative = RelativeActionsProcessorStep(enabled=True, action_names=keys)
    absolute = AbsoluteActionsProcessorStep(enabled=True, relative_step=relative)
    pre = _AnchorPipeline(relative, is_preprocessor=True)
    post = _AnchorPipeline(absolute, is_preprocessor=False)
    policy = run.policies[1]
    bind_relative_anchor(policy, pre)
    child._preprocessor, child._postprocessor = pre, post

    def queued(_):
        if not policy._action_queue:
            policy._action_queue.extend([torch.tensor([[10.0, 20.0]]), torch.tensor([[30.0, 40.0]])])
        return policy._action_queue.popleft()

    policy.output = queued
    assert transition_to_robot_action(tick(run))["arm.a.pos"] == 11
    assert len(policy._action_queue) == 1
    run.obs["arm.a.pos"], run.obs["arm.b.pos"] = 100.0, 200.0
    if boundary == "chunk":
        command = transition_to_robot_action(tick(run))
        assert command == pytest.approx({"arm.a.pos": 31, "arm.b.pos": 42, "x.vel": 0.2})
    elif boundary == "task":
        run.engine.set_task("new task")
    elif boundary == "pause":
        run.engine.pause()
        assert not run.engine.dispatch_allowed()
        run.engine.resume()
    elif boundary == "episode":
        run.engine.reset()
    else:
        run.clock.capture = run.clock.now = 12.0

    command = transition_to_robot_action(tick(run))
    assert command == pytest.approx({"arm.a.pos": 110, "arm.b.pos": 220, "x.vel": 0.2})
    assert len(policy._action_queue) == 1
    resets = 1 if boundary == "chunk" else 2
    assert [child.resets for child in run.policies] == [resets, resets]
    assert run.pipelines[0][0].resets == resets
    assert run.pipelines[0][1].resets == resets + (boundary == "task")
    assert all(child.seen[-1]["task"] == run.engine.task for child in run.policies)
    run.obs["arm.a.pos"], run.obs["arm.b.pos"] = 1000.0, 2000.0
    command = transition_to_robot_action(tick(run))
    assert command == pytest.approx({"arm.a.pos": 130, "arm.b.pos": 240, "x.vel": 0.2})
    assert not run.engine.failed


class BufferedChild(InferenceEngine):
    """Controllable remote-style endpoint source, without network timing in gate tests."""

    def __init__(self):
        super().__init__()
        self.actions = deque()
        self.allowed = False
        self.resets = 0
        self.stopped = False
        self.captures = []

    @property
    def control_thread_owns_policy(self):
        return False

    def start(self):
        pass

    def stop(self):
        self.stopped = True

    def reset(self):
        self.resets += 1
        self.actions.clear()
        self.allowed = False

    def pause(self):
        self.allowed = False

    def resume(self):
        pass

    def dispatch_allowed(self):
        return self.allowed

    def get_action(self, frame):
        return self.actions.popleft() if self.actions else None

    def publish(self, frame, captured_at):
        self.captures.append((frame, captured_at))


def install_buffered_children(run, indices):
    children = []
    for index in indices:
        _, view, keys = run.components[index]
        child = BufferedChild()
        run.engine._components[index] = (child, view, keys)
        run.engine._publishers[child] = child.publish
        children.append(child)
    run.engine._observation_frame = lambda obs: build_dataset_frame(
        run.ctx.data.dataset_features, obs, "observation"
    )
    run.engine.notify_observation(run.obs)
    return children


def test_remote_wait_does_not_consume_local_actions(monkeypatch):
    run = setup(monkeypatch)
    (remote,) = install_buffered_children(run, [1])
    remote.allowed = True  # Permission can still precede an exhausted endpoint queue.
    assert tick(run) is None
    assert run.policies[0].seen == []
    run.wrapper.send_action.assert_not_called()
    run.wrapper.hold.assert_called_once()
    remote.actions.append(torch.tensor([11.0, 22.0]))
    assert transition_to_robot_action(tick(run))["arm.a.pos"] == 11
    assert remote.resets == 1, "Waiting must not repeatedly cancel initial remote work"


def test_partially_available_remote_command_resets_every_child(monkeypatch):
    run = setup(monkeypatch)
    first, second = install_buffered_children(run, [0, 1])
    first.allowed = second.allowed = True
    first.actions.append(torch.tensor([99.0]))
    assert tick(run) is None
    run.wrapper.send_action.assert_not_called()
    run.engine.notify_observation(run.obs)
    assert first.resets == second.resets == 2
    first.allowed = second.allowed = True
    first.actions.append(torch.tensor([0.3]))
    second.actions.append(torch.tensor([33.0, 44.0]))
    assert transition_to_robot_action(tick(run)) == pytest.approx(
        {"x.vel": 0.3, "arm.a.pos": 33, "arm.b.pos": 44}
    )


@pytest.mark.parametrize("stage", ["local_inference", "robot_processing"])
def test_remote_revocation_before_dispatch_holds_whole_command(
    monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    run = setup(monkeypatch)
    (remote,) = install_buffered_children(run, [1])
    remote.allowed = True
    remote.actions.append(torch.tensor([11.0, 22.0]))

    def revoke(value):
        remote.allowed = False
        return value

    if stage == "local_inference":
        run.pipelines[0][1].transform = revoke
    else:
        run.ctx.processors.robot_action_processor = lambda pair: revoke(pair[0])
    assert tick(run) is None
    run.wrapper.send_action.assert_not_called()
    run.wrapper.hold.assert_called_once()
    run.engine.notify_observation(run.obs)
    assert remote.resets == 2
    assert not run.engine.failed


def test_child_shutdown_failure_does_not_leak_other_children(monkeypatch):
    run = setup(monkeypatch)
    first, second = install_buffered_children(run, [0, 1])
    monkeypatch.setattr(first, "stop", Mock(side_effect=RuntimeError("close failed")))
    run.engine.stop()
    assert second.stopped
