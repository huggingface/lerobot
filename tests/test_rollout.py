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

"""Minimal tests for the rollout module's public API."""

from __future__ import annotations

import dataclasses
import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock, Mock

import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

# Hoisted rather than re-imported inside each test: the module-scoped `importorskip`
# above already guards everything below it.
from lerobot.inference import SyncInferenceEngine, sync  # noqa: E402
from lerobot.processor import make_default_processors, transition_to_prediction  # noqa: E402
from lerobot.rollout import BaseStrategyConfig, status  # noqa: E402
from lerobot.rollout.strategies import BaseStrategy  # noqa: E402
from lerobot.utils.cycle_timer import CycleTimer  # noqa: E402
from tests.interactive_helpers import _FakeEngine, _loop_ctx  # noqa: E402

pytestmark = pytest.mark.dataset

# ---------------------------------------------------------------------------
# Import smoke tests
# ---------------------------------------------------------------------------


def test_rollout_top_level_imports():
    import lerobot.rollout

    for name in lerobot.rollout.__all__:
        assert hasattr(lerobot.rollout, name), f"Missing export: {name}"


def test_inference_submodule_imports():
    import lerobot.inference

    for name in lerobot.inference.__all__:
        assert hasattr(lerobot.inference, name), f"Missing export: {name}"


def test_strategies_submodule_imports():
    import lerobot.rollout.strategies

    for name in lerobot.rollout.strategies.__all__:
        assert hasattr(lerobot.rollout.strategies, name), f"Missing export: {name}"


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


def test_strategy_config_types():
    from lerobot.rollout import (
        BaseStrategyConfig,
        DAggerStrategyConfig,
        EpisodicStrategyConfig,
        HighlightStrategyConfig,
        SentryStrategyConfig,
    )

    assert BaseStrategyConfig().type == "base"
    assert SentryStrategyConfig().type == "sentry"
    assert HighlightStrategyConfig().type == "highlight"
    assert DAggerStrategyConfig().type == "dagger"
    assert EpisodicStrategyConfig().type == "episodic"


def test_dagger_config_invalid_input_device():
    from lerobot.rollout import DAggerStrategyConfig

    with pytest.raises(ValueError, match="input_device must be 'keyboard' or 'pedal'"):
        DAggerStrategyConfig(input_device="joystick")


def test_dagger_config_defaults():
    from lerobot.rollout import DAggerStrategyConfig

    cfg = DAggerStrategyConfig()
    assert cfg.num_episodes is None
    assert cfg.record_autonomous is False
    assert cfg.input_device == "keyboard"


def test_inference_config_types():
    from lerobot.inference import RTCInferenceConfig, SyncInferenceConfig

    assert SyncInferenceConfig().type == "sync"

    rtc = RTCInferenceConfig()
    assert rtc.type == "rtc"
    assert rtc.queue_threshold == 30
    assert rtc.rtc is not None


def test_trained_rtc_retries_chunk_when_measured_delay_exceeds_conditioning():
    from lerobot.inference import trained_overlap_valid

    assert not trained_overlap_valid(conditioned=2, measured=3, maximum=4, has_previous=True)
    assert trained_overlap_valid(conditioned=2, measured=5, maximum=4, has_previous=False)


def test_trained_rtc_bootstraps_first_overlap_with_checkpoint_capacity():
    from lerobot.inference import ExecutionMode, estimate_delay

    assert estimate_delay(0, 1 / 30, ExecutionMode.RTC_TRAINED, 10, available=0) == 0
    assert estimate_delay(0, 1 / 30, ExecutionMode.RTC_TRAINED, 10, available=20) == 10


def test_trained_rtc_discards_chunk_measured_above_checkpoint_support():
    """A latency spike past the trained delay discards the chunk; it must not kill the rollout."""
    from lerobot.inference import trained_overlap_valid

    assert not trained_overlap_valid(conditioned=3, measured=5, maximum=4, has_previous=True)


def test_trained_rtc_clamps_prefix_to_checkpoint_and_queue():
    """Conditioning past the queue tail would hard-inpaint zero padding, so clamp instead."""
    from lerobot.inference import ExecutionMode, estimate_delay

    # Queue tail is the binding limit.
    assert estimate_delay(4 / 30, 1 / 30, ExecutionMode.RTC_TRAINED, 10, available=2) == 2
    # Trained capacity is the binding limit.
    assert estimate_delay(12 / 30, 1 / 30, ExecutionMode.RTC_TRAINED, 10, available=30) == 10
    # Neither binds.
    assert estimate_delay(4 / 30, 1 / 30, ExecutionMode.RTC_TRAINED, 10, available=30) == 4


@pytest.mark.parametrize(
    ("execution_horizon", "queue_threshold", "match"),
    [
        (3, 4, "execution_horizon"),
        (4, 3, "queue_threshold"),
        # Preserve the conservative admission bound on configured prefix capacity.
        (17, 20, "at most"),
    ],
)
def test_trained_rtc_rollout_requires_capacity_for_max_delay(execution_horizon, queue_threshold, match):
    from lerobot.inference import RTCInferenceConfig
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from lerobot.rollout.context import _validate_trained_rtc_rollout_config

    policy_config = SimpleNamespace(type="pi05", rtc_training_max_delay=4, chunk_size=20)
    inference_config = RTCInferenceConfig(
        rtc=RTCConfig(mode="trained", execution_horizon=execution_horizon),
        queue_threshold=queue_threshold,
    )

    with pytest.raises(ValueError, match=match):
        _validate_trained_rtc_rollout_config(policy_config, inference_config)


def test_trained_rtc_rollout_accepts_valid_capacity():
    from lerobot.inference import RTCInferenceConfig
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from lerobot.rollout.context import _validate_trained_rtc_rollout_config

    policy_config = SimpleNamespace(type="pi05", rtc_training_max_delay=4, chunk_size=50)
    inference_config = RTCInferenceConfig(
        rtc=RTCConfig(mode="trained", execution_horizon=10),
        queue_threshold=30,
    )

    _validate_trained_rtc_rollout_config(policy_config, inference_config)


def test_sentry_config_defaults():
    from lerobot.rollout import SentryStrategyConfig

    cfg = SentryStrategyConfig()
    assert cfg.upload_every_n_episodes == 5
    assert cfg.target_video_file_size_mb is None


def test_rollout_config_passes_policy_pretrained_revision(monkeypatch):
    from lerobot.configs import PreTrainedConfig, parser
    from lerobot.rollout import RolloutConfig
    from tests.mocks.mock_robot import MockRobotConfig

    captured = {}

    def fake_from_pretrained(cls, pretrained_name_or_path, **kwargs):
        captured["pretrained_name_or_path"] = pretrained_name_or_path
        captured.update(kwargs)
        return SimpleNamespace(device="cpu", pretrained_revision=kwargs["revision"])

    monkeypatch.setattr(parser, "get_yaml_overrides", lambda _: ["--pretrained_revision=yaml-sha"])
    monkeypatch.setattr(
        sys,
        "argv",
        ["lerobot-rollout", "--policy.path=user/policy", "--policy.pretrained_revision=cli-sha"],
    )
    monkeypatch.setattr(PreTrainedConfig, "from_pretrained", classmethod(fake_from_pretrained))

    cfg = RolloutConfig(robot=MockRobotConfig())

    assert captured["pretrained_name_or_path"] == "user/policy"
    assert captured["revision"] == "cli-sha"
    assert captured["cli_overrides"] == [
        "--pretrained_revision=yaml-sha",
        "--pretrained_revision=cli-sha",
    ]
    assert cfg.policy.pretrained_path == "user/policy"
    assert cfg.policy.pretrained_revision == "cli-sha"


@pytest.mark.parametrize("multiplier", [0, -1])
def test_rollout_config_rejects_a_multiplier_below_one(multiplier):
    from lerobot.rollout import RolloutConfig
    from tests.mocks.mock_robot import MockRobotConfig

    # Validated in __post_init__ ahead of everything else, so the run fails at
    # parse time rather than after the hardware is already connected.
    with pytest.raises(ValueError, match="interpolation_multiplier must be >= 1"):
        RolloutConfig(robot=MockRobotConfig(), interpolation_multiplier=multiplier)


def test_build_rollout_context_rejects_missing_policy() -> None:
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.rollout import RolloutConfig, build_rollout_context
    from tests.mocks.mock_robot import MockRobotConfig

    cfg = RolloutConfig(robot=MockRobotConfig(), policy=ACTConfig(device="cpu"), device="cpu")
    # Exercise the context builder's guard, not RolloutConfig.__post_init__ validation.
    cfg.policy = None

    with pytest.raises(ValueError, match="--policy.path is required for rollout"):
        build_rollout_context(cfg, threading.Event())


@pytest.mark.parametrize(
    ("checkpoint_device", "runtime_device"),
    [
        ("cuda", "cpu"),
        ("mps", "cpu"),
        ("cpu", "cpu"),
        ("cpu", None),
        pytest.param(
            "cpu", "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
        ),
    ],
)
def test_build_rollout_context_uses_resolved_device(
    monkeypatch: pytest.MonkeyPatch, checkpoint_device: str, runtime_device: str | None
) -> None:
    import lerobot.rollout.context as rollout_context
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.processor import (
        DeviceProcessorStep,
        PolicyProcessorPipeline,
        batch_to_transition,
        transition_to_batch,
    )
    from lerobot.rollout import RolloutConfig
    from lerobot.utils.constants import OBS_STATE
    from tests.mocks.mock_robot import MockRobot, MockRobotConfig

    policy_config = ACTConfig(device="cpu", pretrained_path=Path("unused-checkpoint"))
    # Emulate a checkpoint saved on a different host without needing that device locally.
    policy_config.device = checkpoint_device
    robot_config = MockRobotConfig(random_values=False, static_values=[0.0, 0.0, 0.0])
    cfg = RolloutConfig(robot=robot_config, policy=policy_config, device=runtime_device, tf32=None)
    robot = MockRobot(robot_config)
    policy = torch.nn.Linear(3, 3)

    def load_policy(config: ACTConfig) -> torch.nn.Linear:
        # Check at construction time: synchronizing after the load would be too late.
        assert config.device == cfg.device == (runtime_device or checkpoint_device)
        return policy

    def make_processors(
        *, policy_cfg: ACTConfig, preprocessor_overrides: dict[str, dict[str, str]], **kwargs: object
    ) -> tuple[PolicyProcessorPipeline, PolicyProcessorPipeline]:
        assert policy_cfg.device == preprocessor_overrides["device_processor"]["device"]
        processor = PolicyProcessorPipeline(
            steps=[DeviceProcessorStep(device=policy_cfg.device)],
            to_transition=batch_to_transition,
            to_output=transition_to_batch,
        )
        return processor, PolicyProcessorPipeline(steps=[])

    monkeypatch.setattr(rollout_context, "_load_pretrained_policy", load_policy)
    monkeypatch.setattr(rollout_context, "make_pre_post_processors", make_processors)
    monkeypatch.setattr(rollout_context, "make_robot_from_config", lambda _: robot)

    try:
        ctx = rollout_context.build_rollout_context(cfg, threading.Event())
        batch = ctx.policy.preprocessor({OBS_STATE: torch.zeros(1, 3)})
        model_device = next(ctx.policy.policy.parameters()).device
        assert model_device == batch[OBS_STATE].device
        assert model_device.type == torch.device(runtime_device or checkpoint_device).type
        assert policy_config.device == cfg.device
    finally:
        if robot.is_connected:
            robot.disconnect()


@pytest.mark.parametrize("failure_stage", ["engine", "observation"])
def test_local_setup_failure_releases_hardware_and_dataset(monkeypatch, tmp_path, failure_stage):
    import lerobot.rollout.context as rollout_context
    from lerobot.configs.dataset import DatasetRecordConfig
    from lerobot.policies import ACTConfig
    from lerobot.processor import PolicyProcessorPipeline
    from lerobot.rollout import RolloutConfig
    from tests.mocks.mock_robot import MockRobot, MockRobotConfig

    cfg = RolloutConfig(
        robot=MockRobotConfig(random_values=False, static_values=[0.0, 0.0, 0.0]),
        policy=ACTConfig(device="cpu", pretrained_path=Path("unused-checkpoint")),
        device="cpu",
        tf32=None,
    )
    cfg.dataset = DatasetRecordConfig(repo_id="user/rollout_test", single_task="task", root=tmp_path)
    robot = MockRobot(cfg.robot)
    dataset = MagicMock(num_episodes=0, repo_id="user/rollout_test")
    dataset.meta.stats = {}
    failure = RuntimeError("setup failed")

    def make_engine(*args, **kwargs):
        assert not robot.is_connected, "the robot connects after the engine is constructed"
        if failure_stage == "engine":
            raise failure
        return MagicMock()

    if failure_stage == "observation":
        monkeypatch.setattr(robot, "get_observation", MagicMock(side_effect=failure))
    monkeypatch.setattr(rollout_context, "_load_pretrained_policy", lambda _: torch.nn.Linear(3, 3))
    monkeypatch.setattr(rollout_context, "make_robot_from_config", lambda _: robot)
    monkeypatch.setattr(rollout_context, "LeRobotDataset", MagicMock(create=MagicMock(return_value=dataset)))
    monkeypatch.setattr(
        rollout_context,
        "make_pre_post_processors",
        lambda **_: (PolicyProcessorPipeline([]), PolicyProcessorPipeline([])),
    )
    monkeypatch.setattr(rollout_context, "create_inference_engine", make_engine)
    with pytest.raises(RuntimeError) as raised:
        rollout_context.build_rollout_context(cfg, threading.Event())
    assert raised.value is failure
    assert not robot.is_connected
    dataset.finalize.assert_called_once()


def test_load_pretrained_policy_passes_revision(monkeypatch):
    import lerobot.rollout.context as rollout_context

    policy_config = SimpleNamespace(
        type="mock",
        use_peft=False,
        pretrained_path="user/policy",
        pretrained_revision="policy-sha",
    )
    policy_class = MagicMock()
    loaded_policy = MagicMock()
    policy_class.from_pretrained.return_value = loaded_policy
    monkeypatch.setattr(rollout_context, "get_policy_class", lambda _: policy_class)

    policy = rollout_context._load_pretrained_policy(policy_config)

    assert policy is loaded_policy
    policy_class.from_pretrained.assert_called_once_with(
        "user/policy",
        config=policy_config,
        revision="policy-sha",
    )


def test_load_pretrained_policy_use_peft_on_base_model_loads_base(monkeypatch):
    # A `use_peft=True` config pointing at a base model (no adapter_config.json) loads it normally.
    import lerobot.rollout.context as rollout_context

    policy_config = SimpleNamespace(
        type="mock",
        use_peft=True,
        pretrained_path="user/base-policy",
        pretrained_revision="base-sha",
    )
    policy_class = MagicMock()
    monkeypatch.setattr(rollout_context, "get_policy_class", lambda _: policy_class)
    monkeypatch.setattr(rollout_context, "has_peft_adapter_config", lambda *args: False)

    policy = rollout_context._load_pretrained_policy(policy_config)

    assert policy is policy_class.from_pretrained.return_value
    policy_class.from_pretrained.assert_called_once_with(
        "user/base-policy",
        config=policy_config,
        revision="base-sha",
    )


def test_load_pretrained_peft_policy_keeps_adapter_and_base_revisions_separate(monkeypatch):
    import lerobot.rollout.context as rollout_context

    policy_config = SimpleNamespace(
        type="mock",
        use_peft=True,
        pretrained_path="user/adapter",
        pretrained_revision="adapter-sha",
    )
    policy_class = MagicMock()
    base_policy = MagicMock()
    policy_class.from_pretrained.return_value = base_policy
    monkeypatch.setattr(rollout_context, "get_policy_class", lambda _: policy_class)
    # "user/adapter" is a fake repo id: pin the adapter check instead of reaching the Hub.
    monkeypatch.setattr(rollout_context, "has_peft_adapter_config", lambda *args: True)

    peft_config = SimpleNamespace(
        base_model_name_or_path="user/base-policy",
        revision="base-sha",
    )
    peft_config_from_pretrained = MagicMock(return_value=peft_config)
    adapted_policy = MagicMock()
    peft_model_from_pretrained = MagicMock(return_value=adapted_policy)
    require_package = MagicMock()
    monkeypatch.setattr(rollout_context, "require_package", require_package)
    monkeypatch.setattr(
        rollout_context,
        "PeftConfig",
        SimpleNamespace(from_pretrained=peft_config_from_pretrained),
        raising=False,
    )
    monkeypatch.setattr(
        rollout_context,
        "PeftModel",
        SimpleNamespace(from_pretrained=peft_model_from_pretrained),
        raising=False,
    )

    policy = rollout_context._load_pretrained_policy(policy_config)

    assert policy is adapted_policy
    require_package.assert_called_once_with("peft", extra="peft")
    peft_config_from_pretrained.assert_called_once_with("user/adapter", revision="adapter-sha")
    policy_class.from_pretrained.assert_called_once_with(
        pretrained_name_or_path="user/base-policy",
        config=policy_config,
        revision="base-sha",
    )
    peft_model_from_pretrained.assert_called_once_with(
        base_policy,
        "user/adapter",
        config=peft_config,
        revision="adapter-sha",
    )


# ---------------------------------------------------------------------------
# RolloutRingBuffer
# ---------------------------------------------------------------------------


def test_ring_buffer_append_and_eviction():
    from lerobot.rollout.ring_buffer import RolloutRingBuffer

    buf = RolloutRingBuffer(max_seconds=0.5, max_memory_mb=100.0, fps=10.0)
    # max_frames = 5
    for i in range(8):
        buf.append({"val": i})
    assert len(buf) == 5


def test_ring_buffer_drain():
    from lerobot.rollout.ring_buffer import RolloutRingBuffer

    buf = RolloutRingBuffer(max_seconds=1.0, max_memory_mb=100.0, fps=10.0)
    for i in range(3):
        buf.append({"val": i})
    frames = buf.drain()
    assert len(frames) == 3
    assert len(buf) == 0
    assert buf.estimated_bytes == 0


def test_ring_buffer_clear():
    from lerobot.rollout.ring_buffer import RolloutRingBuffer

    buf = RolloutRingBuffer(max_seconds=1.0, max_memory_mb=100.0, fps=10.0)
    buf.append({"val": 1})
    buf.clear()
    assert len(buf) == 0
    assert buf.estimated_bytes == 0


def test_ring_buffer_tensor_bytes():
    from lerobot.rollout.ring_buffer import RolloutRingBuffer

    buf = RolloutRingBuffer(max_seconds=1.0, max_memory_mb=100.0, fps=10.0)
    t = torch.zeros(100, dtype=torch.float32)  # 400 bytes
    buf.append({"tensor": t})
    assert buf.estimated_bytes >= 400


# ---------------------------------------------------------------------------
# ThreadSafeRobot
# ---------------------------------------------------------------------------


def test_thread_safe_robot_delegates():
    from lerobot.rollout.robot_wrapper import ThreadSafeRobot
    from tests.mocks.mock_robot import MockRobot, MockRobotConfig

    robot = MockRobot(MockRobotConfig(n_motors=3))
    robot.connect()
    wrapper = ThreadSafeRobot(robot)

    obs = wrapper.get_observation()
    assert "motor_1.pos" in obs
    assert "motor_2.pos" in obs
    assert "motor_3.pos" in obs

    action = {"motor_1.pos": 0.0, "motor_2.pos": 1.0, "motor_3.pos": 2.0}
    result = wrapper.send_action(action)
    assert result == action

    robot.disconnect()


def test_thread_safe_robot_properties():
    from lerobot.rollout.robot_wrapper import ThreadSafeRobot
    from tests.mocks.mock_robot import MockRobot, MockRobotConfig

    robot = MockRobot(MockRobotConfig(n_motors=3))
    robot.connect()
    wrapper = ThreadSafeRobot(robot)

    assert wrapper.name == "mock_robot"
    assert "motor_1.pos" in wrapper.observation_features
    assert "motor_1.pos" in wrapper.action_features
    assert wrapper.is_connected is True
    assert wrapper.inner is robot

    robot.disconnect()


# ---------------------------------------------------------------------------
# Strategy factory
# ---------------------------------------------------------------------------


def test_create_strategy_dispatches():
    from lerobot.rollout import (
        BaseStrategy,
        BaseStrategyConfig,
        DAggerStrategy,
        DAggerStrategyConfig,
        EpisodicStrategy,
        EpisodicStrategyConfig,
        SentryStrategy,
        SentryStrategyConfig,
        create_strategy,
    )

    assert isinstance(create_strategy(BaseStrategyConfig()), BaseStrategy)
    assert isinstance(create_strategy(SentryStrategyConfig()), SentryStrategy)
    assert isinstance(create_strategy(DAggerStrategyConfig()), DAggerStrategy)
    assert isinstance(create_strategy(EpisodicStrategyConfig()), EpisodicStrategy)


def test_create_strategy_unknown_raises():
    from lerobot.rollout import RolloutStrategyConfig, create_strategy

    # Registered config, but no ``BogusStrategy`` class importable next to it.
    @RolloutStrategyConfig.register_subclass("bogus")
    @dataclasses.dataclass
    class BogusStrategyConfig(RolloutStrategyConfig):
        pass

    try:
        with pytest.raises(ValueError, match="Could not locate device class 'BogusStrategy'"):
            create_strategy(BogusStrategyConfig())
    finally:
        RolloutStrategyConfig.get_known_choices().pop("bogus")


# ---------------------------------------------------------------------------
# Strategy capability declarations (what a third-party strategy relies on)
# ---------------------------------------------------------------------------


def test_rollout_config_enforces_strategy_declarations():
    from lerobot.configs.dataset import DatasetRecordConfig
    from lerobot.rollout import BaseStrategyConfig, DAggerStrategyConfig, RolloutConfig, RolloutStrategyConfig
    from tests.mocks.mock_robot import MockRobotConfig
    from tests.mocks.mock_teleop import MockTeleopConfig

    @RolloutStrategyConfig.register_subclass("test_recorder")
    @dataclasses.dataclass
    class RecorderConfig(RolloutStrategyConfig):
        dataset_mode: ClassVar[str] = "required"
        requires_teleop: ClassVar[bool] = True

        def requires_streaming_encoding(self) -> bool:
            return True

    def make(**kwargs):
        return RolloutConfig(robot=MockRobotConfig(), policy=SimpleNamespace(device="cpu"), **kwargs)

    dataset = DatasetRecordConfig(repo_id="user/rollout_test")
    try:
        with pytest.raises(ValueError, match="test_recorder strategy requires --teleop.type"):
            make(strategy=RecorderConfig(), dataset=dataset)
        with pytest.raises(ValueError, match="test_recorder strategy requires --dataset.repo_id"):
            make(strategy=RecorderConfig(), teleop=MockTeleopConfig())
        with pytest.raises(ValueError, match="--dataset.repo_id must be set"):
            make(strategy=RecorderConfig(), teleop=MockTeleopConfig(), dataset=DatasetRecordConfig())
        with pytest.raises(ValueError, match="base strategy does not record data"):
            make(strategy=BaseStrategyConfig(), dataset=dataset)

        cfg = make(strategy=RecorderConfig(), teleop=MockTeleopConfig(), dataset=dataset)
        assert cfg.dataset.streaming_encoding is True
        # One frame is recorded per control cycle, so the dataset runs at --fps.
        with pytest.raises(ValueError, match="pass --dataset.fps=50"):
            make(
                strategy=RecorderConfig(),
                teleop=MockTeleopConfig(),
                dataset=DatasetRecordConfig(repo_id="user/rollout_test"),
                fps=50,
            )
        # A resumed dataset keeps its own rate, so --dataset.fps is not compared.
        make(
            strategy=RecorderConfig(),
            teleop=MockTeleopConfig(),
            dataset=DatasetRecordConfig(repo_id="user/rollout_test"),
            fps=50,
            resume=True,
        )

        # requires_streaming_encoding() is a method so it can depend on the config's fields.
        dagger = make(
            strategy=DAggerStrategyConfig(record_autonomous=False),
            teleop=MockTeleopConfig(),
            dataset=DatasetRecordConfig(repo_id="user/rollout_test"),
        )
        assert dagger.dataset.streaming_encoding is False
    finally:
        RolloutStrategyConfig.get_known_choices().pop("test_recorder")


def test_resumed_dataset_must_record_at_fps(monkeypatch):
    from lerobot.configs.dataset import DatasetRecordConfig
    from lerobot.rollout import context

    finalized = []
    dataset = SimpleNamespace(fps=15, finalize=lambda: finalized.append(True))
    monkeypatch.setattr(context.LeRobotDataset, "resume", lambda *args, **kwargs: dataset)
    cfg = SimpleNamespace(
        dataset=DatasetRecordConfig(repo_id="user/rollout_test"),
        resume=True,
        fps=30,
        strategy=SimpleNamespace(extra_dataset_features=dict),
    )
    with pytest.raises(ValueError, match="pass --fps=15"):
        context._build_rollout_dataset(cfg, SimpleNamespace(), {})
    # The resumed dataset's writers are closed, since setup cleanup never sees it.
    assert finalized


def test_setup_defaults_to_starting_the_engine():
    from lerobot.rollout import BaseStrategyConfig, RolloutStrategy

    class MinimalStrategy(RolloutStrategy):
        def run(self, ctx):
            pass

        def teardown(self, ctx):
            pass

    engine = MagicMock()
    ctx = SimpleNamespace(
        runtime=SimpleNamespace(
            cfg=SimpleNamespace(
                interpolation_multiplier=2, interactive=False, status_interval_s=5, device="cpu"
            )
        ),
        policy=SimpleNamespace(inference=engine),
    )
    strategy = MinimalStrategy(BaseStrategyConfig())

    strategy.setup(ctx)

    assert strategy._engine is engine
    assert strategy._interpolator.multiplier == 2
    engine.start.assert_called_once()


# ---------------------------------------------------------------------------
# Inference factory
# ---------------------------------------------------------------------------


def test_create_inference_engine_sync():
    from lerobot.inference import SyncInferenceConfig, SyncInferenceEngine, create_inference_engine

    engine = create_inference_engine(
        SyncInferenceConfig(),
        policy=MagicMock(),
        preprocessor=MagicMock(),
        postprocessor=MagicMock(),
        robot_wrapper=MagicMock(robot_type="mock"),
        dataset_features={},
        ordered_action_keys=["k"],
        task="test",
        fps=30.0,
        device="cpu",
    )
    assert isinstance(engine, SyncInferenceEngine)


def test_create_inference_engine_remote_explains_session_construction():
    from lerobot.inference import RemoteInferenceConfig, create_inference_engine

    config = RemoteInferenceConfig(deployment="test", semantics="radians-v1")
    with pytest.raises(ValueError, match="connected RemoteClient; use build_rollout_context"):
        create_inference_engine(
            config,
            policy=MagicMock(),
            preprocessor=MagicMock(),
            postprocessor=MagicMock(),
            robot_wrapper=MagicMock(),
            dataset_features={},
            ordered_action_keys=[],
            task="test",
            fps=30.0,
            device="cpu",
        )


# ---------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------


def test_align_to_checkpoint_order_reorders_motors_and_preserves_cameras(caplog):
    from lerobot.rollout.context import _align_to_checkpoint_order
    from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

    features = {
        "wrist_camera": (480, 640, 3),
        "joint_b.pos": float,
        "joint_a.pos": float,
    }

    aligned = _align_to_checkpoint_order(features, ["joint_a.pos", "joint_b.pos"], what="state")

    assert list(aligned) == ["joint_a.pos", "joint_b.pos", "wrist_camera"]
    assert aligned["wrist_camera"] == (480, 640, 3)
    assert "reordering state" in caplog.text

    dataset_features = hw_to_dataset_features(aligned, "observation")
    frame = build_dataset_frame(
        dataset_features,
        {"joint_a.pos": 1.0, "joint_b.pos": 2.0, "wrist_camera": object()},
        "observation",
    )
    assert frame["observation.state"].tolist() == [1.0, 2.0]


def test_align_to_checkpoint_order_aligns_the_action_side_by_the_same_rule(caplog):
    """One primitive serves both sides; the action dict simply has no camera entries."""
    from lerobot.rollout.context import _align_to_checkpoint_order

    features = {"joint_b.pos": float, "joint_a.pos": float}

    aligned = _align_to_checkpoint_order(features, ["joint_a.pos", "joint_b.pos"], what="action")

    assert list(aligned) == ["joint_a.pos", "joint_b.pos"]
    assert "reordering action" in caplog.text


@pytest.mark.parametrize("what", ["state", "action"])
@pytest.mark.parametrize(
    "policy_action_names",
    [
        None,
        ["joint_b.pos", "joint_a.pos"],  # already in this order
        ["joint_a.pos"],  # subset
        ["joint_a.pos", "gripper.pos"],  # different set
    ],
)
def test_align_to_checkpoint_order_is_noop_without_an_exact_name_match(policy_action_names, what):
    """A set mismatch means the two describe different things: keep the robot's own order."""
    from lerobot.rollout.context import _align_to_checkpoint_order

    features = {
        "joint_b.pos": float,
        "joint_a.pos": float,
        "wrist_camera": (480, 640, 3),
    }

    aligned = _align_to_checkpoint_order(features, policy_action_names, what=what)

    assert aligned is features
    assert list(aligned) == ["joint_b.pos", "joint_a.pos", "wrist_camera"]


def test_assert_state_matches_action_order_rejects_a_permutation():
    """A permuted state layout must fail at context-build time."""
    from lerobot.rollout.context import _assert_state_matches_action_order

    dataset_features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["b.pos", "a.pos"]},
    }

    with pytest.raises(ValueError, match="is a permutation of the action dispatch order"):
        _assert_state_matches_action_order(dataset_features, ["a.pos", "b.pos"])


@pytest.mark.parametrize(
    ("state_names", "ordered_action_keys"),
    [
        (["a.pos", "b.pos"], ["a.pos", "b.pos"]),  # aligned
        (["a.pos", "b.pos", "x.vel"], ["a.pos", "b.pos"]),  # extra state channel
        (["a.pos"], ["a.pos", "base.vel"]),  # policy commands a base the state omits
    ],
)
def test_assert_state_matches_action_order_allows_non_permutations(state_names, ordered_action_keys):
    """Differing *sets* are legitimate: extra state channels, an uncommanded base."""
    from lerobot.rollout.context import _assert_state_matches_action_order

    dataset_features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(state_names),),
            "names": state_names,
        },
    }

    _assert_state_matches_action_order(dataset_features, ordered_action_keys)


def test_assert_state_matches_action_order_tolerates_missing_state():
    """A vision-only policy has no state to check."""
    from lerobot.rollout.context import _assert_state_matches_action_order

    _assert_state_matches_action_order({}, ["a.pos"])
    _assert_state_matches_action_order({"observation.state": {"names": ["a.pos"]}}, [])


def test_estimate_max_episode_seconds_no_video():
    from lerobot.rollout.strategies import estimate_max_episode_seconds

    assert estimate_max_episode_seconds({}, fps=30.0) == 300.0


def test_estimate_max_episode_seconds_with_video():
    from lerobot.rollout.strategies import estimate_max_episode_seconds

    features = {"cam": {"dtype": "video", "shape": (480, 640, 3)}}
    result = estimate_max_episode_seconds(features, fps=30.0)
    assert result > 0
    # With a real camera, duration should differ from the fallback
    assert result != 300.0


def test_safe_push_to_hub():
    from lerobot.rollout.strategies import safe_push_to_hub

    ds = MagicMock()
    ds.num_episodes = 0
    assert safe_push_to_hub(ds) is False
    ds.push_to_hub.assert_not_called()

    ds.num_episodes = 5
    assert safe_push_to_hub(ds, tags=["test"]) is True
    ds.push_to_hub.assert_called_once_with(tags=["test"], private=False)


# ---------------------------------------------------------------------------
# DAgger state machine
# ---------------------------------------------------------------------------


def test_dagger_full_transition_cycle():
    from lerobot.rollout.strategies import DAggerEvents, DAggerPhase

    events = DAggerEvents()
    assert events.phase == DAggerPhase.AUTONOMOUS

    # AUTONOMOUS -> PAUSED
    events.request_transition("pause_resume")
    old, new = events.consume_transition()
    assert (old, new) == (DAggerPhase.AUTONOMOUS, DAggerPhase.PAUSED)

    # PAUSED -> CORRECTING
    events.request_transition("correction")
    old, new = events.consume_transition()
    assert (old, new) == (DAggerPhase.PAUSED, DAggerPhase.CORRECTING)

    # CORRECTING -> PAUSED
    events.request_transition("correction")
    old, new = events.consume_transition()
    assert (old, new) == (DAggerPhase.CORRECTING, DAggerPhase.PAUSED)

    # PAUSED -> AUTONOMOUS
    events.request_transition("pause_resume")
    old, new = events.consume_transition()
    assert (old, new) == (DAggerPhase.PAUSED, DAggerPhase.AUTONOMOUS)


def test_dagger_invalid_transition_ignored():
    from lerobot.rollout.strategies import DAggerEvents, DAggerPhase

    events = DAggerEvents()
    events.request_transition("correction")  # Not valid from AUTONOMOUS
    assert events.consume_transition() is None
    assert events.phase == DAggerPhase.AUTONOMOUS


def test_dagger_events_reset():
    from lerobot.rollout.strategies import DAggerEvents, DAggerPhase

    events = DAggerEvents()
    events.request_transition("pause_resume")
    events.consume_transition()  # -> PAUSED
    events.upload_requested.set()
    events.reset()
    assert events.phase == DAggerPhase.AUTONOMOUS
    assert not events.upload_requested.is_set()


# ---------------------------------------------------------------------------
# Context dataclass
# ---------------------------------------------------------------------------


def test_rollout_context_fields():
    from lerobot.rollout import RolloutContext

    field_names = {f.name for f in dataclasses.fields(RolloutContext)}
    assert field_names == {"runtime", "hardware", "policy", "processors", "data"}


# ---------------------------------------------------------------------------
# Cadence pacing through the strategies
#
# The timer's own contract lives in tests/utils/test_cycle_timer.py; these check
# how the strategies drive it.  `clock` comes from tests/fixtures/cadence.py.
# ---------------------------------------------------------------------------

_TIMER_LOGGER = "lerobot.utils.cycle_timer"


def _timer_warnings(caplog):
    return [r for r in caplog.records if r.levelno >= logging.WARNING and r.name == _TIMER_LOGGER]


def _info_messages(caplog):
    """INFO messages from the timer only (i.e. the cadence reports)."""
    return [r.getMessage() for r in caplog.records if r.levelno == logging.INFO and r.name == _TIMER_LOGGER]


def test_handle_warmup_paces_then_flushes_and_exempts_the_reprimed_group(caplog, clock):
    from lerobot.rollout import BaseStrategyConfig
    from lerobot.rollout.strategies import BaseStrategy
    from lerobot.utils.action_interpolator import ActionInterpolator

    # Warm-up ticks are paced through the timer, and the flush resets the
    # interpolator — which then re-primes over two consecutive inference ticks,
    # exactly like loop start-up.  The group spanning them legitimately exceeds
    # budget, so `timer.restart()` must re-arm the start-up exemption; without it
    # every torch.compile run would warn once right after warm-up.
    fps, multiplier = 20.0, 2  # 25 ms slots, 50 ms cycle budget
    engine = MagicMock(ready=False, failed=False)
    strategy = BaseStrategy(BaseStrategyConfig())
    strategy._engine = engine
    strategy._interpolator = ActionInterpolator(multiplier=multiplier)
    timer = CycleTimer(fps, multiplier)

    with caplog.at_level(logging.WARNING, logger=_TIMER_LOGGER):
        # Two slow warm-up ticks close one over-budget group (80 ms > 50 ms).
        for _ in range(2):
            timer.tick(new_cycle=True)
            clock.advance(0.04)
            assert strategy._handle_warmup(True, timer) is True

        engine.ready = True
        timer.tick(new_cycle=True)
        assert strategy._handle_warmup(True, timer) is False

        # Stale warm-up state is discarded and the engine is put back to work.
        engine.reset.assert_called_once()
        engine.resume.assert_called_once()
        assert strategy._warmup_flushed
        assert strategy._interpolator.needs_new_action()

        # The two re-priming inference ticks that follow are also over budget.
        clock.advance(0.04)
        timer.wait()
        timer.tick(new_cycle=True)
        clock.advance(0.04)
        timer.wait()

    assert not _timer_warnings(caplog), [r.getMessage() for r in _timer_warnings(caplog)]

    # A subsequent over-budget group is still reported — the exemption is armed
    # once per restart, not switched off.
    with caplog.at_level(logging.WARNING, logger=_TIMER_LOGGER):
        for _ in range(2):
            timer.tick(new_cycle=True)
            clock.advance(0.04)
            timer.wait()
    assert len(_timer_warnings(caplog)) == 1


# ---------------------------------------------------------------------------
# Recording cadence with interpolation
# ---------------------------------------------------------------------------


_LOOP_FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (1,), "names": ["m.pos"]},
    "action": {"dtype": "float32", "shape": (1,), "names": ["m.pos"]},
}


def _make_loop_ctx(fps: float, multiplier: int, num_ticks: int, on_tick=None):
    """Build a mocked RolloutContext-alike for driving a strategy loop.

    The robot's ``get_observation`` sets the shutdown event on the
    *num_ticks*-th call, so the loop runs exactly *num_ticks* full ticks, and
    invokes *on_tick* with the 1-based tick index so tests can inject events
    (keypresses, phase changes) at a chosen tick.

    The engine yields a strictly increasing action per policy call, so an
    interpolated command (a midpoint, ``x.5``) is distinguishable from the
    policy's own end-point action (a whole number) in the recorded frames.
    """
    shutdown_event = threading.Event()
    cfg = SimpleNamespace(
        fps=fps,
        interpolation_multiplier=multiplier,
        duration=0.0,
        dataset=SimpleNamespace(single_task="task"),
        task="task",
        play_sounds=False,
        display_data=False,
        display_mode="rerun",
        display_compressed_images=False,
        display_ip=None,
        display_port=None,
        use_torch_compile=False,
    )
    robot = MagicMock()
    calls = {"n": 0}

    def _get_observation():
        calls["n"] += 1
        if on_tick is not None:
            on_tick(calls["n"])
        if calls["n"] >= num_ticks:
            shutdown_event.set()
        return {"m.pos": float(calls["n"])}

    robot.get_observation.side_effect = _get_observation
    engine = MagicMock()
    engine.dispatched_task = "task"
    actions = {"n": 0}

    def _get_action(_obs_frame):
        actions["n"] += 1
        return torch.tensor([float(actions["n"])])

    engine.get_action.side_effect = _get_action
    dataset = MagicMock()
    dataset.num_episodes = 0
    # A real (non-existent) path so VideoEncodingManager's image-dir cleanup no-ops.
    dataset.root = Path("/nonexistent-lerobot-rollout-test")
    ctx = SimpleNamespace(
        runtime=SimpleNamespace(cfg=cfg, shutdown_event=shutdown_event, cadence_report=None),
        hardware=SimpleNamespace(robot_wrapper=robot, teleop=MagicMock(), initial_position=None),
        processors=SimpleNamespace(
            robot_observation_processor=MagicMock(side_effect=lambda obs: obs),
            robot_action_processor=lambda pair: pair[0],
            teleop_action_processor=make_default_processors()[0],
        ),
        policy=SimpleNamespace(inference=engine),
        data=SimpleNamespace(dataset=dataset, dataset_features=_LOOP_FEATURES, ordered_action_keys=["m.pos"]),
    )
    return ctx, dataset


def _recorded_actions(dataset) -> list[float]:
    """Action values of the frames handed to ``dataset.add_frame``."""
    return [call.args[0]["action"][0] for call in dataset.add_frame.call_args_list]


def _make_sentry(ctx, multiplier: int):
    from lerobot.rollout import SentryStrategyConfig
    from lerobot.rollout.strategies import SentryStrategy
    from lerobot.utils.action_interpolator import ActionInterpolator

    strategy = SentryStrategy(SentryStrategyConfig())
    strategy._engine = ctx.policy.inference
    strategy._interpolator = ActionInterpolator(multiplier=multiplier)
    strategy._episode_duration_s = 1e9
    return strategy


def test_sentry_records_once_per_interpolation_cycle():
    ctx, dataset = _make_loop_ctx(fps=200.0, multiplier=2, num_ticks=8)

    _make_sentry(ctx, 2).run(ctx)

    # 8 ticks at fps × 2 → 4 recorded frames at the base fps cadence, each
    # carrying the policy's own action rather than an interpolated midpoint.
    assert dataset.add_frame.call_count == 4
    assert _recorded_actions(dataset) == [1.0, 2.0, 3.0, 4.0]


def test_sentry_runs_inference_once_per_cycle_and_reuses_processed_observation():
    ctx, dataset = _make_loop_ctx(fps=200.0, multiplier=2, num_ticks=8)

    _make_sentry(ctx, 2).run(ctx)

    # The interpolator's startup buffer holds one action, so a fresh action is
    # pulled on ticks 1, 2, 4, 6 and 8 — five policy ticks across eight ticks,
    # never once per tick.
    engine = ctx.policy.inference
    assert engine.get_action.call_count == 5
    assert engine.notify_observation.call_count == 5
    # The observation processor is the expensive step gated to policy ticks;
    # interpolated ticks reuse the cached result.
    assert ctx.processors.robot_observation_processor.call_count == 5
    # ...while the raw observation is still refreshed every tick for the
    # action processors.
    assert ctx.hardware.robot_wrapper.get_observation.call_count == 8


def test_sentry_records_every_tick_at_default_multiplier():
    ctx, dataset = _make_loop_ctx(fps=200.0, multiplier=1, num_ticks=4)

    _make_sentry(ctx, 1).run(ctx)

    # multiplier=1 (the default): every tick is a full cycle and records.
    assert dataset.add_frame.call_count == 4
    assert _recorded_actions(dataset) == [1.0, 2.0, 3.0, 4.0]


def test_highlight_buffers_once_per_interpolation_cycle():
    from lerobot.rollout import HighlightStrategyConfig
    from lerobot.rollout.ring_buffer import RolloutRingBuffer
    from lerobot.rollout.strategies import HighlightStrategy
    from lerobot.utils.action_interpolator import ActionInterpolator

    ctx, dataset = _make_loop_ctx(fps=200.0, multiplier=2, num_ticks=8)
    strategy = HighlightStrategy(HighlightStrategyConfig())
    strategy._engine = ctx.policy.inference
    strategy._interpolator = ActionInterpolator(multiplier=2)
    strategy._ring = RolloutRingBuffer(max_seconds=10.0, max_memory_mb=64, fps=200.0)

    strategy.run(ctx)

    # Without a save request every recorded frame lands in the ring buffer,
    # once per interpolation cycle.
    assert len(strategy._ring) == 4
    assert dataset.add_frame.call_count == 0


def test_highlight_save_toggle_starts_and_ends_live_recording(caplog):
    from lerobot.rollout import HighlightStrategyConfig
    from lerobot.rollout.ring_buffer import RolloutRingBuffer
    from lerobot.rollout.strategies import HighlightStrategy
    from lerobot.utils.action_interpolator import ActionInterpolator

    strategy = HighlightStrategy(HighlightStrategyConfig())

    # First keypress lands on tick 2, so the record tick that follows it
    # (tick 3) flushes the ring and starts live recording; the second lands on
    # tick 6, so tick 7 closes the episode.
    def on_tick(n):
        if n in (2, 6):
            strategy._save_requested.set()

    ctx, dataset = _make_loop_ctx(fps=200.0, multiplier=2, num_ticks=8, on_tick=on_tick)
    strategy._engine = ctx.policy.inference
    strategy._interpolator = ActionInterpolator(multiplier=2)
    strategy._ring = RolloutRingBuffer(max_seconds=10.0, max_memory_mb=64, fps=200.0)

    with caplog.at_level(logging.INFO, logger=_TIMER_LOGGER):
        strategy.run(ctx)

    # Record ticks are 1, 3, 5, 7.  Tick 1 buffers into the ring; tick 3 drains
    # that buffered frame into the dataset — the whole point of the strategy —
    # and starts live recording, so its own frame follows; tick 5 records live;
    # tick 7 closes the episode with its frame added exactly once.
    assert _recorded_actions(dataset) == [1.0, 2.0, 3.0, 4.0]
    assert dataset.save_episode.call_count == 1
    assert not strategy._recording_live.is_set()
    assert len(strategy._ring) == 0
    # Closing the episode also reports its cadence, and the run block follows.
    messages = _info_messages(caplog)
    assert len(messages) == 3
    assert messages[0].startswith("Cadence (episode 0):")
    assert messages[1].startswith("Cadence (final episode):")
    assert messages[2].startswith("Cadence summary — whole run, 2 episodes")


def test_episodic_records_once_per_interpolation_cycle():
    from lerobot.rollout import EpisodicStrategyConfig
    from lerobot.rollout.strategies import EpisodicStrategy
    from lerobot.utils.action_interpolator import ActionInterpolator

    ctx, dataset = _make_loop_ctx(fps=200.0, multiplier=2, num_ticks=8)
    strategy = EpisodicStrategy(EpisodicStrategyConfig())
    strategy._engine = ctx.policy.inference
    strategy._interpolator = ActionInterpolator(multiplier=2)

    strategy._policy_loop(
        ctx=ctx,
        robot=ctx.hardware.robot_wrapper,
        events={"exit_early": False},
        features=_LOOP_FEATURES,
        timer=CycleTimer(200.0, 2),
        control_time_s=10.0,
        dataset=dataset,
    )

    assert dataset.add_frame.call_count == 4
    assert _recorded_actions(dataset) == [1.0, 2.0, 3.0, 4.0]


def test_episodic_episode_ends_with_the_sim_episode():
    from unittest.mock import PropertyMock

    from lerobot.robots.sim_robot import SimRobot
    from lerobot.rollout import EpisodicStrategyConfig
    from lerobot.rollout.strategies import EpisodicStrategy
    from lerobot.utils.action_interpolator import ActionInterpolator

    ctx, dataset = _make_loop_ctx(fps=200.0, multiplier=1, num_ticks=8)
    # The sim robot's episode ends at the third action, before the loop's own time is up.
    sim_robot = MagicMock(spec=SimRobot)
    type(sim_robot).episode_ended = PropertyMock(side_effect=[False, False, True])
    ctx.hardware.robot_wrapper.inner = sim_robot
    strategy = EpisodicStrategy(EpisodicStrategyConfig())
    strategy._engine = ctx.policy.inference
    strategy._interpolator = ActionInterpolator(multiplier=1)

    strategy._policy_loop(
        ctx=ctx,
        robot=ctx.hardware.robot_wrapper,
        events={"exit_early": False},
        features=_LOOP_FEATURES,
        timer=CycleTimer(200.0, 1),
        control_time_s=10.0,
        dataset=dataset,
    )

    assert _recorded_actions(dataset) == [1.0, 2.0, 3.0]


def test_dagger_continuous_records_once_per_interpolation_cycle():
    from lerobot.rollout import DAggerStrategyConfig
    from lerobot.rollout.strategies import DAggerStrategy
    from lerobot.utils.action_interpolator import ActionInterpolator

    ctx, dataset = _make_loop_ctx(fps=200.0, multiplier=2, num_ticks=8)
    strategy = DAggerStrategy(DAggerStrategyConfig(record_autonomous=True, num_episodes=1))
    strategy._engine = ctx.policy.inference
    strategy._interpolator = ActionInterpolator(multiplier=2)
    strategy._episode_duration_s = 1e9

    strategy._run_continuous(ctx)

    assert dataset.add_frame.call_count == 4
    assert _recorded_actions(dataset) == [1.0, 2.0, 3.0, 4.0]
    for call in dataset.add_frame.call_args_list:
        assert call.args[0]["intervention"].item() is False


@pytest.mark.parametrize("correction_ticks", [1, 2, 3])
def test_dagger_records_policy_actions_after_a_correction_of_any_length(correction_ticks):
    from lerobot.rollout import DAggerStrategyConfig
    from lerobot.rollout.strategies import DAggerStrategy
    from lerobot.utils.action_interpolator import ActionInterpolator

    # Returning to AUTONOMOUS resets the interpolator, restarting its cycle.
    # The record phase has to restart with it: an odd-length correction
    # otherwise flips the parity, and every later autonomous frame stores the
    # interpolated midpoint (x.5) instead of the policy's own action.
    strategy = DAggerStrategy(
        DAggerStrategyConfig(record_autonomous=True, num_episodes=1, smooth_handover=False)
    )
    first_correcting = 8
    last_correcting = first_correcting + correction_ticks - 1
    schedule = {
        6: "pause_resume",  # -> PAUSED
        7: "correction",  # -> CORRECTING
        last_correcting: "correction",  # -> PAUSED
        last_correcting + 1: "pause_resume",  # -> AUTONOMOUS (interpolator reset)
    }

    def on_tick(n):
        if (event := schedule.get(n)) is not None:
            strategy._events.request_transition(event)

    ctx, dataset = _make_loop_ctx(fps=200.0, multiplier=2, num_ticks=last_correcting + 10, on_tick=on_tick)
    ctx.hardware.teleop.get_action.return_value = {"m.pos": 0.0}
    strategy._engine = ctx.policy.inference
    strategy._interpolator = ActionInterpolator(multiplier=2)
    strategy._episode_duration_s = 1e9

    strategy._run_continuous(ctx)

    autonomous = [
        call.args[0]["action"][0]
        for call in dataset.add_frame.call_args_list
        if not call.args[0]["intervention"].item()
    ]
    assert autonomous, "expected autonomous frames before and after the correction"
    assert all(float(a).is_integer() for a in autonomous), autonomous


def test_dagger_correction_frames_keep_the_cycle_cadence_and_are_tagged():
    from lerobot.rollout import DAggerStrategyConfig
    from lerobot.rollout.strategies import DAggerStrategy
    from lerobot.utils.action_interpolator import ActionInterpolator

    strategy = DAggerStrategy(
        DAggerStrategyConfig(record_autonomous=True, num_episodes=1, smooth_handover=False)
    )

    # Transitions are consumed at the top of the tick after they are requested,
    # so the loop is AUTONOMOUS for ticks 1-2, PAUSED on tick 3, then CORRECTING.
    def on_tick(n):
        if n == 2:
            strategy._events.request_transition("pause_resume")
        elif n == 3:
            strategy._events.request_transition("correction")

    ctx, dataset = _make_loop_ctx(fps=200.0, multiplier=2, num_ticks=8, on_tick=on_tick)
    ctx.hardware.teleop.get_action.return_value = {"m.pos": 42.0}
    strategy._engine = ctx.policy.inference
    strategy._interpolator = ActionInterpolator(multiplier=2)
    strategy._episode_duration_s = 1e9

    strategy._run_continuous(ctx)

    # Human-driven frames are recorded on the same one-per-cycle cadence as
    # autonomous ones, carry the teleop action, and are tagged as interventions.
    tags = [call.args[0]["intervention"].item() for call in dataset.add_frame.call_args_list]
    assert tags == [False, True, True, True]
    assert _recorded_actions(dataset) == [1.0, 42.0, 42.0, 42.0]


# ---------------------------------------------------------------------------
# Cadence summaries through the real strategy loops
# ---------------------------------------------------------------------------


def test_base_strategy_reports_the_run_summary_when_the_loop_ends(caplog):
    from lerobot.rollout import BaseStrategyConfig
    from lerobot.rollout.strategies import BaseStrategy
    from lerobot.utils.action_interpolator import ActionInterpolator

    ctx, _ = _make_loop_ctx(fps=200.0, multiplier=2, num_ticks=8)
    strategy = BaseStrategy(BaseStrategyConfig())
    strategy._engine = ctx.policy.inference
    strategy._interpolator = ActionInterpolator(multiplier=2)

    with caplog.at_level(logging.INFO, logger=_TIMER_LOGGER):
        strategy.run(ctx)

    (summary,) = _info_messages(caplog)
    # Base records nothing, so there are no episode boundaries: one block covering
    # the whole run, and it names the loop-body steps the strategy wrapped.
    assert summary.startswith("Cadence summary — whole run ·")
    for step in ("observe", "process_obs", "infer", "send", "telemetry"):
        assert step in summary, step
    assert "record" not in summary


def test_base_strategy_reports_the_run_summary_even_when_the_loop_raises(caplog):
    from lerobot.rollout import BaseStrategyConfig
    from lerobot.rollout.strategies import BaseStrategy
    from lerobot.utils.action_interpolator import ActionInterpolator

    # The summary lives in a `finally` precisely so a dying camera, a duration
    # limit and a KeyboardInterrupt all still report what the loop achieved.
    ctx, _ = _make_loop_ctx(fps=200.0, multiplier=1, num_ticks=8)
    ctx.hardware.robot_wrapper.get_observation.side_effect = [
        {"m.pos": 1.0},
        RuntimeError("camera died"),
    ]
    strategy = BaseStrategy(BaseStrategyConfig())
    strategy._engine = ctx.policy.inference
    strategy._interpolator = ActionInterpolator(multiplier=1)

    with caplog.at_level(logging.INFO, logger=_TIMER_LOGGER), pytest.raises(RuntimeError, match="camera"):
        strategy.run(ctx)

    (summary,) = _info_messages(caplog)
    assert summary.startswith("Cadence summary —")


def test_starved_engine_is_counted_through_the_real_dispatch_path(caplog):
    from lerobot.rollout import BaseStrategyConfig
    from lerobot.rollout.strategies import BaseStrategy
    from lerobot.utils.action_interpolator import ActionInterpolator

    # An async backend with an empty queue yields no action, so the tick commands
    # nothing and records nothing.  The dataset cannot show that gap — frame
    # timestamps are synthesised from the frame index — so the count in the
    # summary is the only signal a user gets.
    ctx, dataset = _make_loop_ctx(fps=200.0, multiplier=1, num_ticks=4)
    ctx.policy.inference.get_action.side_effect = lambda _obs_frame: None
    strategy = BaseStrategy(BaseStrategyConfig())
    strategy._engine = ctx.policy.inference
    strategy._interpolator = ActionInterpolator(multiplier=1)

    with caplog.at_level(logging.INFO, logger=_TIMER_LOGGER):
        strategy.run(ctx)

    (summary,) = _info_messages(caplog)
    assert "ticks with no action to send (inference engine starved): 4" in summary
    assert ctx.hardware.robot_wrapper.send_action.call_count == 0
    assert dataset.add_frame.call_count == 0


def test_base_strategy_starts_the_next_sim_episode_with_fresh_policy_state():
    import itertools
    from unittest.mock import PropertyMock

    from lerobot.robots.sim_robot import SimRobot
    from lerobot.rollout import BaseStrategyConfig
    from lerobot.rollout.strategies import BaseStrategy
    from lerobot.utils.action_interpolator import ActionInterpolator

    ctx, _ = _make_loop_ctx(fps=200.0, multiplier=1, num_ticks=4)
    # The sim robot's episode ends at the second action.
    sim_robot = MagicMock(spec=SimRobot)
    type(sim_robot).episode_ended = PropertyMock(
        side_effect=itertools.chain([False, True], itertools.repeat(False))
    )
    ctx.hardware.robot_wrapper.inner = sim_robot
    strategy = BaseStrategy(BaseStrategyConfig())
    strategy._engine = ctx.policy.inference
    strategy._interpolator = ActionInterpolator(multiplier=1)

    strategy.run(ctx)

    sim_robot.start_episode.assert_called_once_with()
    ctx.policy.inference.reset.assert_called_once_with()
    assert ctx.hardware.robot_wrapper.send_action.call_count == 4


def test_episodic_run_reports_a_summary_per_episode_and_for_the_run(caplog, clock):
    from lerobot.rollout import EpisodicStrategyConfig
    from lerobot.rollout.strategies import EpisodicStrategy
    from lerobot.utils.action_interpolator import ActionInterpolator

    # Episodic owns one timer across the whole session (episodes used to get a
    # fresh one each), so this also covers the `restart()` that keeps a
    # re-primed interpolator from being reported as a slow episode.
    # Use the virtual clock so the no-warning assertion below is independent of
    # scheduler delays on a loaded CI runner.
    ctx, dataset = _make_loop_ctx(fps=200.0, multiplier=2, num_ticks=8)
    ctx.runtime.cfg.dataset = SimpleNamespace(
        single_task="task",
        episode_time_s=10.0,
        reset_time_s=0.0,
        num_episodes=1,
        push_to_hub=False,
        tags=None,
        private=False,
    )
    strategy = EpisodicStrategy(EpisodicStrategyConfig())
    strategy._engine = ctx.policy.inference
    strategy._interpolator = ActionInterpolator(multiplier=2)
    strategy._events = {"stop_recording": False, "exit_early": False, "rerecord_episode": False}

    with caplog.at_level(logging.INFO, logger=_TIMER_LOGGER):
        strategy.run(ctx)

    messages = _info_messages(caplog)
    assert len(messages) == 2
    assert messages[0].startswith("Cadence (episode 0):")
    assert messages[1].startswith("Cadence summary — whole run, 1 episode ·")
    # Recording still lands once per interpolation cycle over the 8 ticks.
    assert _recorded_actions(dataset) == [1.0, 2.0, 3.0, 4.0]
    assert not _timer_warnings(caplog)


# ---------------------------------------------------------------------------
# Sync engine: relative-action anchoring (drift-free chunk execution)
# ---------------------------------------------------------------------------

_REL_ACTION_NAMES = ["j0.pos", "j1.pos", "j2.pos", "gripper.pos"]
_REL_ACTION_DIM = len(_REL_ACTION_NAMES)


def _relative_pre_post():
    """Pre/post processors wrapping the real relative (caches anchor) and absolute
    (relative + cached state) steps, mirroring what the sync engine feeds them."""
    from lerobot.processor import (
        AbsoluteActionsProcessorStep,
        RelativeActionsProcessorStep,
        TransitionKey,
        create_transition,
    )
    from lerobot.utils.constants import OBS_STATE

    relative_step = RelativeActionsProcessorStep(enabled=True, action_names=list(_REL_ACTION_NAMES))
    absolute_step = AbsoluteActionsProcessorStep(enabled=True, relative_step=relative_step)

    class _Pre:
        steps = [relative_step]

        def get_steps(self, step_type):
            return [s for s in self.steps if isinstance(s, step_type)]

        def __call__(self, observation):
            # Run the relative step so it caches the anchor, then pass the batch through.
            transition = create_transition(observation={OBS_STATE: observation[OBS_STATE]})
            relative_step(transition)
            return observation

        def reset(self):
            pass

    class _Post:
        def __call__(self, action):
            transition = create_transition(action=action)
            return absolute_step(transition)[TransitionKey.ACTION]

        def reset(self):
            pass

    return _Pre(), _Post(), relative_step


def _fake_relative_policy(chunk_rel, n_action_steps):
    """Fake chunking relative-action policy for the sync engine (pi0/fastwam/lingbot/act shape).

    Buffers a chunk and serves it one action per tick, computing a fresh chunk only on refill.
    ``count_queued_actions()`` mirrors the real ``PreTrainedPolicy`` contract: it reads the same
    queue ``select_action`` drains, so the bound step sees an accurate depth *before* this
    tick's call runs.
    """
    from collections import deque

    policy = MagicMock()
    policy.config.use_amp = False
    policy.config.action_feature_names = list(_REL_ACTION_NAMES)
    state = {"predict_calls": 0}
    queue = deque(maxlen=n_action_steps)

    def predict_action_chunk(_batch=None, **_kwargs):
        state["predict_calls"] += 1
        return chunk_rel.unsqueeze(0)  # [B=1, n, dim]

    def select_action(_observation):
        if len(queue) == 0:
            actions = policy.predict_action_chunk(_observation)
            queue.extend(actions.transpose(0, 1))  # [n, 1, dim]
        return queue.popleft()

    policy.predict_action_chunk.side_effect = predict_action_chunk
    policy.select_action.side_effect = select_action
    policy.reset.side_effect = queue.clear
    policy.count_queued_actions.side_effect = lambda: len(queue)
    policy._predict_state = state
    return policy


def _build_sync_engine(policy, pre, post):
    """Build the engine the way ``build_rollout_context`` does.

    The engine itself knows nothing about relative actions; the anchor hold lives in
    ``RelativeActionsProcessorStep`` and is armed once, here, by ``bind_relative_anchor``.
    """
    from lerobot.inference import SyncInferenceEngine
    from lerobot.processor import bind_relative_anchor

    bind_relative_anchor(policy, pre)
    return SyncInferenceEngine(
        policy=policy,
        preprocessor=pre,
        postprocessor=post,
        dataset_features={"action": {"names": list(_REL_ACTION_NAMES)}},
        ordered_action_keys=list(_REL_ACTION_NAMES),
        task="test",
        device="cpu",
        robot_type="mock",
    )


def _obs_frame(state_values):
    import numpy as np

    return {"observation.state": np.asarray(state_values, dtype=np.float32)}


def test_sync_relative_holds_anchor_across_chunk():
    """Every action popped within a chunk must anchor to the tick-0 state (no drift)."""
    n = 4
    # A distinct relative offset per chunk step so a wrong anchor would be visible.
    chunk_rel = torch.stack([torch.full((_REL_ACTION_DIM,), 0.1 * (i + 1)) for i in range(n)])
    pre, post, relative_step = _relative_pre_post()
    policy = _fake_relative_policy(chunk_rel, n_action_steps=n)
    engine = _build_sync_engine(policy, pre, post)

    assert relative_step._count_queued_actions == policy.count_queued_actions  # binding wired up

    s0 = [1.0, 2.0, 3.0, 4.0]
    outputs = []
    for tick in range(n):
        # Feed a *different* state each tick; a drifting anchor would use it.
        state = [v + tick for v in s0]
        outputs.append(engine.get_action(_obs_frame(state)))

    # Exactly one chunk was predicted across the n ticks.
    assert policy._predict_state["predict_calls"] == 1
    for tick in range(n):
        expected = torch.tensor(s0) + chunk_rel[tick]
        torch.testing.assert_close(outputs[tick], expected)

    # Next tick empties the queue -> fresh chunk -> anchor advances to the new state.
    s_next = [10.0, 20.0, 30.0, 40.0]
    out = engine.get_action(_obs_frame(s_next))
    assert policy._predict_state["predict_calls"] == 2
    torch.testing.assert_close(out, torch.tensor(s_next) + chunk_rel[0])
    # The anchor now reflects the fresh-chunk state, not the held one.
    torch.testing.assert_close(relative_step.get_cached_state(), torch.tensor([s_next]))


def test_sync_engine_without_a_relative_step_binds_nothing():
    """A pipeline with no enabled relative step has nothing to bind, and the engine still runs."""
    from lerobot.processor import PolicyProcessorPipeline, bind_relative_anchor

    policy = MagicMock()
    policy.config.use_amp = False
    assert bind_relative_anchor(policy, PolicyProcessorPipeline(steps=[])) is None
    _build_sync_engine(policy, MagicMock(steps=[]), MagicMock())  # must not raise


# ---------------------------------------------------------------------------
# Policy side outputs
# ---------------------------------------------------------------------------


def test_sync_engine_returns_the_prediction_with_the_action():
    from lerobot.inference import SyncInferenceEngine
    from lerobot.lerobot_types import TransitionKey
    from lerobot.utils.constants import ACTION, PREDICTION

    returned = {"subtask": None}
    policy = MagicMock()
    policy.config.use_amp = False

    def select_action(_obs):
        action = torch.zeros(1, 2)
        if returned["subtask"] is None:
            return action
        return {ACTION: action, PREDICTION: {"language": {"subtask": [returned["subtask"]]}}}

    policy.select_action.side_effect = select_action
    postprocessor = MagicMock(side_effect=lambda action: action + 1)
    engine = SyncInferenceEngine(
        policy=policy,
        preprocessor=MagicMock(side_effect=lambda obs: obs),
        postprocessor=postprocessor,
        dataset_features={},
        ordered_action_keys=[],
        task="test",
        device="cpu",
        robot_type="mock",
    )

    # No prediction: a bare action, as before.
    torch.testing.assert_close(engine.get_action({}), torch.ones(2))

    # With a prediction: a transition carrying the postprocessed action and the prediction.
    returned["subtask"] = "reach"
    step = engine.get_action({})
    assert isinstance(postprocessor.call_args.args[0], torch.Tensor)  # only the action is postprocessed
    torch.testing.assert_close(step[TransitionKey.ACTION], torch.ones(2))
    assert transition_to_prediction(step) == {"language": {"subtask": ["reach"]}}


class _Identity:
    """A processor pipeline stand-in with no steps."""

    steps = ()

    def __call__(self, data):
        return data

    def reset(self):
        pass


def test_send_next_action_returns_the_step_with_the_prediction():
    from lerobot.lerobot_types import TransitionKey
    from lerobot.processor import create_transition
    from lerobot.rollout.strategies.core import send_next_action
    from lerobot.utils.action_interpolator import ActionInterpolator

    ctx, _ = _make_loop_ctx(fps=30.0, multiplier=2, num_ticks=10)
    engine = ctx.policy.inference
    engine.get_action.side_effect = [
        create_transition(action=torch.tensor([1.0]), prediction={"language": {"subtask": ["reach"]}}),
        torch.tensor([2.0]),
    ]
    interpolator = ActionInterpolator(multiplier=2)

    first = send_next_action({"m.pos": 0.0}, {"m.pos": 0.0}, ctx, interpolator)
    assert first[TransitionKey.ACTION] == {"m.pos": 1.0}
    assert transition_to_prediction(first) == {"language": {"subtask": ["reach"]}}

    # The next policy step returned a bare action, and the interpolated tick in between
    # pulled nothing from the engine: neither carries a prediction.
    for _ in range(2):
        step = send_next_action({"m.pos": 0.0}, {"m.pos": 0.0}, ctx, interpolator)
        assert transition_to_prediction(step) == {}


def test_log_telemetry_passes_the_step_only_with_display_data(monkeypatch):
    from lerobot.lerobot_types import TransitionKey
    from lerobot.processor import create_transition
    from lerobot.rollout.strategies import core

    logged = []
    monkeypatch.setattr(core, "log_visualization_data", lambda *a, **k: logged.append(k))
    step = create_transition(action={"m.pos": 1.0}, prediction={"language": {"subtask": ["reach"]}})
    cfg = SimpleNamespace(display_data=False, display_mode="rerun", display_compressed_images=False)
    runtime = SimpleNamespace(cfg=cfg)

    core.RolloutStrategy._log_telemetry({"x": 1.0}, step, runtime)
    assert logged == []

    cfg.display_data = True
    core.RolloutStrategy._log_telemetry({"x": 1.0}, step, runtime)
    assert logged[-1]["action"] == step[TransitionKey.ACTION]
    assert logged[-1]["policy_step"] is step  # passed as is; the viewer extracts what to show


@pytest.fixture
def probes(monkeypatch, clock):
    monkeypatch.setattr(status, "time", SimpleNamespace(monotonic=clock.perf_counter))
    rss = Mock(side_effect=[2 * 1024**3, None])
    gpu = Mock(side_effect=[(5 * 1024**3, 80 * 1024**3), None])
    monkeypatch.setattr(status, "_process_rss_bytes", rss)
    monkeypatch.setattr(status, "_gpu_memory_bytes", gpu)
    return rss, gpu


def test_periodic_logs_use_interval_metrics_and_omit_unavailable_measurements(probes, clock, caplog):
    engine = _FakeEngine()
    strategy = BaseStrategy(BaseStrategyConfig())
    strategy.setup(_loop_ctx(engine, interactive=False, status_interval_s=1, device="cuda:1"))
    timer = CycleTimer(4)
    with caplog.at_level(logging.INFO, logger=status.logger.name):
        for tick in range(9):
            strategy._tick(timer)
            if tick == 0:
                timer.note_starved_tick()
                engine.latency.record(0.04, 0.1)
                engine.latency.record(0.02, 0.2)
            if tick < 4:
                probes[0].assert_not_called()
                probes[1].assert_not_called()
            timer.wait()
    lines = [r.message for r in caplog.records if r.name == status.logger.name]
    assert lines == [
        "Rollout: loop 4.0/4 Hz · over budget 0/3 · starved 1 · infer 30.0 ms (worst 40.0) "
        "· process 2.00 GiB · GPU 5.00/80.0 GiB",
        "Rollout: loop 4.0/4 Hz · over budget 0/4 · starved 0",
    ]
    assert probes[0].call_count == probes[1].call_count == 2
    probes[1].assert_called_with("cuda:1")
    assert timer.snapshot().starved_ticks == 1


@pytest.mark.parametrize("interactive, interval", [(False, 0), (True, 5)])
def test_disabled_and_interactive_skip_measurements(probes, clock, caplog, interactive, interval):
    engine = _FakeEngine()
    strategy = BaseStrategy(BaseStrategyConfig())
    strategy.setup(_loop_ctx(engine, interactive=interactive, status_interval_s=interval))
    timer = CycleTimer(1)
    with caplog.at_level(logging.INFO):
        strategy._tick(timer)
        timer.wait()
        clock.advance(20)
        strategy._tick(timer)
    probes[0].assert_not_called()
    probes[1].assert_not_called()
    assert engine.latency.interval_s == 0
    assert not any(r.message.startswith("Rollout:") for r in caplog.records)


def test_sync_latency_excludes_precomputed_actions(monkeypatch, clock):
    monkeypatch.setattr(sync, "time", SimpleNamespace(monotonic=clock.perf_counter))
    policy = Mock()
    policy.count_queued_actions.return_value = 0

    def select(_obs):
        clock.advance(0.02)
        return torch.zeros(1, 2)

    policy.select_action.side_effect = select
    engine = SyncInferenceEngine(policy, lambda x: x, lambda x: x, {}, [], "test", "cpu", "mock")
    engine.latency.configure(1)
    engine.get_action({})
    policy.count_queued_actions.return_value = 3
    engine.get_action({})
    assert engine.latency.recent(clock.now) == pytest.approx([0.02])


@pytest.mark.parametrize("with_arm", [False, True])
def test_rollout_connects_and_cleans_up_mobile_teleoperator(monkeypatch, with_arm):
    from lerobot.configs.dataset import DatasetRecordConfig
    from lerobot.rollout import DAggerStrategyConfig, RolloutConfig
    from lerobot.rollout.context import (
        _connect_rollout_hardware,
        _disconnect_setup_hardware,
        _prepare_rollout_devices,
        _resolve_robot_processors,
    )
    from lerobot.teleoperators.composite import CompositeTeleoperator, CompositeTeleoperatorConfig
    from tests.mocks.mock_robot import MockRobot, MockRobotConfig
    from tests.mocks.mock_teleop import MockTeleop, MockTeleopConfig

    cfg = RolloutConfig(
        robot=MockRobotConfig(),
        policy=SimpleNamespace(device="cpu"),
        strategy=DAggerStrategyConfig(),
        dataset=DatasetRecordConfig(repo_id="user/mobile_rollout"),
        teleop=CompositeTeleoperatorConfig(
            base=MockTeleopConfig(n_motors=1), arm=MockTeleopConfig(n_motors=2) if with_arm else None
        ),
    )
    robot = MockRobot(cfg.robot)
    base = MockTeleop(cfg.teleop.base)
    arm = MockTeleop(cfg.teleop.arm) if with_arm else None
    if arm:
        arm.motors = ["motor_2", "motor_3"]
    monkeypatch.setattr("lerobot.rollout.context.make_robot_from_config", lambda _: robot)
    monkeypatch.setattr(
        "lerobot.rollout.context.make_teleoperator_from_config",
        lambda config, **kwargs: CompositeTeleoperator([(base, "")] + ([(arm, "")] if arm else [])),
    )
    processors = _resolve_robot_processors(None, None, None)
    wrapper, teleop = _prepare_rollout_devices(cfg, processors=processors)
    hw = _connect_rollout_hardware(wrapper, teleop)
    observation = robot.get_observation()
    action = processors.teleop_action_processor((hw.teleop.get_action(), observation))
    assert set(action) == set(robot.action_features)
    _disconnect_setup_hardware(robot, hw.teleop)
    assert not robot.is_connected and not base.is_connected
    assert arm is None or not arm.is_connected


def test_dagger_correction_holds_joints_where_the_policy_left_them():
    from lerobot.processor import make_default_teleop_action_processor
    from lerobot.rollout import DAggerStrategyConfig
    from lerobot.rollout.strategies import DAggerStrategy
    from lerobot.rollout.strategies.dagger import DAggerPhase
    from lerobot.teleoperators.composite import CompositeTeleoperator
    from lerobot.utils.action_interpolator import ActionInterpolator

    ctx, _ = _make_loop_ctx(fps=200.0, multiplier=1, num_ticks=1)
    base = MagicMock(feedback_features={})
    base.get_action.return_value = {}
    pipeline = make_default_teleop_action_processor(
        CompositeTeleoperator([(base, "")]), SimpleNamespace(action_features={"m.pos": float})
    )
    ctx.processors.teleop_action_processor = pipeline
    assert pipeline(({}, {"m.pos": 1.0})) == {"m.pos": 1.0}  # First correction latches 1.0.

    # The policy then moves the joint to 5.0 before the next correction.
    DAggerStrategy(DAggerStrategyConfig(smooth_handover=False))._apply_transition(
        DAggerPhase.PAUSED, DAggerPhase.CORRECTING, None, ActionInterpolator(multiplier=1), base, ctx, None
    )
    assert pipeline(({}, {"m.pos": 5.0})) == {"m.pos": 5.0}


# ---------------------------------------------------------------------------
# DAgger episodic recording (DAggerStrategy._run_episodic)
#
# Counting note: `_run_episodic` always calls `dataset.save_episode()` once more
# in its `finally`, so N saved episodes means N + 1 `save_episode` calls.
# ---------------------------------------------------------------------------


def _scripted(schedule):
    """Build an `on_tick(n, events)` hook from {tick: action}.

    "pause_resume" / "correction" request a state-machine transition; any other
    value names an Event on DAggerEvents (exit_early, rerecord_episode,
    stop_recording) and is set.
    """

    def on_tick(n, events):
        action = schedule.get(n)
        if action in ("pause_resume", "correction"):
            events.request_transition(action)
        elif action is not None:
            getattr(events, action).set()

    return on_tick


def _setup_dagger_episodic(
    *,
    multiplier=1,
    num_ticks=8,
    num_episodes=1,
    episode_time_s=10.0,
    reset_time_s=0.0,
    on_tick=None,
    **config_kwargs,
):
    """Return (strategy, ctx, dataset) ready for `strategy._run_episodic(ctx)`.

    `on_tick(n, events)` runs inside `robot.get_observation`, with the strategy's
    own DAggerEvents. The teleop is non-actuated (no feedback features) so the
    end-of-episode leader homing, which sleeps for seconds, is skipped.
    """
    from lerobot.rollout import DAggerStrategyConfig
    from lerobot.rollout.strategies import DAggerStrategy
    from lerobot.utils.action_interpolator import ActionInterpolator

    holder = {}

    def hook(n):
        if on_tick is not None:
            on_tick(n, holder["strategy"]._events)

    ctx, dataset = _make_loop_ctx(fps=200.0, multiplier=multiplier, num_ticks=num_ticks, on_tick=hook)
    ctx.runtime.cfg.dataset = SimpleNamespace(
        single_task="task",
        episode_time_s=episode_time_s,
        reset_time_s=reset_time_s,
        num_episodes=num_episodes,
        push_to_hub=False,
        tags=None,
        private=False,
    )
    ctx.hardware.teleop.feedback_features = {}
    ctx.hardware.teleop.get_action.return_value = {"m.pos": 42.0}

    config_kwargs.setdefault("smooth_handover", False)
    strategy = DAggerStrategy(
        DAggerStrategyConfig(record_autonomous=True, num_episodes=num_episodes, **config_kwargs)
    )
    strategy._engine = ctx.policy.inference
    strategy._interpolator = ActionInterpolator(multiplier=multiplier)
    # Homing the follower needs real hardware state; its call is asserted instead.
    strategy.return_to_initial_position = MagicMock()
    holder["strategy"] = strategy
    return strategy, ctx, dataset


def _intervention_tags(dataset) -> list[bool]:
    return [call.args[0]["intervention"].item() for call in dataset.add_frame.call_args_list]


# -- Recording ---------------------------------------------------------------


def test_dagger_episodic_records_once_per_interpolation_cycle():
    strategy, ctx, dataset = _setup_dagger_episodic(multiplier=2, num_ticks=8)

    strategy._run_episodic(ctx)

    assert _recorded_actions(dataset) == [1.0, 2.0, 3.0, 4.0]
    assert _intervention_tags(dataset) == [False] * 4
    # One saved episode plus the best-effort save in `finally`.
    assert dataset.save_episode.call_count == 2
    ctx.policy.inference.resume.assert_called_once()
    ctx.policy.inference.pause.assert_called_once()
    # The follower is homed unconditionally after the episode.
    strategy.return_to_initial_position.assert_called_once_with(hw=ctx.hardware, duration_s=3)
    # A non-actuated teleop is neither torqued nor homed, and is not observed again.
    ctx.hardware.teleop.enable_torque.assert_not_called()
    assert ctx.hardware.robot_wrapper.get_observation.call_count == 8


def test_dagger_episodic_records_once_per_cycle_at_default_multiplier():
    strategy, ctx, dataset = _setup_dagger_episodic(multiplier=1, num_ticks=4)

    strategy._run_episodic(ctx)

    assert _recorded_actions(dataset) == [1.0, 2.0, 3.0, 4.0]


def test_dagger_episodic_correction_frames_keep_the_cycle_cadence_and_are_tagged():
    # Transitions are consumed at the top of the tick after they are requested:
    # AUTONOMOUS for ticks 1-2, PAUSED on tick 3, CORRECTING from tick 4.
    strategy, ctx, dataset = _setup_dagger_episodic(
        multiplier=2, num_ticks=8, on_tick=_scripted({2: "pause_resume", 3: "correction"})
    )
    ctx.policy.inference.dispatched_task = "policy-task"

    strategy._run_episodic(ctx)

    assert _intervention_tags(dataset) == [False, True, True, True]
    assert _recorded_actions(dataset) == [1.0, 42.0, 42.0, 42.0]
    # Policy frames carry the task the engine dispatched; corrections carry the dataset task.
    tasks = [call.args[0]["task"] for call in dataset.add_frame.call_args_list]
    assert tasks == ["policy-task", "task", "task", "task"]


@pytest.mark.parametrize("correction_ticks", [1, 2, 3])
def test_dagger_episodic_records_policy_actions_after_a_correction_of_any_length(correction_ticks):
    # Same parity hazard as the continuous loop: returning to AUTONOMOUS resets the
    # interpolator, so an odd-length correction must not shift the record phase.
    first_correcting = 8
    last_correcting = first_correcting + correction_ticks - 1
    schedule = {
        6: "pause_resume",
        7: "correction",
        last_correcting: "correction",
        last_correcting + 1: "pause_resume",
    }
    strategy, ctx, dataset = _setup_dagger_episodic(
        multiplier=2, num_ticks=last_correcting + 10, on_tick=_scripted(schedule)
    )

    strategy._run_episodic(ctx)

    autonomous = [
        call.args[0]["action"][0]
        for call in dataset.add_frame.call_args_list
        if not call.args[0]["intervention"].item()
    ]
    assert autonomous, "expected autonomous frames before and after the correction"
    assert all(float(a).is_integer() for a in autonomous), autonomous


def test_dagger_episodic_paused_phase_records_nothing_and_holds():
    # PAUSED on ticks 2-4: no frames, the robot is held instead.
    strategy, ctx, dataset = _setup_dagger_episodic(
        multiplier=1, num_ticks=4, on_tick=_scripted({1: "pause_resume"})
    )

    strategy._run_episodic(ctx)

    assert _recorded_actions(dataset) == [1.0]
    assert ctx.hardware.robot_wrapper.hold.call_count == 3


# -- Episode boundaries ------------------------------------------------------


def test_dagger_episodic_runs_the_requested_number_of_episodes():
    # Episodes end on their own deadline; the shutdown event is never reached.
    strategy, ctx, dataset = _setup_dagger_episodic(num_ticks=100_000, num_episodes=2, episode_time_s=0.05)

    strategy._run_episodic(ctx)

    assert dataset.save_episode.call_count == 3  # 2 episodes + final
    assert ctx.policy.inference.reset.call_count == 2
    assert ctx.policy.inference.resume.call_count == 2
    assert strategy.return_to_initial_position.call_count == 2
    dataset.clear_episode_buffer.assert_not_called()
    assert ctx.hardware.robot_wrapper.get_observation.call_count < 100_000


def test_dagger_episodic_next_episode_starts_autonomous_after_a_paused_one():
    from lerobot.rollout.strategies.dagger import DAggerPhase

    # Episode 1 ends while PAUSED. Episode 2 must start from a clean AUTONOMOUS state.
    strategy, ctx, dataset = _setup_dagger_episodic(
        num_ticks=100_000,
        num_episodes=2,
        episode_time_s=0.05,
        on_tick=_scripted({1: "pause_resume"}),
    )

    strategy._run_episodic(ctx)

    assert dataset.add_frame.call_count > 1, "episode 2 recorded nothing"
    assert _intervention_tags(dataset)[-1] is False
    assert strategy._events.phase == DAggerPhase.AUTONOMOUS


def test_dagger_episodic_exit_early_in_autonomous_ends_the_episode_and_saves_it():
    strategy, ctx, dataset = _setup_dagger_episodic(num_ticks=50, on_tick=_scripted({3: "exit_early"}))

    strategy._run_episodic(ctx)

    # The break lands before tick 3 records anything.
    assert _recorded_actions(dataset) == [1.0, 2.0]
    assert ctx.hardware.robot_wrapper.get_observation.call_count == 3
    assert dataset.save_episode.call_count == 2
    assert not strategy._events.exit_early.is_set()


def test_dagger_episodic_exit_early_in_paused_ends_the_episode():
    strategy, ctx, dataset = _setup_dagger_episodic(
        num_ticks=50, on_tick=_scripted({1: "pause_resume", 3: "exit_early"})
    )

    strategy._run_episodic(ctx)

    assert _recorded_actions(dataset) == [1.0]
    assert ctx.hardware.robot_wrapper.get_observation.call_count == 3
    assert ctx.hardware.robot_wrapper.hold.call_count == 1  # tick 2 only; tick 3 breaks first


@pytest.mark.parametrize("flag", ["exit_early", "rerecord_episode"])
def test_dagger_episodic_arrow_keys_are_ignored_while_correcting(flag):
    seen = []
    schedule = _scripted({1: "pause_resume", 2: "correction", 4: flag})

    def on_tick(n, events):
        schedule(n, events)
        if n == 5:
            seen.append(getattr(events, flag).is_set())

    strategy, ctx, dataset = _setup_dagger_episodic(num_ticks=8, on_tick=on_tick)

    strategy._run_episodic(ctx)

    assert seen == [False], "the flag set during CORRECTING must be consumed"
    # The loop ran all 8 ticks, so nothing broke it, and nothing was discarded.
    assert ctx.hardware.robot_wrapper.get_observation.call_count == 8
    dataset.clear_episode_buffer.assert_not_called()
    assert _intervention_tags(dataset) == [False] + [True] * 6


def test_dagger_episodic_stop_recording_ends_the_session_after_the_current_episode():
    strategy, ctx, dataset = _setup_dagger_episodic(
        num_ticks=50, num_episodes=5, on_tick=_scripted({3: "stop_recording"})
    )

    strategy._run_episodic(ctx)

    assert ctx.policy.inference.reset.call_count == 1, "a second episode was started"
    assert dataset.add_frame.call_count == 3
    assert dataset.save_episode.call_count == 2  # current episode + final


# -- Re-recording ------------------------------------------------------------
# These read `self.config.reset_to_initial_position` in the rerecord branch. If
# DAggerStrategyConfig has no such field they fail with AttributeError, which is a
# bug in dagger.py rather than in the tests.


def test_dagger_episodic_rerecord_in_autonomous_discards_the_episode_and_repeats_it():
    strategy, ctx, dataset = _setup_dagger_episodic(num_ticks=10, on_tick=_scripted({3: "rerecord_episode"}))

    strategy._run_episodic(ctx)

    dataset.clear_episode_buffer.assert_called_once()
    assert ctx.policy.inference.reset.call_count == 2  # the episode was started twice
    # Only the repeated episode is saved (plus the final save).
    assert dataset.save_episode.call_count == 2


# -- Reset phase -------------------------------------------------------------


def test_dagger_episodic_reset_phase_drives_the_robot_with_the_teleop_without_recording():
    from unittest.mock import call

    strategy, ctx, dataset = _setup_dagger_episodic(num_ticks=100_000, episode_time_s=0.03, reset_time_s=0.05)
    ctx.hardware.teleop.get_action.return_value = {"m.pos": 7.0}

    strategy._run_episodic(ctx)

    assert call({"m.pos": 7.0}) in ctx.hardware.robot_wrapper.send_action.call_args_list
    assert 7.0 not in _recorded_actions(dataset)


def test_dagger_episodic_exit_early_during_reset_skips_the_remaining_reset_time():
    # Tick 3 ends the episode; the first reset-loop observation (4th call) sets the flag again.
    strategy, ctx, dataset = _setup_dagger_episodic(
        num_ticks=50,
        reset_time_s=60.0,
        on_tick=_scripted({3: "exit_early", 4: "exit_early"}),
    )

    strategy._run_episodic(ctx)

    assert ctx.hardware.robot_wrapper.get_observation.call_count == 4
    dataset.clear_episode_buffer.assert_not_called()
    assert dataset.save_episode.call_count == 2


def test_dagger_episodic_rerecord_during_reset_discards_the_episode():
    strategy, ctx, dataset = _setup_dagger_episodic(
        num_ticks=12,
        reset_time_s=60.0,
        on_tick=_scripted({3: "exit_early", 4: "rerecord_episode"}),
    )

    strategy._run_episodic(ctx)

    dataset.clear_episode_buffer.assert_called_once()
    assert ctx.policy.inference.reset.call_count == 2
    assert dataset.save_episode.call_count == 2


# -- Actuated teleop ---------------------------------------------------------


def test_dagger_episodic_homes_an_actuated_teleop_after_the_episode(monkeypatch):
    import time as real_time

    import lerobot.rollout.strategies.dagger as dagger_module

    sleep = MagicMock()
    smooth_move = MagicMock()
    monkeypatch.setattr(
        dagger_module, "time", SimpleNamespace(perf_counter=real_time.perf_counter, sleep=sleep)
    )
    monkeypatch.setattr(dagger_module, "teleop_smooth_move_to", smooth_move)

    strategy, ctx, dataset = _setup_dagger_episodic(num_ticks=8)
    teleop = ctx.hardware.teleop
    teleop.feedback_features = {"m.pos": float}

    strategy._run_episodic(ctx)

    # Torque stays on while the policy drives, so the leader does not drop onto the table.
    assert teleop.enable_torque.called
    # The leader is warned about, then driven to the follower's last observed position.
    sleep.assert_called_once_with(dagger_module.TELEOP_PAUSE_S)
    smooth_move.assert_called_once_with(teleop, {"m.pos": 9.0}, duration_s=5)
    teleop.disable_torque.assert_called_once()


# -- Setup and teardown guarantees -------------------------------------------


def test_dagger_episodic_requires_a_resolved_num_episodes():
    strategy, ctx, _ = _setup_dagger_episodic(num_episodes=None)

    with pytest.raises(RuntimeError, match="num_episodes not resolved"):
        strategy._run_episodic(ctx)


def test_dagger_episodic_warns_that_duration_is_ignored(caplog):
    strategy, ctx, _ = _setup_dagger_episodic()
    ctx.runtime.cfg.duration = 30.0
    ctx.runtime.shutdown_event.set()

    with caplog.at_level(logging.WARNING):
        strategy._run_episodic(ctx)

    assert any("--duration is ignored" in r.getMessage() for r in caplog.records)


def test_dagger_episodic_does_nothing_but_clean_up_when_already_shut_down():
    strategy, ctx, dataset = _setup_dagger_episodic()
    ctx.runtime.shutdown_event.set()

    strategy._run_episodic(ctx)

    assert ctx.hardware.robot_wrapper.get_observation.call_count == 0
    ctx.policy.inference.reset.assert_not_called()
    ctx.policy.inference.pause.assert_called_once()
    dataset.add_frame.assert_not_called()
    assert strategy._needs_push.is_set()


def test_dagger_episodic_final_save_failure_is_suppressed():
    strategy, ctx, dataset = _setup_dagger_episodic()
    ctx.runtime.shutdown_event.set()
    dataset.save_episode.side_effect = RuntimeError("empty episode buffer")

    strategy._run_episodic(ctx)  # must not raise

    assert dataset.save_episode.called
    assert strategy._needs_push.is_set()


def test_dagger_episodic_pauses_engine_and_saves_even_when_the_loop_raises():
    def on_tick(n, events):
        if n == 3:
            raise RuntimeError("camera died")

    strategy, ctx, dataset = _setup_dagger_episodic(num_ticks=8, on_tick=on_tick)

    with pytest.raises(RuntimeError, match="camera died"):
        strategy._run_episodic(ctx)

    ctx.policy.inference.pause.assert_called_once()
    assert dataset.save_episode.called, "the in-progress episode must be saved on a crash"
    assert strategy._needs_push.is_set()
