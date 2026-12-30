#!/usr/bin/env python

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
"""CPU regression tests for HIL-SERL tutorial actor weight loading and action storage."""

import importlib.util
from pathlib import Path
from queue import Queue
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

import torch  # noqa: E402

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.gaussian_actor.configuration_gaussian_actor import GaussianActorConfig  # noqa: E402
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy  # noqa: E402
from lerobot.rl.algorithms.sac import SACAlgorithm, SACAlgorithmConfig  # noqa: E402
from lerobot.rl.buffer import ReplayBuffer  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402

pytestmark = pytest.mark.dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_DIM = 6
ACTION_DIM = 4


def _load_hilserl_example():
    path = REPO_ROOT / "examples" / "tutorial" / "rl" / "hilserl_example.py"
    spec = importlib.util.spec_from_file_location("hilserl_example", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_policy(num_discrete_actions: int | None = None) -> tuple[GaussianActorPolicy, GaussianActorConfig]:
    config = GaussianActorConfig(
        device="cpu",
        input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,))},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
        dataset_stats={
            OBS_STATE: {"min": [0.0] * STATE_DIM, "max": [1.0] * STATE_DIM},
            ACTION: {"min": [0.0] * ACTION_DIM, "max": [1.0] * ACTION_DIM},
        },
        num_discrete_actions=num_discrete_actions,
    )
    config.validate_features()
    return GaussianActorPolicy(config), config


def _make_algorithm(policy: GaussianActorPolicy, config: GaussianActorConfig) -> SACAlgorithm:
    algorithm = SACAlgorithm(policy=policy, config=SACAlgorithmConfig.from_policy_config(config))
    algorithm.make_optimizers_and_scheduler()
    return algorithm


class _FakeRobotEnv:
    """Minimal stand-in for the tutorial robot env: state-only observations, no cameras."""

    def __init__(self) -> None:
        self.actions: list[np.ndarray] = []

    def reset(self):
        return {"agent_pos": np.zeros(STATE_DIM, dtype=np.float32), "pixels": {}}, {}

    def step(self, action):
        action_array = np.asarray(action)
        if action_array.ndim != 1:
            raise AssertionError(f"env.step expected a 1-D action, got shape {action_array.shape}")
        self.actions.append(action_array.copy())
        obs = {"agent_pos": np.ones(STATE_DIM, dtype=np.float32), "pixels": {}}
        return obs, 0.0, True, False, {}


def _run_one_actor_step(example, policy_actor, parameters_queue, monkeypatch: pytest.MonkeyPatch):
    env = _FakeRobotEnv()
    classifier = Mock()
    classifier.predict_reward.return_value = 0.0
    transitions_queue: Queue = Queue(maxsize=1)
    shutdown_event = Mock()
    shutdown_event.is_set.return_value = False

    monkeypatch.setattr(example, "MAX_EPISODES", 1)
    monkeypatch.setattr(example, "MAX_STEPS_PER_EPISODE", 1)
    monkeypatch.setattr(example, "make_robot_env", lambda _cfg: (env, None))

    example.run_actor(
        transitions_queue,
        parameters_queue,
        shutdown_event,
        policy_actor,
        classifier,
        env_cfg=None,
        device="cpu",
    )
    transitions = transitions_queue.get(timeout=1)
    return env, transitions


def test_run_actor_loads_sac_weights_continuous(monkeypatch: pytest.MonkeyPatch):
    example = _load_hilserl_example()
    learner_policy, config = _make_policy()
    actor_policy, _ = _make_policy()
    algorithm = _make_algorithm(learner_policy, config)

    with torch.no_grad():
        for parameter in learner_policy.actor.parameters():
            parameter.add_(1.0)

    weights = algorithm.get_weights()
    assert list(weights) == ["policy"]
    assert not torch.equal(
        next(actor_policy.actor.parameters()),
        next(learner_policy.actor.parameters()),
    )

    parameters_queue: Queue = Queue(maxsize=1)
    parameters_queue.put(weights)
    _run_one_actor_step(example, actor_policy, parameters_queue, monkeypatch)

    for actor_param, learner_param in zip(
        actor_policy.actor.parameters(), learner_policy.actor.parameters(), strict=True
    ):
        assert torch.equal(actor_param, learner_param)


def test_run_actor_loads_sac_weights_discrete(monkeypatch: pytest.MonkeyPatch):
    example = _load_hilserl_example()
    learner_policy, config = _make_policy(num_discrete_actions=3)
    actor_policy, _ = _make_policy(num_discrete_actions=3)
    algorithm = _make_algorithm(learner_policy, config)

    with torch.no_grad():
        for parameter in learner_policy.actor.parameters():
            parameter.add_(1.0)
        for parameter in learner_policy.discrete_critic.parameters():
            parameter.add_(1.0)

    weights = algorithm.get_weights()
    assert list(weights) == ["policy", "discrete_critic"]

    parameters_queue: Queue = Queue(maxsize=1)
    parameters_queue.put(weights)
    _run_one_actor_step(example, actor_policy, parameters_queue, monkeypatch)

    for actor_param, learner_param in zip(
        actor_policy.actor.parameters(), learner_policy.actor.parameters(), strict=True
    ):
        assert torch.equal(actor_param, learner_param)
    for actor_param, learner_param in zip(
        actor_policy.discrete_critic.parameters(), learner_policy.discrete_critic.parameters(), strict=True
    ):
        assert torch.equal(actor_param, learner_param)


def test_run_actor_stores_action_replay_buffer_can_add(monkeypatch: pytest.MonkeyPatch):
    example = _load_hilserl_example()
    actor_policy, _ = _make_policy()
    parameters_queue: Queue = Queue(maxsize=1)

    env, transitions = _run_one_actor_step(example, actor_policy, parameters_queue, monkeypatch)

    assert len(env.actions) == 1
    assert env.actions[0].shape == (ACTION_DIM,)

    transition = transitions[0]
    stored_action = transition["action"]
    assert isinstance(stored_action, torch.Tensor)
    assert tuple(stored_action.shape) == (1, ACTION_DIM)

    buffer = ReplayBuffer(capacity=4, device="cpu", state_keys=[OBS_STATE])
    buffer.add(**transition)
    assert len(buffer) == 1
    sampled = buffer.sample(1)
    assert tuple(sampled["action"].shape) == (1, ACTION_DIM)
