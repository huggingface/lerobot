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

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("datasets")

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.datasets.io_utils import load_info
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs import make_env
from lerobot.lerobot_types import TransitionKey
from lerobot.policies import PreTrainedPolicy
from lerobot.policies.flux3 import make_flux3_pre_post_processors
from lerobot.processor import (
    PolicyProcessorPipeline,
    ProcessorStep,
    policy_action_to_transition,
    transition_to_policy_action,
)
from lerobot.processor.factory import make_policy_processor_pipelines
from lerobot.scripts.lerobot_eval import eval_policy, eval_policy_all, rollout
from lerobot.utils.constants import ACTION, OBS_STATE
from tests.fixtures.dummy_checkpoint_policy import (
    make_dummy_policy,
)
from tests.fixtures.toy_env import ToyEnvConfig
from tests.policies.flux3.helpers import task_config

pytestmark = pytest.mark.dataset


class _TwoStepEnv(gym.Env):
    """Seed selects an episode with distinct images and measured robot positions."""

    task = "move"
    task_description = "move the robot"
    _max_episode_steps = 2
    observation_space = gym.spaces.Dict(
        {
            "pixels": gym.spaces.Dict({"top": gym.spaces.Box(0, 255, (64, 96, 3), np.uint8)}),
            "agent_pos": gym.spaces.Box(-10.0, 10.0, (6,), np.float32),
        }
    )
    action_space = gym.spaces.Box(-100.0, 100.0, (6,), np.float32)

    def _observation(self):
        return {
            "pixels": {"top": np.full((64, 96, 3), self.episode * 100 + self.tick, np.uint8)},
            "agent_pos": np.full(6, self.episode + self.tick * 0.1, np.float32),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode = seed
        self.tick = 0
        return self._observation(), {}

    def step(self, action):
        self.tick += 1
        return self._observation(), 0.0, self.tick == self._max_episode_steps, False, {}


class _RecordingPolicy(nn.Module):
    def reset(self):
        self.inputs = []

    def select_action(self, observation):
        self.inputs.append(
            {key: value.clone() for key, value in observation.items() if torch.is_tensor(value)}
        )
        # A nonzero normalized delta updates the FLUX3 processor's command anchor each tick.
        return torch.full((observation[OBS_STATE].shape[0], 6), 0.25)


class _AccumulatingStep(ProcessorStep):
    """Independent pre/post state: resetting one pipeline cannot mask a missing reset of the other."""

    def __init__(self, key):
        self.key = key
        self.reset()

    def reset(self):
        self.offset = 0

    def __call__(self, transition):
        self.offset += 1
        result = transition.copy()
        if self.key == OBS_STATE:
            observation = dict(result[TransitionKey.OBSERVATION])
            observation[OBS_STATE] = observation[OBS_STATE] + self.offset
            result[TransitionKey.OBSERVATION] = observation
        else:
            result[TransitionKey.ACTION] = result[TransitionKey.ACTION] + self.offset
        return result

    def transform_features(self, features):
        return features


@pytest.mark.parametrize("pipeline_kind", ["flux3", "independent", "stateless"])
def test_rollout_starts_each_episode_with_fresh_processor_state(pipeline_kind):
    def make_processors():
        if pipeline_kind == "flux3":
            return make_flux3_pre_post_processors(task_config())
        if pipeline_kind == "independent":
            return make_policy_processor_pipelines(
                [_AccumulatingStep(OBS_STATE)], [_AccumulatingStep(ACTION)]
            )
        return make_policy_processor_pipelines([], [])

    def run(env, policy, pre, post, seed):
        result = rollout(
            env,
            policy,
            env_preprocessor=PolicyProcessorPipeline(steps=[]),
            env_postprocessor=PolicyProcessorPipeline(steps=[]),
            preprocessor=pre,
            postprocessor=post,
            seeds=[seed],
        )
        return result[ACTION], policy.inputs

    env = gym.vector.SyncVectorEnv([_TwoStepEnv])
    try:
        policy = _RecordingPolicy()
        pre, post = make_processors()
        run(env, policy, pre, post, seed=0)
        # Episode A's last FLUX3 joint command is 1.0; B starts at a distinct measured position, 2.0.
        reused_actions, reused_inputs = run(env, policy, pre, post, seed=2)

        fresh_pre, fresh_post = make_processors()
        fresh_actions, fresh_inputs = run(env, _RecordingPolicy(), fresh_pre, fresh_post, seed=2)
    finally:
        env.close()

    # Compare every processed observation (including FLUX3 image/state/command histories)
    # and every absolute action sent to the environment, not just reset() call counts.
    assert len(reused_inputs) == len(fresh_inputs) == 2
    for reused, fresh in zip(reused_inputs, fresh_inputs, strict=True):
        assert reused.keys() == fresh.keys()
        for key in fresh:
            torch.testing.assert_close(reused[key], fresh[key], rtol=0, atol=0, msg=key)
    torch.testing.assert_close(reused_actions, fresh_actions, rtol=0, atol=0)
    if pipeline_kind == "flux3":
        # Delta 0.25 unnormalizes to 0.5 and must be added to B's initial measured position.
        torch.testing.assert_close(reused_actions[0, 0, :-1], torch.full((5,), 2.5), rtol=0, atol=0)


def test_rollout_reports_what_the_environment_measures():
    class _MeasuringEnv(_TwoStepEnv):
        def step(self, action):
            observation, reward, terminated, truncated, _ = super().step(action)
            return observation, reward, terminated, truncated, {"metrics": {"tick": float(self.tick)}}

    env = gym.vector.SyncVectorEnv([_MeasuringEnv])
    try:
        result = rollout(
            env,
            _RecordingPolicy(),
            env_preprocessor=PolicyProcessorPipeline(steps=[]),
            env_postprocessor=PolicyProcessorPipeline(steps=[]),
            preprocessor=make_policy_processor_pipelines([], [])[0],
            postprocessor=make_policy_processor_pipelines([], [])[1],
            seeds=[0],
        )
    finally:
        env.close()
    assert result["metrics"]["tick"].tolist() == [[1.0, 2.0]]


def _eval_all(env_cls) -> dict:
    """Run `eval_policy_all`, which is what `lerobot-eval` writes to eval_info.json."""

    class _Policy(_RecordingPolicy):
        pass

    PreTrainedPolicy.register(_Policy)  # eval_policy checks the type; no weights are needed here
    preprocessor, postprocessor = make_policy_processor_pipelines([], [])
    env = gym.vector.SyncVectorEnv([env_cls])
    try:
        return eval_policy_all(
            {"move": {0: env}},
            _Policy(),
            env_preprocessor=PolicyProcessorPipeline(steps=[]),
            env_postprocessor=PolicyProcessorPipeline(steps=[]),
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            n_episodes=1,
            start_seed=0,
        )
    finally:
        env.close()


def test_eval_info_keeps_what_the_environment_measures():
    class _MeasuringEnv(_TwoStepEnv):
        def step(self, action):
            observation, reward, terminated, truncated, _ = super().step(action)
            return observation, reward, terminated, truncated, {"metrics": {"tick": float(self.tick)}}

    info = _eval_all(_MeasuringEnv)
    assert info["per_task"][0]["metrics"]["per_episode"][0]["metrics"] == {"tick": 2.0}
    json.dumps(info)  # eval_info.json must stay serializable


def test_eval_info_keeps_each_episode_seed_when_the_environment_measures_nothing():
    # Pairing two runs episode by episode needs each episode's seed and success, for every benchmark.
    info = _eval_all(_TwoStepEnv)
    metrics = info["per_task"][0]["metrics"]
    (episode,) = metrics["per_episode"]
    assert episode["seed"] == 0 and episode["success"] == metrics["successes"][0]
    assert "metrics" not in episode
    json.dumps(info)  # eval_info.json must stay serializable


def test_rollout_ends_at_the_step_cap_below_the_env_limit():
    class _LongEnv(_TwoStepEnv):
        _max_episode_steps = 500

    env = gym.vector.SyncVectorEnv([_LongEnv])
    try:
        result = rollout(
            env,
            _RecordingPolicy(),
            env_preprocessor=PolicyProcessorPipeline(steps=[]),
            env_postprocessor=PolicyProcessorPipeline(steps=[]),
            preprocessor=make_policy_processor_pipelines([], [])[0],
            postprocessor=make_policy_processor_pipelines([], [])[1],
            seeds=[0],
            max_episode_steps=3,
        )
    finally:
        env.close()
    assert result[ACTION].shape[1] == 3
    assert result["done"][0].tolist() == [False, False, True]


def test_eval_consent_is_the_env_own():
    from lerobot.configs.eval import EvalPipelineConfig
    from lerobot.envs.configs import PushtEnvConfig

    with pytest.raises(ValueError, match="--env.trust_remote_code=true"):
        EvalPipelineConfig(env=PushtEnvConfig(), trust_remote_code=True)


def test_rollout_saves_recordings_at_the_step_cap(tmp_path):
    class _Policy(_RecordingPolicy):
        def select_action(self, observation):
            return torch.tensor([[2.0, 0.0], [0.0, 0.0]])

    env = make_env(ToyEnvConfig(), n_envs=2)["reach"][0]
    preprocessor, postprocessor = make_policy_processor_pipelines([], [])
    try:
        result = rollout(
            env,
            _Policy(),
            env_preprocessor=PolicyProcessorPipeline(steps=[]),
            env_postprocessor=PolicyProcessorPipeline(steps=[]),
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            seeds=[4, 5],
            recording_dir=tmp_path / "recordings",
            env_features={
                OBS_STATE: PolicyFeature(FeatureType.STATE, (2,)),
                ACTION: PolicyFeature(FeatureType.ACTION, (2,)),
            },
            max_episode_steps=3,
        )
    finally:
        env.close()

    assert result["done"].tolist() == [[True, True, True], [False, False, True]]
    for index, expected in enumerate(([True], [False, False, True])):
        root = tmp_path / "recordings" / f"env_{index}"
        assert load_info(root).total_episodes == 1
        dataset = LeRobotDataset(repo_id=f"eval_recording_env_{index}", root=root)
        assert [bool(dataset[i]["next.done"].item()) for i in range(len(dataset))] == expected
        assert bool(dataset[len(dataset) - 1]["next.success"].item()) == (index == 0)


class DummyCountingEnv(gym.Env):
    metadata = {"render_fps": 10}

    def __init__(self, max_steps: int = 3):
        super().__init__()
        self.max_steps = max_steps
        self.step_count = 0
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(
            {
                "agent_pos": gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32),
            }
        )

    def _max_episode_steps(self) -> int:
        return self.max_steps

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.step_count = 0
        obs = {"agent_pos": np.zeros(4, dtype=np.float32)}
        info = {"is_success": False}
        return obs, info

    def step(self, action: np.ndarray):
        self.step_count += 1
        terminated = self.step_count >= self.max_steps
        truncated = False
        reward = 1.0 if terminated else 0.0
        obs = {"agent_pos": np.ones(4, dtype=np.float32) * self.step_count}
        info = {"is_success": terminated}
        return obs, reward, terminated, truncated, info


def _action_postprocessor() -> PolicyProcessorPipeline:
    return PolicyProcessorPipeline(
        [],
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )


def _make_dummy_env_features() -> dict:
    return {
        "agent_pos": PolicyFeature(type=FeatureType.STATE, shape=(4,)),
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(4,)),
    }


@pytest.mark.parametrize(
    ("n_envs", "n_episodes", "expected_per_env"),
    [
        (1, 2, [2]),  # sequential batches append to the same dataset
        (2, 3, [2, 1]),  # partial last batch records only the episodes asked for
        (2, 5, [3, 2]),
        (2, 1, [1]),  # fewer episodes than envs: no empty dataset for the unused env
    ],
)
def test_eval_policy_recording_across_batches(tmp_path: Path, n_envs, n_episodes, expected_per_env):
    vec_env = gym.vector.SyncVectorEnv([lambda: DummyCountingEnv(max_steps=3)] * n_envs)
    pipeline = PolicyProcessorPipeline([])
    recording_dir = tmp_path / "recordings"
    try:
        info = eval_policy(
            env=vec_env,
            policy=make_dummy_policy(),
            env_preprocessor=pipeline,
            env_postprocessor=pipeline,
            preprocessor=pipeline,
            postprocessor=_action_postprocessor(),
            n_episodes=n_episodes,
            max_episodes_rendered=0,
            recording_dir=recording_dir,
            env_features=_make_dummy_env_features(),
        )
    finally:
        vec_env.close()

    assert len(info["per_episode"]) == n_episodes
    for i, expected in enumerate(expected_per_env):
        root = recording_dir / f"env_{i}" if n_envs > 1 else recording_dir
        repo_id = f"eval_recording_env_{i}" if n_envs > 1 else "eval_recording"
        dataset = LeRobotDataset(repo_id, root=str(root))
        assert dataset.meta.total_episodes == expected
        assert dataset.meta.total_frames == expected * 3
    if n_envs > 1:
        assert len(list(recording_dir.iterdir())) == len(expected_per_env)


class _MixedHorizonEnv(DummyCountingEnv):
    """Never reports done; later transitions poison an already completed episode's metrics."""

    def __init__(self, horizon, cap, terminal_success=False):
        super().__init__(max_steps=horizon)
        self.limit = min(horizon, cap) if cap is not None else horizon
        self.terminal_success = terminal_success

    def step(self, action):
        observation, _, _, _, _ = super().step(action)
        past_limit = self.step_count > self.limit
        reward = 1000.0 if past_limit else float(self.step_count)
        success = past_limit or (self.terminal_success and self.step_count == self.limit)
        return observation, reward, False, False, {"is_success": success}


@pytest.mark.parametrize("horizons", [(2, 5), (5, 2)])
@pytest.mark.parametrize("cap", [None, 3])
def test_rollout_mixed_horizons_end_recordings_independently(tmp_path, horizons, cap):
    env = gym.vector.SyncVectorEnv([lambda h=h: _MixedHorizonEnv(h, cap) for h in horizons])
    pipeline = PolicyProcessorPipeline([])
    try:
        result = rollout(
            env,
            make_dummy_policy(),
            env_preprocessor=pipeline,
            env_postprocessor=pipeline,
            preprocessor=pipeline,
            postprocessor=_action_postprocessor(),
            seeds=[0, 1],
            max_episode_steps=cap,
            recording_dir=tmp_path / "recordings",
            env_features=_make_dummy_env_features(),
        )
    finally:
        env.close()

    limits = [min(h, cap) if cap is not None else h for h in horizons]
    assert result[ACTION].shape[1] == max(limits)
    for index, limit in enumerate(limits):
        assert result["done"][index].tolist() == [i + 1 >= limit for i in range(max(limits))]
        root = tmp_path / "recordings" / f"env_{index}"
        assert load_info(root).total_episodes == 1
        dataset = LeRobotDataset(repo_id=f"eval_recording_env_{index}", root=root)
        assert len(dataset) == limit
        assert [bool(dataset[i]["next.done"].item()) for i in range(limit)] == [False] * (limit - 1) + [True]


@pytest.mark.parametrize("horizons", [(2, 5), (5, 2)])
@pytest.mark.parametrize("cap", [None, 3])
@pytest.mark.parametrize("terminal_success", [False, True])
def test_eval_policy_mixed_horizons_exclude_post_done_metrics(horizons, cap, terminal_success):
    env = gym.vector.SyncVectorEnv([lambda h=h: _MixedHorizonEnv(h, cap, terminal_success) for h in horizons])
    pipeline = PolicyProcessorPipeline([])
    try:
        info = eval_policy(
            env,
            make_dummy_policy(),
            env_preprocessor=pipeline,
            env_postprocessor=pipeline,
            preprocessor=pipeline,
            postprocessor=_action_postprocessor(),
            n_episodes=2,
            max_episode_steps=cap,
        )
    finally:
        env.close()

    limits = [min(h, cap) if cap is not None else h for h in horizons]
    for episode, limit in zip(info["per_episode"], limits, strict=True):
        assert episode["sum_reward"] == limit * (limit + 1) / 2
        assert episode["max_reward"] == limit
        assert bool(episode["success"]) == terminal_success
    assert info["aggregated"]["pc_success"] == (100.0 if terminal_success else 0.0)
