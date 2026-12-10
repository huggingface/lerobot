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

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("datasets")

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.configs.default import EvalConfig
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.datasets.io_utils import load_info
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs import make_env
from lerobot.lerobot_types import TransitionKey
from lerobot.policies import PreTrainedPolicy
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.flux3 import make_flux3_pre_post_processors
from lerobot.processor import PolicyProcessorPipeline, ProcessorStep
from lerobot.processor.factory import make_policy_processor_pipelines
from lerobot.scripts import lerobot_eval
from lerobot.scripts.lerobot_eval import _InferenceTimer, eval_policy_all, rollout
from lerobot.utils.constants import ACTION, OBS_STATE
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


@pytest.mark.parametrize("device", ["cuda", "cuda:0"])
@pytest.mark.parametrize("initialized", [False, True])
def test_eval_profile_resets_only_an_initialized_cuda_allocator(monkeypatch, tmp_path, device, initialized):
    class StopAtEnvironmentSetupError(Exception):
        pass

    def stop_at_environment_setup(*args, **kwargs):
        raise StopAtEnvironmentSetupError

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    reset_devices = []
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset_devices.append)
    monkeypatch.setattr(lerobot_eval, "set_seed", lambda seed: None)
    monkeypatch.setattr(lerobot_eval, "make_env", stop_at_environment_setup)
    cfg = EvalPipelineConfig(
        env=ToyEnvConfig(),
        eval=EvalConfig(profile=True),
        policy=ACTConfig(device=device),
        output_dir=tmp_path,
        tf32=None,
    )

    with pytest.raises(StopAtEnvironmentSetupError):
        lerobot_eval.eval_main(cfg)

    assert reset_devices == ([torch.device(device)] if initialized else [])


@pytest.mark.parametrize(
    ("device", "expected_sync"),
    [
        ("cpu", None),
        ("cuda:1", ("cuda", (torch.device("cuda:1"),))),
        ("mps", ("mps", ())),
        ("xpu:1", ("xpu", (torch.device("xpu:1"),))),
    ],
)
def test_inference_timer_synchronizes_the_policy_device(monkeypatch, device, expected_sync):
    calls = []
    for name, backend in (
        ("cuda", torch.cuda),
        ("mps", torch.mps),
        ("xpu", torch.xpu),
        ("accelerator", torch.accelerator),
    ):

        def synchronize(*args, name=name):
            calls.append((name, args))

        monkeypatch.setattr(backend, "synchronize", synchronize)

    timer = _InferenceTimer(torch.device(device))
    with timer.measure():
        calls.append("select_action")

    assert calls == (
        ["select_action"] if expected_sync is None else [expected_sync, "select_action", expected_sync]
    )


def test_rollout_profiles_each_action_call_on_cpu():
    timer = _InferenceTimer(torch.device("cpu"))
    env = gym.vector.SyncVectorEnv([_TwoStepEnv])
    preprocessor, postprocessor = make_policy_processor_pipelines([], [])
    try:
        rollout(
            env,
            _RecordingPolicy(),
            env_preprocessor=PolicyProcessorPipeline(steps=[]),
            env_postprocessor=PolicyProcessorPipeline(steps=[]),
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            seeds=[0],
            inference_timer=timer,
        )
    finally:
        env.close()
    summary = timer.summary()
    assert summary["device"] == "cpu"
    assert summary["select_action_calls"] == 2
    assert summary["mean_select_action_ms"] > 0
    assert summary["peak_cuda_memory_bytes"] is None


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
