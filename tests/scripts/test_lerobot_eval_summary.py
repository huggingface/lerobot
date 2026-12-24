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
"""`eval_policy_all` reports success counts and Wilson intervals at every aggregation level."""

import json
import random
from copy import deepcopy
from unittest.mock import MagicMock

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.configs.eval import EvalPipelineConfig
from lerobot.envs import AlohaEnvConfig, PushtEnvConfig
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.scripts import lerobot_eval

pytestmark = pytest.mark.dataset

_SUCCESSES = {
    ("suite_a", 0): [True] * 9 + [False],
    ("suite_a", 1): [True] * 5 + [False] * 5,
    ("suite_b", 0): [False] * 10,
}


class _DummyEnv:
    def close(self):
        pass


def _fake_run_one(task_group, task_id, env, **kwargs):
    successes = _SUCCESSES[(task_group, task_id)]
    metrics = {
        "sum_rewards": [1.0] * len(successes),
        "max_rewards": [1.0] * len(successes),
        "successes": list(successes),
        "per_episode": [{"seed": i, "success": ok} for i, ok in enumerate(successes)],
        "video_paths": [],
        "predicted_video_paths": [],
    }
    return task_group, task_id, metrics


@pytest.fixture
def info(monkeypatch):
    monkeypatch.setattr(lerobot_eval, "run_one", _fake_run_one)
    return _summary()


def _summary():
    envs = {"suite_a": {0: _DummyEnv(), 1: _DummyEnv()}, "suite_b": {0: _DummyEnv()}}
    policy = MagicMock()
    policy.training = False
    return lerobot_eval.eval_policy_all(envs, policy, None, None, None, None, n_episodes=10)


def test_per_task_entries_carry_counts_and_interval(info):
    task = next(t for t in info["per_task"] if (t["task_group"], t["task_id"]) == ("suite_a", 0))
    assert task["n_episodes"] == 10
    assert task["n_success"] == 9
    assert task["pc_success"] == pytest.approx(90.0)
    assert task["pc_success_ci95"] == pytest.approx([59.58, 98.21], abs=0.05)


def test_per_group_aggregate_pools_its_tasks(info):
    group = info["per_group"]["suite_a"]
    assert group["n_episodes"] == 20
    assert group["n_success"] == 14
    assert group["pc_success"] == pytest.approx(70.0)
    assert group["pc_success_ci95"] == pytest.approx([48.10, 85.45], abs=0.05)


def test_overall_aggregate_pools_every_task(info):
    overall = info["overall"]
    assert overall["n_episodes"] == 30
    assert overall["n_success"] == 14
    assert overall["pc_success"] == pytest.approx(100 * 14 / 30)
    assert overall["pc_success_ci95"] == pytest.approx([30.23, 63.86], abs=0.05)


def test_existing_keys_are_untouched(info):
    overall = info["overall"]
    for key in ("avg_sum_reward", "avg_max_reward", "eval_s", "eval_ep_s", "video_paths"):
        assert key in overall
    assert set(info) == {"per_task", "per_group", "overall"}


@pytest.mark.parametrize("with_control,recording", [(False, False), (True, False), (True, True)])
def test_eval_main_optional_control(tmp_path, monkeypatch, info, with_control, recording):
    cfg = EvalPipelineConfig(
        env=PushtEnvConfig(),
        control_env=PushtEnvConfig(episode_length=100) if with_control else None,
        policy=ACTConfig(device="cpu"),
        output_dir=tmp_path,
        seed=0,
    )
    if recording:
        cfg.eval.recording = True
        cfg.eval.recording_repo_id = "test/primary"
    make_env = MagicMock(return_value={"suite_a": {0: _DummyEnv()}})
    # Model initialization consumes randomness only on the first pass.
    make_policy = MagicMock(side_effect=lambda **kwargs: MagicMock(weight=random.random()))
    monkeypatch.setattr(lerobot_eval, "make_env", make_env)
    monkeypatch.setattr(lerobot_eval, "make_policy", make_policy)
    for factory in ("make_env_pre_post_processors", "make_pre_post_processors"):
        monkeypatch.setattr(lerobot_eval, factory, MagicMock(return_value=(None, None)))

    monkeypatch.setitem(_SUCCESSES, ("suite_a", 0), [True] + [False] * 9)
    control = _summary()
    # Pair by task and seed, independent of completion order.
    control["per_task"].reverse()
    for task in control["per_task"]:
        task["metrics"]["per_episode"].reverse()
    results = iter([deepcopy(info), control])
    samples = []

    def run(**kwargs):
        samples.append(random.random())
        return next(results)

    evaluate = MagicMock(side_effect=run)
    monkeypatch.setattr(lerobot_eval, "eval_policy_all", evaluate)
    lerobot_eval.eval_main(cfg)
    result = json.loads((tmp_path / "eval_info.json").read_text())

    make_policy.assert_called_once()
    rng = random.Random(0)
    rng.random()  # Model initialization.
    assert samples == [rng.random()] * (2 if with_control else 1)
    if not with_control:
        evaluate.assert_called_once()
        assert result == info
        return

    assert [call.args[0] for call in make_env.call_args_list] == [cfg.env, cfg.control_env]
    assert [call.kwargs["start_seed"] for call in evaluate.call_args_list] == [0, 0]
    assert evaluate.call_args_list[0].kwargs["policy"] is evaluate.call_args.kwargs["policy"]
    assert evaluate.call_args_list[0].kwargs["recording_repo_id"] == cfg.eval.recording_repo_id
    assert evaluate.call_args.kwargs["videos_dir"] is None
    assert evaluate.call_args.kwargs["recording_dir"] is None
    assert evaluate.call_args.kwargs["recording_repo_id"] is None
    assert result["overall"]["n_success"] == 14
    assert result["overall"]["n_success_control"] == 6
    assert result["overall"]["pc_success_control_ci95"] == control["overall"]["pc_success_ci95"]
    assert result["per_group"]["suite_a"]["pc_success_control"] == 30.0
    for task in result["per_task"]:
        expected = _SUCCESSES[task["task_group"], task["task_id"]]
        assert task["n_success_control"] == sum(expected)
        assert [ep["success_control"] for ep in task["metrics"]["per_episode"]] == expected


@pytest.mark.parametrize("mismatch", ["task", "seed", "duplicate"])
def test_control_rejects_unmatched_episodes(info, mismatch):
    control = deepcopy(info)
    task = control["per_task"][0]
    if mismatch == "task":
        task["task_id"] = 99
    else:
        task["metrics"]["per_episode"][0]["seed"] = 99 if mismatch == "seed" else 1
    with pytest.raises(ValueError, match="control"):
        lerobot_eval._add_control_metrics(info, control)


def test_control_requires_seed():
    with pytest.raises(ValueError, match="seed"):
        EvalPipelineConfig(env=PushtEnvConfig(), control_env=PushtEnvConfig(), seed=None)


def test_control_requires_matching_environment_type():
    with pytest.raises(ValueError, match="environment type"):
        EvalPipelineConfig(env=PushtEnvConfig(), control_env=AlohaEnvConfig())
