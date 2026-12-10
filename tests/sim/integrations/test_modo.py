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

"""The Modo Push-T integration. The config tests run without modo-sim; the env tests need it."""

import numpy as np
import pytest

from lerobot.envs.configs import ModoEnvConfig
from lerobot.envs.factory import make_env, make_env_config


def test_config_defaults_match_the_modo_datasets():
    cfg = make_env_config("modo")
    assert isinstance(cfg, ModoEnvConfig)
    settings = cfg.sim_settings()
    assert settings["type"] == "modo"
    assert settings["task"] == "ModoPushT-v0"
    assert settings["kwargs"]["instruction"] == "Push the T-shaped block into the target zone."
    assert settings["kwargs"]["gym_kwargs"]["action_mode"] == "position"
    assert settings["kwargs"]["gym_kwargs"]["max_episode_steps"] == 300
    assert cfg.fps == 50


@pytest.mark.parametrize("kwargs", [{"obs_type": "state"}, {"action_mode": "joint"}])
def test_config_rejects_unknown_options(kwargs):
    with pytest.raises(ValueError):
        ModoEnvConfig(**kwargs)


def test_settings_and_observations_match_the_simulator():
    pytest.importorskip("modo_sim")
    from modo_sim.integrations import lerobot as modo_lerobot

    from lerobot.sim.integrations import modo

    for obs_type in modo.OBS_TYPES:
        for action_mode in modo.ACTION_NAMES:
            gym_kwargs = {"obs_type": obs_type, "action_mode": action_mode}
            ours = modo.sim_settings("ModoPushT-v0", gym_kwargs=gym_kwargs)
            theirs = modo_lerobot.sim_settings("ModoPushT-v0", gym_kwargs=gym_kwargs)
            assert ours == {key: value for key, value in theirs.items() if key != "semantics"}

    (factory,) = modo.env_fns("ModoPushT-v0", 1)["ModoPushT-v0"][0]
    env = factory()
    try:
        obs, _ = env.reset(seed=0)
        canonical = modo.canonical_observation(obs)
        assert {key: value.shape for key, value in canonical.items()} == {
            "observation.image": (128, 128, 3),
            "observation.state": (2,),
        }
        assert canonical["observation.image"].dtype == np.uint8
    finally:
        env.close()


def test_make_env_runs_an_episode_step():
    pytest.importorskip("modo_sim")
    vec = make_env(ModoEnvConfig(obs_type="pixels_environment_state_agent_pos"), n_envs=2)["ModoPushT-v0"][0]
    try:
        obs, _ = vec.reset(seed=0)
        assert obs["observation.image"].shape == (2, 128, 128, 3)
        assert obs["observation.state"].shape == (2, 2)
        assert obs["observation.environment_state"].shape == (2, 11)
        assert vec.call("task_description") == ("Push the T-shaped block into the target zone.",) * 2
        # Hold the pusher where it is: no success after one step.
        target = obs["observation.state"] / 0.315
        obs, reward, terminated, truncated, info = vec.step(target.astype(np.float32))
        assert info["is_success"].tolist() == [False, False]
        assert set(info["metrics"]) == {"coverage", "iou"}
        assert vec.descriptor.fps == 50 and vec.descriptor.control_mode == "position"
        assert vec.descriptor.max_episode_steps == 300
    finally:
        vec.close()
