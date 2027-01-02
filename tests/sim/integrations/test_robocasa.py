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

"""RoboCasa integration: each task's episode limit."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from lerobot.envs.configs import RoboCasaEnvConfig
from lerobot.sim.integrations import robocasa


def test_robocasa_config_uses_registered_horizon_by_default() -> None:
    assert RoboCasaEnvConfig().episode_length is None


def test_multi_task_envs_use_registered_horizons(monkeypatch: pytest.MonkeyPatch) -> None:
    horizons = {"CloseFridge": 900, "SearingMeat": 4350}
    get_task_horizon = Mock(side_effect=horizons.__getitem__)
    monkeypatch.setattr(robocasa, "_get_task_horizon", get_task_horizon)

    envs = robocasa.env_fns(task="CloseFridge,SearingMeat", n_envs=1)

    assert envs["CloseFridge"][0][0]()._max_episode_steps == 900
    assert envs["SearingMeat"][0][0]()._max_episode_steps == 4350
    assert get_task_horizon.call_args_list == [call("CloseFridge"), call("SearingMeat")]


def test_explicit_episode_length_overrides_registered_horizons(monkeypatch: pytest.MonkeyPatch) -> None:
    get_task_horizon = Mock()
    monkeypatch.setattr(robocasa, "_get_task_horizon", get_task_horizon)

    envs = robocasa.env_fns(task="CloseFridge,SearingMeat", n_envs=1, episode_length=1234)

    assert envs["CloseFridge"][0][0]()._max_episode_steps == 1234
    assert envs["SearingMeat"][0][0]()._max_episode_steps == 1234
    get_task_horizon.assert_not_called()


def _install_robocasa_stub(
    monkeypatch: pytest.MonkeyPatch, *, ep_meta_side_effect: Exception | None = None
) -> list[SimpleNamespace]:
    created: list[SimpleNamespace] = []

    class FakeRoboCasaGymEnv:
        def __init__(self, **kwargs):
            self.closed = 0
            self.last_action: dict | None = None
            self.env = SimpleNamespace(get_ep_meta=self._get_ep_meta)
            created.append(self)  # type: ignore[arg-type]

        def _get_ep_meta(self):
            if ep_meta_side_effect is not None:
                raise ep_meta_side_effect
            return {"lang": "close the fridge"}

        def reset(self, seed=None):
            return {"video.cam": np.zeros((4, 4, 3), dtype=np.uint8)}, {}

        def step(self, action_dict):
            self.last_action = action_dict
            return {"video.cam": np.zeros((4, 4, 3), dtype=np.uint8)}, 0.0, False, False, {"success": False}

        def render(self):
            return np.zeros((4, 4, 3), dtype=np.uint8)

        def close(self):
            self.closed += 1

    mod_rc = ModuleType("robocasa")
    mod_wrap = ModuleType("robocasa.wrappers")
    mod_gw = ModuleType("robocasa.wrappers.gym_wrapper")
    mod_gw.RoboCasaGymEnv = FakeRoboCasaGymEnv  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "robocasa", mod_rc)
    monkeypatch.setitem(sys.modules, "robocasa.wrappers", mod_wrap)
    monkeypatch.setitem(sys.modules, "robocasa.wrappers.gym_wrapper", mod_gw)
    return created


def test_ensure_env_closes_underlying_env_when_ep_meta_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    created = _install_robocasa_stub(monkeypatch, ep_meta_side_effect=RuntimeError("ep_meta failed"))
    env = robocasa.RoboCasaEnv(task="CloseFridge", camera_name="cam", episode_length=10)

    with pytest.raises(RuntimeError, match="ep_meta failed"):
        env._ensure_env()

    assert len(created) == 1
    assert created[0].closed == 1
    assert env._env is None


def test_close_is_idempotent_and_clears_underlying_env(monkeypatch: pytest.MonkeyPatch) -> None:
    created = _install_robocasa_stub(monkeypatch)
    env = robocasa.RoboCasaEnv(task="CloseFridge", camera_name="cam", episode_length=10)
    env._ensure_env()
    sim = created[0]

    env.close()
    env.close()

    assert sim.closed == 1
    assert env._env is None


@pytest.mark.parametrize(
    "bad_action",
    [np.zeros(0, dtype=np.float32), np.zeros(5, dtype=np.float32), np.zeros((2, 12), dtype=np.float32)],
)
def test_step_and_convert_action_reject_invalid_shapes(
    monkeypatch: pytest.MonkeyPatch, bad_action: np.ndarray
) -> None:
    created = _install_robocasa_stub(monkeypatch)
    env = robocasa.RoboCasaEnv(task="CloseFridge", camera_name="cam", episode_length=10)
    env._ensure_env()

    with pytest.raises(ValueError):
        robocasa.convert_action(bad_action)
    with pytest.raises(ValueError):
        env.step(bad_action)
    assert created[0].last_action is None

    obs, reward, terminated, truncated, info = env.step(np.zeros(robocasa.ACTION_DIM, dtype=np.float32))
    assert obs["pixels"]["cam"].shape == (4, 4, 3)
    assert reward == 0.0 and not terminated and not truncated and not info["is_success"]
    assert created[0].last_action is not None
    assert created[0].last_action["action.gripper_close"].shape == (1,)


def test_env_fns_validates_n_envs_bool_and_episode_length_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(robocasa, "_get_task_horizon", Mock(return_value=900))

    with pytest.raises(ValueError, match="n_envs"):
        robocasa.env_fns(task="CloseFridge", n_envs=True)  # type: ignore[arg-type]

    envs = robocasa.env_fns(task="CloseFridge", n_envs=1, gym_kwargs={"episode_length": 500})
    assert envs["CloseFridge"][0][0]()._max_episode_steps == 500

    with pytest.raises(ValueError, match="Conflicting episode_length"):
        robocasa.env_fns(task="CloseFridge", n_envs=1, episode_length=100, gym_kwargs={"episode_length": 500})

    with pytest.raises(ValueError, match="episode_length"):
        robocasa.env_fns(task="CloseFridge", n_envs=1, episode_length=0)
